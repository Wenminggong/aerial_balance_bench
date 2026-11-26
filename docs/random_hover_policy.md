# 无人机悬停抖动随机策略

`scripts/random_policy_eval.py` 用零均值 OU 速度扰动、高度回中反馈和指令限幅模拟无人机围绕初始高度上下运动。策略只使用 `drz`，不使用球目标 `pg` 或球位置误差。第一版仅支持 **velocity 增量接口**；实际物理速度不被裁剪，其超限情况单独记录。

## 运行

在 Isaac Sim / Isaac Lab 环境中，从仓库根目录运行：

```bash
python3 scripts/random_policy_eval.py \
  --config environments/configs/human_cooperative_random_eval.yaml \
  --episodes 2 --num_envs 2 --headless
```

不覆盖 CLI 时，新模板为 50 环境、50 回合，每回合 30 s。支持与 zero-action runner 相同的 `--seed`、`--run_name`、`--video`、`--device` 等选项，`--seed -1` 为环境选择随机 seed。独立的策略 seed 不受环境 seed 覆盖。脚本不会导入或启动 zero-action 入口。

默认输出位于 `logs/human_behavior/random_hover/` 下的时间戳唯一目录。显式指定的运行目录已存在时立即拒绝写入，即使该目录为空。重跑时使用新的 `--run_name`。原来的 cooperative 配置和 zero-action 脚本保持原样；新模板复制了当前人的参数，显式关闭额外动作延迟、速度响应随机化、质量和低层增益随机化。

运行目录的重名检查在 Isaac 启动前完成。如果上一次启动失败但已经生成 `input_config.yaml`，也应更换运行名或省略 `--run_name`（同时确保 YAML 的 `logging.run_name` 为 null）。脚本会在关闭 Isaac 前打印并刷新异常 traceback，避免只留下最后一条启动警告。`IOMMU is enabled` 本身不能用来判断运行失败原因；应查看其后的 Python 异常及是否生成完整运行产物。

## 配置与单位

```yaml
velocity_interface:
  max_acc: 5.0
  max_velocity: 0.0
random_policy:
  ou_theta_range: [1.5, 2.5]    # 回归率，1/s
  ou_std_range: [0.020, 0.030]  # 未裁剪 OU 的稳态标准差，m/s
  height_kp: 1.0               # 回中增益，1/s
  max_velocity: 0.05          # 累计速度指令硬限幅，m/s
  max_acc: 0.5                # 速度指令变化率限幅，m/s²
  seed: null                 # null 使用解析后的环境 seed
runner:
  target_episodes: 50
  max_steps: null
  render: false
  save_rollout: true
  hover_diagnostics:
    late_start_s: 5.0
    mean_velocity_tolerance: 0.003
    height_tolerance: 0.06
```

每个环境在 reset 时分别从两个区间独立均匀采样，在回合内固定参数。区间端点相等表示固定参数，没有额外随机化开关。名义对照使用：

```yaml
random_policy:
  ou_theta_range: [2.0, 2.0]
  ou_std_range: [0.025, 0.025]
  height_kp: 1.0
  max_velocity: 0.05
  max_acc: 0.5
  seed: null
```

另一档速度上限只把 `random_policy.max_velocity` 改为 `0.1`，先保持 OU 区间、回中增益和加速度不变，以单独考察限幅影响。`ou_std_range: [0, 0]` 可关闭 OU 扰动；`height_kp: 0` 可做无回中消融。后者可能出现高度漂移。

区间必须为两个有限数、下界不大于上界，theta 必须为正，std 可为零；速度和加速度限幅必须为正，回中增益可为零。未知 `random_policy` 字段以及非 velocity 接口会报错。

策略与速度接口共用解析后的有效限幅：加速度取两者较小值；接口速度上限为正时也取较小值，为零时使用策略上限。runner 在创建环境、动作空间和接口之前设置这些限幅，避免累计指令不一致。若沿用其他配置中的更小速度上限，提高策略上限不会覆盖该限制。

**不要混用人的 OU 参数：** `robustness.external_disturbance_ou_*` 仍只控制人端噪声，其 `sigma_range` 是扩散强度。无人机的 `random_policy.ou_std_range` 是稳态标准差，两者满足未裁剪 OU 关系 `sigma_diffusion = std * sqrt(2 * theta)`。默认无人机相关时间 `1/theta` 约为 0.4–0.67 s。

## 控制计算与随机数生命周期

以环境实际控制周期 `dt = step_dt` 每步更新一次，`z = drz` 是相对初始高度偏移，`c` 是累计速度指令：

```text
rho = exp(-theta * dt)
eta = rho * eta + std * sqrt(1 - rho²) * Normal(0, 1)
height_feedback = -height_kp * z
raw_target = eta + height_feedback
target = clip(raw_target, -max_velocity, max_velocity)
action = clip(target - c, -max_acc * dt, max_acc * dt)
c = c + action
```

OU 内部状态不裁剪，也不对记录的速度事后去均值。返回的 `action` 是 `(num_envs, 1)` 的 `float32` 速度增量；不能将 `target` 直接作为环境动作传入。高度回中抑制低频漂移，但不能保证有限回合的平均实际速度严格为零。

策略使用两个设备专属 `torch.Generator`：参数 seed 为基准 seed + 1，噪声 seed 为基准 seed + 2。reset 只重新采样指定行、重算 OU 系数并清零其动态状态及累计指令，不重播种、不抽取步噪声、不修改其他环境。每步噪声始终抽取整个批次，因此其他环境的 reset 不改变某环境后续的噪声序列。

复现要求相同设备、批次大小、seed、配置、输入和 reset 调用顺序。改变环境数量不保证逐环境轨迹一致；CPU/GPU 不保证逐位一致。构造策略时指定目标设备，跨设备使用需重新构造，以免隐式重置随机数流。策略构造时初始化一次，runner 初始 `env.reset()` 后再同步 `policy.reset()`，之后只重置已结束环境。

## 输出与时间对齐

每个运行目录包含：

- `input_config.yaml`：原始输入配置。
- `resolved_config.yaml`：包含 CLI 覆盖、解析后的 seed、共享限幅和诊断配置的运行配置；重放时应更换 `run_name`。
- `resolved_run.yaml`：控制周期、观测字段、请求及有效策略参数、两个随机种子和时间对齐说明。
- `rollout.npz`：观测、动作、奖励、结束标记、原有 human/benchmark 字段和新增诊断字段；`save_rollout: false` 可关闭此文件。
- `hover_episodes.csv`：每个环境每回合一行，包含提前终止与运行结束时尚未完成的轨迹。
- `hover_summary.yaml`：悬停诊断与初始验收结果。
- `summary.csv`：原有 benchmark 摘要加悬停诊断摘要；日志根目录另追加一行运行摘要。

NPZ 数组第一维为控制步，第二维为环境。`observations` 为动作前状态；`policy_*` 对应本次动作；`step_*` 是本次动作执行后、环境 autoreset 前的状态。`episode_id` 从零开始，按环境分别递增。策略在 reset 前复制日志；环境在原有 `_step_extras()` 克隆机制中新增 `drz`、`vrz`、`arz`，保证终止步仍属于结束的回合。观测顺序及 evaluator 语义未改变。

新增策略字段（均以 `policy_` 为前缀）：

| 字段 | 含义 |
| --- | --- |
| `ou_theta`, `ou_std` | 此回合实际采样的参数 |
| `ou_noise` | 未裁剪的 OU 速度扰动 |
| `height_error`, `height_feedback` | 动作前的高度偏移和回中速度项 |
| `raw_velocity_target`, `velocity_target` | 速度限幅前、后的合成目标 |
| `command_velocity` | 施加增量后的累计速度指令 |
| `velocity_increment`, `command_acceleration` | 本次增量和增量除以 dt |
| `velocity_clipped`, `acceleration_clipped` | 本步对应限幅是否触发 |

`step_drz` 是实际高度相对初始高度的偏移；`step_vrz`、`step_arz` 是物理系统实际速度、加速度。速度硬限幅只保证累计指令，低层动力学仍可能导致实际速度超限；统计只能报告控制步采样时刻的超限，不能替代更高频测量。

CSV 包括 env/episode ID、OU 参数、回合步数及长度、terminated/truncated/complete 和 `end_status`。`complete` 表示时间上限截断且未同时发生任务终止；任务提前终止为 `terminated`，运行停止时剩余轨迹为 `unfinished`。同一批次同时结束的回合都保留，因此实际收集数量可以超过 `target_episodes`。

每组统计分别使用 `full_` 和 `late_` 前缀：

- 指令及实际速度的均值、RMS、绝对值 P95、绝对值最大值。
- 实际速度超限次数、比例及最大超出量；计数使用 `1e-6 m/s` 数值容差，最大超出量保留原始数值。
- 高度标准差、峰峰值、最大绝对偏移及窗口末尾偏移。
- 速度目标限幅及加速度限幅比例。

统计基于动作后的测量，样本时间为 `(episode_step + 1) * dt`。后段窗口从 `t >= late_start_s` 开始；不足该时间的回合保留空后段统计，不算通过。初始 reset 高度为零，不额外作为统计样本。

## 验证与标定顺序

在有可用 NVIDIA 驱动和 Isaac runtime 的机器上依次运行：

1. 将模板复制为临时配置，环境和 evaluator 时长改为 2 s，运行 2 环境、2 回合，检查启动、日志、限幅和 reset。短测不判定统计验收。
2. 复制 30 s 模板，用固定区间 `[2, 2]`、`[0.025, 0.025]`，运行 `--episodes 10 --num_envs 10 --headless`。
3. 用默认随机区间，运行相同的 10 个 30 s 回合。
4. 仅将策略速度上限改为 0.1 m/s，保留其他参数，做同样的小规模对照。

初始验收检查：所有速度指令和动作增量满足硬限幅；至少有 10 个完整回合，其中至少 90% 同时满足后段 `abs(mean(vrz)) <= 0.003 m/s` 和全回合 `max(abs(drz)) <= 0.06 m`；完整回合后段实际速度 RMS 的中位数目标为 0.015–0.025 m/s。均值和高度阈值可通过 `runner.hover_diagnostics` 配置，RMS 范围是本阶段固定的对照目标。实际速度超限不作为剪裁或过滤数据的理由。

默认参数是待验证的起点，**未完成 Isaac 物理响应标定**。纯 Torch OU 统计通过不代表人的行为或真实无人机响应已匹配。若部分组合出现过强抖动或漂移，先根据 CSV 的 `ou_theta`/`ou_std` 定位，再收窄区间或单独调整回中增益，同时保留固定参数对照。

无需 Isaac App 的测试：

```bash
python3 -m pytest -q tests/test_random_policy.py tests/test_random_policy_eval.py \
  tests/test_human_behavior_integration.py
```

这些测试覆盖参数采样与生命周期、独立 RNG、部分 reset、动作契约、回中消融、不同控制周期的 OU 方差/相关性、实际速度超限统计、异步回合编号、终止步日志和未完成轨迹保存。GPU 测试在 CUDA 不可用时跳过。
