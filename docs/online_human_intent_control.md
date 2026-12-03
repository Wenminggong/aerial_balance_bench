# 未知人目标的在线意图估计与 NMPC 控制

本模块将已有离线估计器逐步接入仿真闭环。人的目标在一个回合内固定，机器人事先不知道该目标，只根据已经观测到的球状态和人端速度更新控制参考。

实现覆盖两种估计器和两种目标更新策略，共四种主体组合。最初实现仅做合成观测与替身测试；随后按用户要求增加了真实 Isaac 评估，500 环境实验协议见第 9 节。单元测试结果不能解释为物理闭环性能或实时性验证。

## 1. 默认实验与配置来源

入口为 [`scripts/online_human_intent_eval.py`](../scripts/online_human_intent_eval.py)，默认配置为 [`default.yaml`](../online_human_intent_control/configs/default.yaml)。从仓库根目录运行。

| 项目 | 默认值 |
|---|---|
| 任务 / 控制接口 | `unified_tracking`，仅 `constant` / `velocity` 增量接口 |
| 回合长度 / 控制周期 | 50 s / 1/60 s |
| 环境数 / 完成回合数 / seed | 2 / 10 / 2026 |
| 真实目标范围 / 初始球位置 | [0.2, 0.5] m / [0.1, 0.6] m，最小距离 0.05 m |
| 人行为 | cooperative，weak / middle / strong，默认 middle |
| 等待策略 | 随机悬停；`T_wait=5 s` 后冻结最新估计 |
| 可选冻结平均窗口 | 1 s，平均对象为**发布的意图估计** |
| NMPC | N=30，SQP_RTI，原有 objective weights；开启实测人速度预测 |
| 无人机接口限幅 | `max_acc=5.0` m/s²，`max_velocity=0.0`（不额外限制累计速度命令） |
| 等待期悬停限幅 | 加速度 0.5 m/s²，速度命令 0.1 m/s |
| 无人机动作延迟 | 4 个控制周期；predictor 同样为 4 步 |
| 速度响应随机化 | τ∈[0.174, 0.200] s，gain∈[0.95, 1.05]，bias∈[-0.0060, -0.0037] m/s |
| NMPC 标称响应 | τ=0.187 s，gain=1.0，bias=-0.00485 m/s |

环境基础配置引用 `environments/configs/unified_tracking_constant.yaml`，NMPC 基础配置引用 `baselines/configs/acados_nmpc_unified.yaml`。高斯速度响应噪声及其他无人机设置随环境基础配置保留。修改这些基础文件会影响后续解析，因此每次运行记录它们的 SHA256 和完整解析结果。

[`human_profiles.yaml`](../online_human_intent_control/configs/human_profiles.yaml) 从 `simulation_02` 的三份历史 `input_config.yaml` 固化了人行为字段，不在运行时依赖原始 rollout。三档共同使用人端 OU、0.5 m/s² 加速度上限、固定回中参数、0.2 m 回中 deadzone。

| 档位 | 人外环 Kp | Ti / s | Td / s | 人内环 Kp |
|---|---|---|---|---|
| weak | [0.2, 0.3] | [1.0, 1.667] | [0.6, 0.7] | [2, 3] |
| middle | [0.3, 0.4] | [1.667, 2.333] | [0.7, 0.8] | [3, 4] |
| strong | [0.4, 0.5] | [2.333, 3.0] | [0.8, 0.9] | [4, 5] |

配置合并顺序：环境基础 YAML → 所选人模型字段 → `env_overrides` → CLI 覆盖。policy 使用基础 YAML → `policy_overrides`，随后解析 `auto`。环境和 evaluator 的回合时长、回合数由最终配置统一设置。源环境 YAML 的 `runner`、`logging` 不参与本实验的运行设置。

本协议要求固定意图、cooperative 人模型、60 Hz 和固定动作延迟。改变延迟时应同时覆盖环境与 predictor；可配置为零延迟。多值 `delay_step_choices` 暂不支持。标称 response 可以与环境随机化分布不同，但启用 response 的 predictor 必须与 NMPC 标称模型一致。配置检查只使用标称参数，不读取某个回合的真实随机参数。

## 2. 真实目标与机器人参考

令 (g_h) 为人的真实目标，

\[
\hat g_k=\text{Estimator}(\mathcal D_{0:k}),\qquad
g^r_k=\text{Scheduler}(\hat g_{0:k}).
\]

环境任务始终持有 (g_h)：人行为模型、reward、termination 和原 evaluator 均继续使用它。机器人不向任务写入 (g^r_k)。

```mermaid
flowchart LR
  G[真实目标 gh] --> H[环境内的人行为模型]
  G --> M[原 evaluator 与结果分析]
  P[球状态与实测人端速度] --> E[冻结参数的估计器]
  E --> S[等待冻结或连续跟随]
  S --> R[机器人参考 gr]
  R --> N[acados NMPC]
  P --> N
  W[等待期随机悬停] --> A[动作选择与指令历史]
  N --> A
  A --> H
```

原始观测的 11 维前缀仍为 `[pb,vb,ab,theta,omega,alpha,drz,vrz,arz,pg,a_prev]`。适配器复制观测，将 `pg`、所有 `pg_i` 替换为 (g^r_k)，将所有 `vg_i` 设为零。每个 NMPC 求解周期假定当前参考在整个预测域内保持不变，下一周期再重新求解。

等待阶段参考槽填当前球位置作为有限占位值，`policy_control_active=false`，并不执行该参考对应的 NMPC 动作。不能把占位值解释为人的意图估计。

runner 和组合策略分别在边界清除原参考，且不向控制器转发整个 `infos`。唯一的 extras 是当前 `human_motion.velocity_z`，来自与当前观测一致的实测量；不包含真实目标、人的内部增益、行为命令、reward 或 benchmark 结果。真实目标只出现在环境内部和运行日志。

## 3. 冻结估计器与时序

估计器直接复用 `refine_offline_human_intent_estimation.registry.create()`，不复制推断公式。

| CLI estimator | 离线方法 / 变体 | 参数 |
|---|---|---|
| `window_average` | `window_average/full` | 5 s 因果球位置窗口 |
| `bayes_continuous` | `bayes_continuous/response` | 响应时间 0.3 s、附加时延 0、边缘中位数 |

默认从 `refine_offline_human_intent_estimation/results/simulation_02/formal_001/methods/<method>/<variant>/selected_configs.yaml` 读取键 `"0"`。完整参数原样传入；贝叶斯 sigma 为 `0.01647565040125921`，先验尺度为 `0.3 / 1.0`，数值积分容差也保持原配置。三档人模型共用这些参数。

目标支持区间仍为 `[0,0.7] m`，不会缩小到真实目标的采样范围。第一版不提供在线超参数覆盖或重选参。冻结来源缺失、选择键缺失、方法不匹配或采样周期与离线标定不同会明确报错。

每条观测代表一个已经完成的物理转移：

\[
\texttt{ObservableStep}_k=(p_k,v_k,\theta_k,p_{k+1},h_{k+1}).
\]

1. 在 (t_k) 保存动作前球状态，用已发布估计计算动作。
2. 执行环境步，获得 `extras["step"]` 中的动作后、autoreset 前快照。
3. 用动作前状态和快照内的球位置、人端实测速度更新估计器。
4. 在 (t_{k+1}) 发布估计，供下一次动作计算使用。
5. 保存该转移，再对结束环境进行 policy partial reset。

不能用 `env.step()` 返回的 `next_observations` 构造终止转移，因为其中对应行可能已属于新回合。也不能把终止快照的人速度当作新回合的当前测量。

贝叶斯首条记录仅缓存人速度，输出均匀先验的中位数 0.35 m；第二条开始构造响应似然。average-position 首条输出动作后的球位置，窗口不足 5 s 时除以实际样本数。reset 状态不额外伪造成一条记录。贝叶斯响应关系为：

\[
h_{k+1}=\rho h_k+(1-\rho)[k_p(p_k-g_h)+k_vv_k]+\epsilon_k,
\quad \rho=\exp(-\Delta t/0.3).
\]

估计器保留 NumPy float64；policy 动作使用环境设备上的 Torch float32，形状为 `(num_envs,1)`。在线估计同步执行，仿真时间不因 CPU 估计耗时而跳步或额外增加延迟。

## 4. 两种目标更新策略

### 固定等待后冻结：`wait_then_hold`

至少收到一条估计，且 episode 时间达到 `wait_seconds` 后，在下一次动作决策中接管。默认 `T_wait=5 s`；非整步阈值向上取整，实际接管时刻记录到日志。

- `freeze_mode: latest`：冻结该时刻最新发布的估计。
- `freeze_mode: mean`：冻结窗口 `(t-W,t]` 内已发布估计的等权平均，样本数按 `ceil(W/dt)` 换算。历史不足时使用已有记录。
- 冻结后继续更新估计器作诊断，但不再更新控制目标。
- `T_wait=0` 仍需先完成一个物理转移；回合在接管前结束时记为未接管。
- 接管发生在动作请求时；终止帧恰好达到阈值、但没有后续动作时，不算接管。

冻结窗口 (W) 与 average-position 的 5 s **球位置**窗口是独立概念；前者平均的是估计器发布值。

### 简单估计跟随：`follow`

reset 后第一个周期执行随机悬停；得到首条估计后，每个控制周期立即更新机器人参考。贝叶斯的首条先验输出也按同样规则使用，不额外等待信息量阈值。

没有额外的平滑、目标变化率限制、置信度门控或更新降频。若需要这些机制，应作为后续单独策略研究，不混入当前比较。

### 随机悬停接管 NMPC

等待期使用原 `RandomPolicy`：OU 速度扰动加初始高度回中反馈，输出速度**增量**。悬停自身的限幅只作用于悬停候选动作，不覆盖环境或 NMPC 的限幅。所有行每步都生成悬停候选以保持批次 RNG 调用方式；已接管行不执行这些候选。

acados 新增向后兼容接口：

```python
act(observations, extras=None, *, control_mask=None, external_actions=None)
```

`control_mask` 为 `(num_envs,)` bool，`external_actions` 为 `(num_envs,1)` 的有限有界增量。省略两个参数时保持原行为。全批等待不调用求解器；混合批次仍使用现有批量求解，只执行激活行的结果。接管时仅清理该行 solver warm start，不清理命令历史。

最终选中的动作只向 predictor 提交一次。因此等待期间也持续记录实际悬停命令；4 步延迟队列中的旧命令会正常执行完。`policy_activation_time_s` 表示命令选择层接管时间，实际无人机响应仍由队列和低层动态决定。

NMPC 求解失败沿用零增量回退，这表示维持此前累计速度命令，并不表示速度归零。等待行标记 `solver_status=-2`、`fallback=0`；混合批次等待行可能参与批量求解，但不计入 NMPC 失败率。估计异常不回退到另一种估计方法：保存转移及错误上下文后停止运行。

## 5. 运行与配置检查

使用有 Torch、NumPy、SciPy、PyYAML 的 Python；实际评估另需项目的 Isaac Sim / Isaac Lab 与 acados 环境。下面的 `python3` 应指向该解释器，例如本机 `/home/wenminggong/anaconda3/envs/isaac-sim/bin/python`。

无需启动仿真的检查：

```bash
python3 -B scripts/online_human_intent_eval.py --validate-only
python3 -B scripts/online_human_intent_eval.py \
  --estimator bayes_continuous --strategy follow --human-group strong --validate-only
```

以下是单组在线评估命令。四种组合分别运行；可用 `--human-group weak|middle|strong` 选择人模型：

```bash
python3 scripts/online_human_intent_eval.py \
  --estimator window_average --strategy wait_then_hold \
  --wait-seconds 5 --freeze-mode latest --episodes 10 --num_envs 2 --headless

python3 scripts/online_human_intent_eval.py \
  --estimator bayes_continuous --strategy wait_then_hold \
  --wait-seconds 5 --freeze-mode latest --episodes 10 --num_envs 2 --headless

python3 scripts/online_human_intent_eval.py \
  --estimator window_average --strategy follow --episodes 10 --num_envs 2 --headless

python3 scripts/online_human_intent_eval.py \
  --estimator bayes_continuous --strategy follow --episodes 10 --num_envs 2 --headless
```

冻结近期估计均值：

```bash
python3 scripts/online_human_intent_eval.py \
  --estimator bayes_continuous --strategy wait_then_hold \
  --wait-seconds 5 --freeze-mode mean --freeze-window-seconds 1 \
  --episodes 10 --num_envs 2 --headless
```

可用 `--config` 指定完整实验 YAML，支持 `--seed`、`--run_name`、`--device`。seed 为非负整数；所有 CLI 覆盖均进入解析后的归档。输出默认位于 `logs/online_human_intent_control/<唯一运行名>/`，已有目录拒绝覆盖，检查在启动 Isaac 前完成。脚本导入、`--help`、`--validate-only` 和 `--summarize` 都不会启动仿真。

| YAML 区块 | 作用 |
|---|---|
| `env_config` / `env_overrides` | 无人机环境、任务、回合长度、接口及物理扰动 |
| `human_profiles` / `human_group` | 三档人行为字段；可通过 env_overrides 进一步覆盖 |
| `policy_config` / `policy_overrides` | 原有 acados 配置与标称模型 |
| `estimator` | 方法、离线来源运行、选择键 |
| `control` | strategy、wait_seconds、freeze_mode、freeze_window_seconds |
| `hover` | 原 RandomPolicy 的 OU、高度反馈、限幅及独立 seed |
| `runner` | target_episodes、max_steps、render、save_rollout、first_episode_only、archive_profile、estimator_workers |
| `logging` | root_dir、run_name |

默认 `max_steps=null`，按 `ceil(target_episodes/num_envs) * max_episode_length` 生成运行预算。同一批次同时结束的回合全部保留，实际完成数可以超过目标数。预算耗尽或应用提前关闭时状态为 `incomplete`，退出码为 2；正常达到目标数为 `complete`。异常保留已采集数据并标记 `failed`。

`first_episode_only=true` 时必须设置 `target_episodes == num_envs`，停止条件改为每个环境的首回合均结束。所有自动重置后产生的回合仍被保存；`sample_valid` 表示正式首回合样本，`episodes.csv.evaluation_cohort` 表示正式比较回合。独立的原生 evaluator 仅对首回合累计终止指标。此选项不改变物理环境的 autoreset 行为。

## 6. 输出、时间对齐与指标

| 文件 | 内容 |
|---|---|
| `input_config.yaml` | 原始实验 YAML |
| `resolved_config.yaml` | CLI 覆盖后的实验、环境、policy、悬停、估计参数及来源摘要 |
| `frozen_estimator.yaml` | 离线文件、选择键、SHA256 和原样加载的参数 |
| `resolved_run.yaml` | 软件版本、Git 状态、相关源代码 SHA256、acados 构建信息和观测字段 |
| `run_status.yaml` | complete / incomplete / failed、完成数与错误信息 |
| `rollout.npz` | 逐步原始数据；`save_rollout=false` 时不写入 |
| `benchmark_metrics.yaml` | 原生 evaluator 指标；first_episode_only 模式只累计首回合 |
| `episodes.csv` | 含失败、未接管和未完成回合的逐回合诊断 |
| `summary.yaml` / `summary.csv` | 原指标、追加指标、有效回合数与耗时摘要 |
| `error_curves.csv` / `.png` | episode 相对时间上的球与意图估计绝对误差曲线 |
| `error_traceback.txt` / `error_context.npz` | 异常时的调用栈；有待处理转移时另存观测上下文 |

NPZ 通常以 `(steps,num_envs,...)` 排列，单位为米、秒；绘图以 cm 展示误差。

| 字段 | 时间与含义 |
|---|---|
| `observations` | 动作前的原始环境观测，含真实任务参考，仅供审计 |
| `robot_observations` | 本次真正传入 acados 的观测，参考已替换 |
| `episode_id` | 每个环境从 0 开始的回合编号，终止转移仍属于旧回合 |
| `policy_time_s` | 动作决策时刻 (t_k) |
| `policy_estimate` | 本次动作可用的估计；首个动作前为 NaN |
| `policy_robot_target` | 本次参考；等待期为占位值，必须结合 active 标志解释 |
| `policy_phase` / `policy_control_active` | 0/false=等待；1/true=NMPC 接管 |
| `policy_activation_time_s` | 首次真正请求 NMPC 动作的时刻；未接管为 NaN |
| `policy_reference_update_time_s` | 冻结时刻，或 follow 最近参考刷新时刻 |
| `current_human_velocity` | 本次控制使用的当前实测人速度，reset 后重新读取 |
| `actions` | 本次选中的实际速度命令增量 |
| `step_*` | 动作后、autoreset 前的环境快照；`step_pg` 是真实目标 |
| `estimate` / `estimate_raw` / `estimate_time_s` | 本次动作后发布的估计及时间 (t_{k+1}) |
| `posterior_*` | 贝叶斯分位数、充分统计量、均值与协方差 |
| `hover_candidate_*` | 悬停候选状态；接管后仅为未执行候选 |
| `acados_nmpc_*` / `policy_predictor_*` | 原 solver/predictor 诊断及新增 active、solver_called 字段 |

无 reset 时，`policy_estimate[k+1]` 对应 `estimate[k]`；两者不属于同一个动作前时刻。没有估计的异常转移记录 NaN，不能当作零误差。

追加指标区分三种误差：

- `ball_*`：球位置相对人的真实目标；full、固定回合后段 `[45,50] s`、实际接管后的样本。
- `intent_*`：动作后发布的估计相对真实目标。
- `robot_reference_tracking_*`：接管后球相对机器人控制参考；目标估错时，这项很小也不代表完成真实任务。

`frozen_target_abs_error` 只对 wait_then_hold 接管回合有效。reference_total_variation 只统计连续两个已接管决策之间的变化。动作和累计指令 RMS 统计全回合，包括等待阶段；NMPC failure rate 的分母只包含接管动作。

episode 表保留所有已观测轨迹。主汇总对结束回合等权平均，包含提前失败；未完成回合单独计数。后段不足时只使用实际存在的固定后段样本并记录数量；没有样本时为 NaN。误差曲线使用所有已保存的有效样本，随时间的有效样本数另列，因此不能忽略失败造成的后段样本减少。

首回合模式下主汇总和误差曲线只使用 `evaluation_cohort/sample_valid` 标记的样本；`archived_episodes` 和 `additional_autoreset_episodes` 同时记录总归档回合数及额外回合数。额外回合不被删除或用 NaN 覆盖。

估计、policy 和决策周期耗时是**整批次墙钟时间**；每步在多个环境行上重复记录，汇总只取一次。`decision_wall_time=policy.act+estimator update`，不含物理步和日志写入。报告 p50/p95/p99/max 及超过控制周期的比例，不将批量仿真耗时解释为单机硬实时保证。

无需仿真地重建报告：

```bash
python3 -B scripts/online_human_intent_eval.py --summarize /path/to/run
python3 -B scripts/online_human_intent_eval.py --summarize /path/to/run_a /path/to/run_b
```

该命令逐个重建运行目录中的表图，不重新读取离线选参来源或重新运行估计器。`save_rollout=false` 的运行仍在结束时生成报告，但不能用该命令从 NPZ 重建。

## 7. 扩展接口、验证与局限

代码职责：`config.py` 解析与校验配置；`observations.py` 隔离目标和转换转移；`scheduling.py` 管理逐环境目标；`policy.py` 组合估计、悬停和 NMPC；`runner.py` 管理生命周期；`reporting.py` 从记录重建结果。

`OnlineIntentPolicy` 继承 `BasePolicy`，增加 `observe_transition(pb_after,human_velocity_after)`。每个 `act()` 后必须调用一次，随后才能 partial reset。新估计方法应沿用离线 registry；新的接管规则应放在 scheduler，而非环境、人模型或 NMPC 动力学中。

无需 Isaac 的核心测试：

```bash
python3 -B -m pytest -q -p no:cacheprovider \
  tests/test_online_human_intent_config.py \
  tests/test_online_human_intent_policy.py \
  tests/test_online_human_intent_runner.py \
  tests/test_acados_nmpc_policy.py tests/test_random_policy.py
```

测试涵盖标签/preview 污染、在线与离线接口数值一致性、首帧、窗口、冻结、部分 reset、终止测量、外部动作接管、延迟队列、求解失败、报告重建以及 3000 步（50 s）合成估计序列。测试不评估真实物理动力学。

离线参数来自约 20 s 的随机悬停采集数据。本实验延长到 50 s，并保留无人机延迟/响应随机化；接管后主动控制还会改变球与人的观测分布。贝叶斯累计似然没有遗忘机制，其模型误差可能积累；average-position 跟随也可能产生自我维持的错误参考。这些是后续实验需要观察的现象，不在本阶段通过调参或额外保护隐藏。

相同 seed、设备、配置、环境数与 reset 顺序用于复现。不同策略可能在不同时刻终止，进而改变 RNG 消耗；共享 seed 不保证跨策略严格配对。当前只提供四种主体组合，没有已知目标或全程悬停参照组。

## 8. 最初实现阶段验证（2026-11-17，在线评估之前）

- 新增的配置、policy 和 runner 测试共 **53 项通过**。
- 选取 acados、predictor、随机悬停、人模型集成和离线估计器进行回归：**211 项通过、1 项 CUDA 测试跳过、7 项既有问题单独排除**。
- 12 个本次新增或修改的 Python 文件编译通过；默认配置及 Bayesian + mean 冻结配置的 `--validate-only` 通过；报告重建测试生成了 CSV、YAML 和 PNG。
- 未执行 Isaac 仿真、在线控制评估或超参数搜索。

扩展回归首次运行暴露了 acados 的库路径问题。为测试进程设置 `LD_LIBRARY_PATH=/home/wenminggong/projects/human_robot_collaborative_transportation/acados/lib` 后，28 项 acados 核心及人运动测试全部通过。实际评估前请按 [acados 环境说明](acados_unified_nmpc.md) 设置自己的安装路径。

本次未修改以下既有失败的测试或配置；完整套件仍存在这些问题：

| 既有问题 | 涉及测试 |
|---|---|
| 当前工作区没有旧 `offline_human_intent_estimation` 包，无法导入历史对照实现（6 项） | `test_continuous_legacy_posterior_regression`、4 个 `test_historical_estimator_regression` 参数项、`test_training_noise_migration_and_full_mae_candidate_scoring` |
| 现有两份人模型 YAML 参数不同，但旧测试要求逐字段相等（1 项） | `test_random_policy_eval.py::test_new_yaml_preserves_human_settings_and_resolves_shared_limits` |

上述 211 项结果是在明确排除这 7 项后获得，不能表述为仓库完整测试集全部通过。

## 9. 500 环境 × 12 情境实验

[`evaluation_500.yaml`](../online_human_intent_control/configs/evaluation_500.yaml) 当前固定回合 30 s、等待 15 s、每组 500 个并行环境、每环境一个正式回合、seed 2026。冻结方式为 `latest`；`follow` 在首条估计后控制，不等待 15 s。三档人模型、两种估计器和两种控制策略构成 12 组，总计 6000 个正式回合。

2026-11-18 的人模型设置为 `human_pos_deadzone=0.2 m`、`human_pos_corr_max=2.0 m/s`、`human_vel_max_speed=1.0 m/s`，保持 `human_pos_k_base=3` 和 `human_vel_max_acc=0.5 m/s²`。速度限制同时作用于 CPID 累计速度、叠加回正及噪声后的目标速度、PhysX 人端滑动关节；命令仍通过原有加速度限幅和子步斜坡执行。限制 CPID 累计状态可防止其在持续目标误差下无限累积并压过有限回正项；没有新增梁角目标限幅或改变 NMPC。`human_vel_max_speed=0` 保持旧行为。这些是新的在线人模型条件，不能将其称为完全未修改的 simulation_02 人模型。

主要性能按用户要求仅统计完整 30 s 的首回合；`comparison.csv` 同时记录完整数量、全部首回合提前终止率、原生 evaluator 指标和 `all_episodes_*` 均值，便于检查排除早停带来的影响。各组 `summary.yaml` 保留原来的全回合 `metrics`，另增 `full_horizon_metrics`。`error_curves_full_horizon.csv` 和主要比较曲线只使用完整首回合，`error_curves.csv` 保留全部首回合可观测样本。任何早停及自动重置后的数据均不从原始归档删除。

```bash
# 在已配置好 Isaac Sim / Isaac Lab 的环境中运行；保留已有 Isaac 动态库路径。
export ACADOS_SOURCE_DIR=/path/to/acados
export LD_LIBRARY_PATH="$ACADOS_SOURCE_DIR/lib:$LD_LIBRARY_PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python3 -B scripts/online_human_intent_suite.py \
  --config online_human_intent_control/configs/evaluation_500.yaml \
  --output online_human_intent_control/results/my_closed_loop_suite \
  --validate-only

python3 -B scripts/online_human_intent_suite.py \
  --config online_human_intent_control/configs/evaluation_500.yaml \
  --output online_human_intent_control/results/my_closed_loop_suite

# 无需启动仿真，重新生成跨组比较；允许仅汇总已经完成的组别。
python3 -B scripts/online_human_intent_suite.py \
  --output online_human_intent_control/results/my_closed_loop_suite --summarize
```

批处理逐组启动独立进程，显存不会累积。重新运行同一命令会跳过配置一致且已完成的组别；遇到未完成目录会停止，保留原始数据供检查。不能仅根据进程退出码判断成功：Isaac `SimulationApp.close()` 可能在异常处理后以 0 结束，因此还必须检查 `run_status.yaml`。

目录结构为：`configs/` 保存各组输入配置；`runs/<estimator>__<strategy>__<human>/` 保存各组数据；`console/` 保存各组控制台；`checks/` 保存运行前检查；`comparison/` 保存跨组 CSV、PNG、PDF 与 `report.md`；`suite_status.yaml` 保存进度与各组墙钟耗时。

紧凑归档 `runner.archive_profile=compact` 保留全部回合、全部采样时刻，数组形状仍为 `(steps,500,...)`。`observations` 保留 11 维前缀，保存动作后球位置、人端速度、真实目标、无人机状态、控制参考、动作、累计及执行命令、接管时间、求解状态、失败回退、松弛量与耗时；`estimate` 使用估计器原始 float64。省略重复的未来常值参考、未执行悬停候选和贝叶斯后验诊断。完整诊断可用 `archive_profile=full`。归档方式不影响策略使用的观测或估计器计算。

```python
import numpy as np
with np.load('path/to/run/rollout.npz', allow_pickle=False) as data:
    estimates = data['estimate']           # 全部回合的向量化意图估计
    true_goals = data['step_pg']
    episode_ids = data['episode_id']
    cohort = data['sample_valid']          # 仅用于正式比较；不表示其他数据无效
    env_id, episode_id = 0, 1              # 也可以读取自动重置后的回合
    selected = episode_ids[:, env_id] == episode_id
    times = data['estimate_time_s'][selected, env_id]
    target_estimates = estimates[selected, env_id]
```

为减少大批量开销，acados 使用原生 `get_flat/set_flat` 传输所有预测点，仍执行相同的 SQP_RTI、约束、动作检查与 warm-start 平移。真实 acados 对照测试包含逐位一致的动作、状态码、代价、松弛量、warm start 和部分 reset。`runner.estimator_workers` 未设置时，128 环境以上的连续贝叶斯估计使用 8 个持久 CPU 进程，其余默认 1；可显式覆盖。工作进程采用 spawn，每个进程原样运行 registry 估计器的一个环境分区，逐周期同步返回，保持 float64、因果顺序与逐环境 reset；同样经过逐位一致性测试。工作进程错误会终止运行并保留错误上下文，不回退到另一种估计方法。

比较表中的误差单位为 m，图中为 cm。柱状图的误差区间为 2000 次独立回合 bootstrap 的 95% percentile 区间；曲线阴影为均值 ±1.96 SEM。后 5 秒指标只使用 `[25,30] s` 的实际样本，必须连同有效回合数和提前终止率解读。额外自动重置回合全部保存在 NPZ 和 episodes.csv 中，但不进入正式 500 回合统计。同 seed 不意味着严格配对实验。

运行版本或 CPU 并行方式不同的组别，其耗时不能直接比较；`comparison.csv` 包含 `acados_batch_io` 和 `estimator_workers`，每组另存源代码摘要。`random_ramp_dwell_num_segments=12` 仅用于满足原生任务对未启用随机参考的长时域初始化校验，本实验仍只采样 constant 目标。

## 10. 在线诊断发现的球坐标投影错误（2026-11-17）

本节记录 2026-11-17 的历史诊断。用户已在 2026-11-18 重新评估前删除旧实验结果；下述旧目录和诊断文件名仅说明历史证据来源，不代表它们仍在当前工作区，也不代表新一批实验的完成状态。

首次 500 环境评估中，`window_average / wait_then_hold / weak` 出现 51 次提前终止。它们都触发旧观测的 `pb < 0`，其中 1 次同时满足真实目标误差大于 0.5 m。不能据此认定球实际离开了梁：保持相同动作的独立几何诊断表明，51 次终止时，球沿实际梁轴的投影全部仍在合法区间内，范围为 **0.022915–0.299105 m**。诊断的动作、原始观测与正式运行逐位相同。

令球相对人端 holder 的世界坐标为 $(x,z)$，坐标原点常数 $C=L+r_{holder}-L_{slide}-b=0.75$ m。当前资产中的梁局部 X 轴为 $(\cos\theta,0,-\sin\theta)$，因此正确的 benchmark 坐标是

$$p_b=C-x\cos\theta+z\sin\theta.$$

旧代码计算的是

$$p_b^{old}=C-\frac{x}{\cos\theta}+(z-x\tan\theta)\sin\theta,$$

二者之差为

$$p_b^{old}-p_b=-\frac{2x\sin^2\theta}{\cos\theta}.$$

在本实验的几何范围内，这个偏差为负，且随梁倾斜迅速增大。因此接管后较大的梁角会造成虚假的低球坐标，并污染差分速度、人模型反馈、估计器输入和 NMPC 状态。修正后的公式与实际梁刚体四元数逆变换给出的投影最大误差约 $3.7\times10^{-7}$ m。

修正位于 `AerialBalanceEnv._compute_ball_position()`，保持坐标原点、正方向、观测顺序、控制接口、奖励公式与终止阈值不变。新增无需 Isaac 的旋转不变性测试，覆盖正负梁角、整个球区间、不同法向高度和批量环境平移；相关 30 项测试通过。旧日志不能通过后处理校正后充当新控制性能，因为旧动作和人模型已经使用了错误状态；必须重新运行闭环。

旧数据当时保存在 `closed_loop_20261117_500`，标记为 `superseded_geometry_bug`。诊断包括 `analysis/geometry_diagnostics.yaml`、逐终止帧 CSV、`geometry_projection.png/pdf` 以及 `checks/handoff_geometry_13s/rollout.npz`。修正后的历史运行使用独立的 `closed_loop_20261117_500_corrected_geometry` 目录；这两个旧结果目录均已删除。两种估计器仍使用原离线冻结参数；这些参数来自旧坐标数据，未重新选参，需在解读新结果时保留这一来源说明。

无人机命令方向另行检查，未发现反号。接口执行 $c_k=c_{k-1}+\operatorname{clip}(a_k)$；$c_k>0$ 表示向上的速度目标，$a_k>0$ 仅表示增加该目标。实测速度受 4 步动作延迟及低层速度响应影响，不能直接用动作符号与同一步实测速度符号比较。旧运行的累计命令递推最大残差小于 $10^{-7}$ m/s，悬停诊断的 4 步队列与 predictor 累计命令均完全一致。`step_executed_command_z` 已经过速度响应与底层模型补偿；检查纯动作延迟应使用 `step_delayed_command_z`。

放宽真实目标误差阈值不能解决上述问题：环境将梁角超限、球坐标越界和任务误差超限取逻辑或。当前目标位于 `[0.2,0.5] m`，若球坐标在 `[0,0.7] m` 内，真实目标误差本来就不超过 0.5 m。改成 0.7 m 不会取消球坐标越界这一独立条件。

修正投影并不保证闭环永不越界。新运行的 `window_average / wait_then_hold / weak` 仍有 12/500 个首回合在 11.23–14.08 s 提前结束，全部触发球位置下界。终止位置为 −0.00853 至 −0.000765 m，球速为 −0.579 至 −0.385 m/s，梁角为 +25.2° 至 +34.2°。它们不是旧公式造成的虚假越界，也不是浮点量级的误差。

将环境终止范围改为 `[-0.01,0.71] m` 会让这 12 个已记录的终止帧通过位置检查，但不能据此断言它们随后会恢复。以终止速度作匀速外推，仅需 2.8–22.5 ms 即到达 −0.01 m；控制周期为 16.7 ms。原始轨迹已经 autoreset，不包含放宽阈值后的真实运动。`analysis/analyze_boundary_margin.py` 可从保存数据重建这一统计和 `boundary_approach.png/pdf`，其中展示了冲向梁端、减速、继续外移的过程；当前日志不足以确认具体接触机制。

环境终止范围 `env.beam_position_min/max`、NMPC 软约束 `acados_nmpc_policy.constraints.ball_position_min/max` 和估计器支持区间有不同的含义。放宽终止范围只改变继续采集的条件；放宽 NMPC 约束会改变控制策略。当前在线配置校验器仍强制环境边界为 `[0,0.7]`，如需独立的边界容差实验，须先解除这一校验耦合，同时继续冻结估计器支持区间。求解状态为成功也不保证物理球坐标满足软约束。本批正式实验保持原有边界，未执行放宽边界的反事实实验。

### 主动控制为何可能比悬停更容易越界

对修正坐标后的失败环境 117、467，使用保存的观测、参考、人端速度及已提交动作历史离线重放前 674 步，CPU NMPC 输出与正式 GPU 运行逐位相同。这一检查没有运行 Isaac，也未修改控制器参数。环境 467 接管时球位置 0.3571 m、冻结参考 0.3644 m，但球速为 +0.6264 m/s。控制器连续降低无人机速度以增大正梁角、制动球的正向运动，初始控制方向合理；随后无人机下降到约 −1.44 m/s、梁角增大到约 +36°，球反向加速至 −2.22 m/s，构成严重过冲。

控制器在这些状态下并未预测到安全轨迹：10 s 时预测球位置最高约 0.735 m，10.33 s 时约 0.795 m，10.67 s 时预测最低约 −0.141 m。最后一个计划与同输入的非线性重新积分接近，表明预测越界并非仅是执行时才发生的偏差。当前 NMPC 使用 0.5 s 预测域和软位置约束，其成功状态不能当作安全保证。失控后期，单次 SQP_RTI 的计划状态与同输入非线性积分也出现明显偏差，不能将成功状态等同于完整非线性优化已收敛。

悬停的速度与加速度限制为 ±0.1 m/s、0.5 m/s²；接管后 NMPC 使用 5 m/s² 且累计速度不额外限幅，激励强度明显不同。名义模型也未描述梁端碰撞，且将未来人端速度保持为当前值。短预测域、接触、响应误差和人端反馈各自的因果贡献尚未用隔离实验确定。旧坐标版本的悬停延续数据不能直接充当修正版本的严格配对反事实结果。

详细记录与图见新结果目录的 `analysis/active_control_diagnosis.txt`、`controller_replay_cpu.yaml/npz` 和 `controller_predicted_boundary.png/pdf`；可用 `replay_controller.py` 与 `plot_controller_replay.py` 重建。图中的后续实际闭环会使用重新优化的动作和实测人运动，因此整条实际曲线与原计划的差不能直接解释为单纯模型误差。

### 持续跟随中的整体高度漂移及仿真中止

后续 `window_average / follow / weak` 完成 500 首回合，15 次终止均触发梁角条件，其中 6 次同时球坐标越界。然而其中 14 个终止帧的无人机速度绝对值超过 10 m/s，部分达到远超物理可信范围的数值；不能将这些当作普通梁角过冲。对 15 个回合积分动作后的实测人端速度，终止前累计下降约 1.971–1.991 m，与初始 holder 高度 2 m、地面高度 0 m 相对应，强烈提示接近地面后的接触失稳。积分是控制周期近似，未直接记录接触力，尚不能据此声称具体接触机制已完全验证。

这一模式与等待接管时的高速球过冲不同。例如环境 130 的真实目标为 0.496 m，而机器人参考保持在约 0.14–0.16 m；球被机器人保持在错误参考附近，人与无人机一起下降，8.7 s 时已下降约 1.95 m。悬停策略具有 `-height_kp * drz` 的高度恢复项；当前 NMPC 状态、代价和约束中没有绝对高度。目标冲突因此可能表现为球没有趋近真实目标、梁近似水平、整体高度持续漂移。不能预设主动控制总在帮助人的真实目标运动。

`window_average / follow / middle` 在第 1037 步（17.283 s）、环境 461 出现动作后球位置、人端速度、梁角和无人机速度均为 NaN；此时估计的人端累计下降约 1.979 m。适配器按既定规则抛出 `Nonfinite transition measurement`，批处理随之停止。该组已保存 1037×500 个动作转移，包含最后的异常帧；最后一帧没有发布估计，记录为缺失值。由于与 NaN 比较得到 false，当前环境的越界比较本身也未将该异常环境标记为 terminated，这应在后续异常处理设计中单独解决。

11 月 17 日这一批最终为 **4/12 组完整运行，1 组中止，7 组未启动**，未完成全部评估。当时归档保留了所有原始数据、额外 autoreset 回合及未完成回合；`result_validity.yaml` 和汇总报告明确标记异常。包含数值爆炸终止帧的误差不能作为正常物理性能进行排名。当时没有添加高度约束、改变人模型、放宽边界或跳过 NaN 继续评估。历史高度漂移证据与图位于 `analysis/height_drift_diagnostics.yaml`、`height_drift_terminal_cases.csv`、`height_drift.png/pdf` 和 `middle_follow_abort.yaml`；这些文件随旧结果一起删除。11 月 18 日的新实验按用户要求使用第 9 节的有界速度人模型。

## 11. 2026-11-18 评估结果：等待 15 s、有界速度人模型

新结果保存在 [`closed_loop_20261118_wait15_bounded_500`](../online_human_intent_control/results/closed_loop_20261118_wait15_bounded_500)。12 组全部完成，每组 500 个并行环境、500 个正式首回合，30 s 时长，seed 2026。人模型使用第 9 节参数，环境使用修正后的梁轴投影；NMPC 设计和离线估计器参数保持冻结。`frozen_inputs/` 保存实际输入快照，所有组的仿真和策略源码摘要一致。

下表为最后 5 s 的球相对真实目标 MAE，单位 **cm**，仅统计完整 30 s 首回合。除 weak 的 average-position 等待组为 481 回合、贝叶斯等待组为 480 回合外，其余均为 500 回合。

| 估计器 | 控制策略 | weak | middle | strong |
|---|---|---:|---:|---:|
| average-position | 等待 15 s 后冻结 | 4.206 | **0.587** | **0.349** |
| average-position | 持续跟随 | 17.302 | 17.282 | 17.267 |
| 连续贝叶斯（人响应） | 等待 15 s 后冻结 | 3.237 | 1.946 | 1.779 |
| 连续贝叶斯（人响应） | 持续跟随 | **1.371** | 1.138 | 0.948 |

weak 下贝叶斯持续跟随同时降低全程球 MAE（3.454 cm；average-position 等待为 10.079 cm），且没有早停。middle 和 strong 下，average-position 等待冻结在全程与末段球 MAE 上均最小。贝叶斯持续跟随的末段误差在三档人模型中都低于贝叶斯等待，但 middle、strong 的全程误差略高于贝叶斯等待，不能仅凭末段结果宣称全程均占优。

average-position 持续跟随的三档结果接近：初始球与真实目标平均距离约 17.568 cm，最后时刻仍约 17.26–17.29 cm，首尾球位置平均绝对变化仅约 1.38 cm。估计器每步仍在更新；结果与机器人跟随当前位置形成的错误参考维持现象一致，而非“估计代码没有更新”。贝叶斯持续跟随的最后 5 s 意图 MAE 分别为 1.361、1.158、0.977 cm。

6000 个正式回合中，5961 个完整运行 30 s；39 个提前终止（0.65%），全部来自 weak 的两个等待组（19 和 20 个），均触发球位置边界，其中合计 2 个同时触发目标误差条件，没有梁角终止。主要性能按用户要求排除这些早停，但完整数据、早停率和包含早停的均值均保留，不能将主要误差当作无条件全样本性能。

全部记录中人的实测速度峰值为 0.374627 m/s，相对 reset 高度范围为 [-0.578714, 0.578199] m；没有发现本次实验中的持续无界下降或 NaN/Inf。这是 30 s 轨迹的观测结果，不是无限时域位置有界性的证明。人的 CPID 累计速度和最终速度均满足 1 m/s 限制。

归档保留 **10,800,000 条状态转移、6039 段回合轨迹**，包括 39 段自动 reset 后的未完成轨迹。每组 `rollout.npz` 的 `estimate` 为 `(1800,500)`、float64；没有按回合拆分文件，没有对时间下采样。读取额外回合用 `episode_id`；`sample_valid` 只表示是否属于正式首回合。

- [中文结果与说明](../online_human_intent_control/results/closed_loop_20261118_wait15_bounded_500/comparison/findings_zh.md)
- [关键指标表](../online_human_intent_control/results/closed_loop_20261118_wait15_bounded_500/comparison/key_results.csv) 与 [完整比较表及 95% 区间](../online_human_intent_control/results/closed_loop_20261118_wait15_bounded_500/comparison/comparison.csv)
- [性能比较图](../online_human_intent_control/results/closed_loop_20261118_wait15_bounded_500/comparison/performance_comparison.png) 与 [球误差、估计误差曲线](../online_human_intent_control/results/closed_loop_20261118_wait15_bounded_500/comparison/error_trajectories.png)，同目录有 PDF
- [参数与归档核查](../online_human_intent_control/results/closed_loop_20261118_wait15_bounded_500/analysis/data_audit.yaml) 与 [完成状态](../online_human_intent_control/results/closed_loop_20261118_wait15_bounded_500/result_validity.yaml)

本次人模型速度限制的轻量测试、配置及 runner 回归、球位置投影测试共 109 项通过、1 项跳过；这不是整个仓库测试集的结果。未新增纯悬停或已知目标参照组，未重新选择估计器超参数或调优 NMPC。跨组不是严格配对实验，计时也代表 500 环境整批开销。

## 12. 综合比较：历史悬停、离线估计与已知目标 NMPC

后续综合比较输出到 [`comprehensive_20261118`](../online_human_intent_control/results/comprehensive_20261118)，仅生成两张图（各有 PNG、PDF）：

- `error_trajectories`：第一行 Ball MAE、第二行 Intent MAE；三列为 weak、middle、strong。
- `performance_boxplots`：第一行 Ball MAE、第二行 Intent MAE；三列为 first 5 s、entire、last 5 s，每列再按三档人模型分组。箱线图的统计样本是每回合的窗口 MAE，不是每帧误差。纵轴使用对数尺度，同时展示毫米级及十几厘米级误差，保留全部离群点，不截断或替换误差值。

Ball 比较既有四种在线方法、`logs/human_behavior/*_02` 的历史随机悬停和新增已知目标 NMPC。Intent 比较四种在线估计与 `simulation_02/formal_001` 中 `window_average/full`、`bayes_continuous/response` 的原有测试集预测。两行使用独立图例；已知目标不参与 Intent 比较。

历史悬停每档 1000 回合、20 s；离线预测每档仅使用原来的 800 个测试回合、20 s，不把选参训练集加入估计性能。在线与新增已知目标每档 500 个正式回合、30 s。轨迹保留各自时长，20 s 之后不补齐或外推历史数据。

统一窗口为 `(0,5]`、`(0,T]`、`(T-5,T]`，首尾均 300 帧；T 分别为 20 s 或 30 s。此前在线报告的最后 5 s 包含 t=25 s，共 301 帧；综合比较从原始数组重新计算 300 帧，因此尾窗结果允许微小差别。图只使用完整首回合，排除数量记录在 `source_cohorts.csv`，原始早停及额外回合均保留。冻结策略的 Intent MAE 仍是每步发布的估计误差，并非冻结控制参考的误差。

已知目标数据独立保存到 [`known_goal_20261118_500`](../online_human_intent_control/results/known_goal_20261118_500)。新入口读取上次在线运行的 `resolved_config.yaml`，核对环境物理实现和 NMPC 源文件摘要，复用相同环境、人模型、目标采样、seed、时长、延迟和控制器设置。`KnownGoalPolicy` 从 t=0 直接将真实目标及原始 preview 传给 acados，不创建估计器，不执行随机悬停。`extras` 仍只传实测人端速度。归档沿用共享格式，`estimate` 全为 NaN，明确表示“不适用”，不是推断失败；`estimator_used=false` 记录在 `resolved_run.yaml` 中。

```bash
# 单档已知目标评估；output 必须是尚不存在的新目录。
python3 -B scripts/known_goal_nmpc_eval.py \
  --source-run online_human_intent_control/results/closed_loop_20261118_wait15_bounded_500/runs/window_average__follow__weak \
  --output online_human_intent_control/results/my_known_goal/runs/known_goal__weak \
  --headless

# 只验证源版本和输入，不启动 Isaac。
python3 -B scripts/known_goal_nmpc_eval.py \
  --source-run online_human_intent_control/results/closed_loop_20261118_wait15_bounded_500/runs/window_average__follow__weak \
  --output online_human_intent_control/results/my_known_goal/runs/known_goal__weak \
  --validate-only

# 从三档已知目标和既有归档重建综合比较，无需启动仿真。
python3 -B scripts/compare_human_intent_control.py \
  --known-goal online_human_intent_control/results/known_goal_20261118_500 \
  --output online_human_intent_control/results/comprehensive_20261118
```

比较目录还保存 `episode_window_metrics.csv`、`summary.csv`、`error_curves.csv`、`source_cohorts.csv`、`comparison_protocol.yaml` 和[中文 Markdown 报告](../online_human_intent_control/results/comprehensive_20261118/report_zh.md)。报告使用 `$...$` 行内公式和独立行的 `$$...$$` 块公式，适用于 VS Code Markdown Preview。历史 02 保留当时记录的球坐标及人模型，没有按当前几何实现和新增限速重跑，因此是背景参照，不能解释为完全同条件或严格配对的控制消融。

新增已知目标实验三组均完成 500/500 回合，无提前终止，共保留 2,700,000 条状态转移。weak、middle、strong 的全程球 MAE 分别为 1.044、1.055、1.055 cm，最后 5 s 分别为 0.177、0.176、0.174 cm。`known_goal_20261118_500/validation.yaml` 记录逐组核查：从首步使用真实参考、无估计器调用、有限物理状态和动作、predictor 与环境累计命令一致。

在四种未知目标方法中，weak 的球误差以贝叶斯持续跟随最小；middle、strong 则以 average-position 等待冻结最小（全程及末段均如此）。average-position 持续跟随的球误差和估计误差均维持在约 17.3 cm。贝叶斯等待冻结后仍继续计算的诊断估计误差明显增大，但该估计不再用于控制，需与冻结参考误差区分。已知目标结果说明当前控制器在目标准确时能够达到更小误差，但不能单凭这些不同闭环轨迹，将性能差距完全归因于估计器的静态精度。

本次新增已知目标策略、runner 兼容性和比较窗口的轻量测试共 24 项通过。`comprehensive_20261118/validation.yaml` 保存比较表的样本数、窗口长度和图表文件核查结果。

## 13. 等待组的方向性反馈分析

独立离线入口读取六个 `wait_then_hold` 组的归档，不启动 Isaac、不重新计算意图估计：

```bash
python3 scripts/analyze_human_directional_feedback.py \
  --suite online_human_intent_control/results/closed_loop_20261118_wait15_bounded_500 \
  --output online_human_intent_control/results/directional_feedback_wait_001
```

输出目录非空时拒绝覆盖；全部产物生成并验证输入哈希未变后，才将临时结果目录发布到指定位置。
可用 `--config analysis.yaml` 覆盖分析参数；完整实际参数写入输出的 `analysis_config.yaml`。距离和时间分箱固定，保持报告语义一致。
仅依赖 NumPy、Matplotlib 和 PyYAML，不依赖 pandas、Isaac 或 acados。

默认按控制激活时刻切分 0.5 s 非重叠窗口，使用冻结的 `policy_robot_target` 作为查询点。
窗口内最大跟踪误差及位置极差均不超过 5 mm，球速不超过 0.02 m/s、梁角不超过 2°、角速度不超过 0.1 rad/s，才判定为稳定。
实测人端速度均值绝对值超过 0.002 m/s 才形成方向回答。当前坐标约定下，正确回答满足 `(q-g)*mean(h)>0`。
同时保存基于实际球位置的辅助判据、球跨越目标的标记，以及机制诊断字段。
稳定与回答筛选不读取真实目标；内部 PID 和回中项仅用于解释。

主统计保留全部正式首回合的有效前缀，包括提前结束回合；reset 后回合不纳入。
多窗口比率先在回合内计算，再对回合等权平均，采用 2,000 次整回合 bootstrap。
首次可执行查询每回合最多一个样本，正确率使用 Wilson 95% 区间；无回答回合保留在覆盖率分母。
距离分箱按左右目标方向分别计数，不能由单侧数据生成双侧证据结论。

[中文报告](../online_human_intent_control/results/directional_feedback_wait_001/report_zh.md)、
逐窗口 CSV、逐回合首次查询、距离/时间/侧别汇总、预设敏感性结果和 PNG/PDF 图表均在同一目录。
`source_manifest.json` 保存输入和分析代码哈希、运行命令及版本。
该分析验证已有仿真状态下的反馈可用性，不等于验证同一人在连续二分查询中的换向、二分收敛或真人泛化。

针对分析器的轻量验证：

```bash
PYTHONPATH=. python3 -m pytest -q tests/test_human_directional_feedback.py
```

## 14. 垂直速度权重调度：100 回合探索性比较

独立入口 `scripts/velocity_weighting_suite.py` 只比较连续贝叶斯估计 + `follow`。
七个方案为 `full`、`constant`、`time`、`raw`、`raw_time`、`calibrated`、`calibrated_time`。
三档 human 每方案 100 个并行环境，只统计其首回合，seed=2027、30 s、60 Hz、4 步动作延迟。
运行前仅对 weak human 的七个方案使用 2 个并行环境做完整 30 s smoke，seed=202699。
新协议共 14 个 smoke 回合和 2,100 个比较回合；不重跑 average-position 等待冻结，也不安排新的 500 回合评估。
`velocity_weighting_100_20261119_001` 在用户缩减 smoke 范围前已完成的 middle/strong smoke 会保留，另行记录为额外验证；不进入性能比较。

### 控制语义与兼容性

配置中缺少 `velocity_weighting` 时保持原路径。新增配置示例：

```yaml
velocity_weighting:
  mode: raw_time
  alpha_min: 0.3
  constant: 0.5
  ramp_seconds: 4.0
  smoothing_seconds: 0.75
  calibration_file: null
  audit: true
runner:
  archive_profile: weighted
```

`calibrated` 和 `calibrated_time` 必须提供冻结的 `calibration_file`。suite 对所有组加载同一个文件，以便记录可比较的校准诊断；非校准方案不会将该置信度用于动作调度。
不改变 `control.strategy`、环境、人模型、evaluator、NMPC 模型、代价或预测域。

`AcadosNMPCPolicy.act(..., command_weight=None)` 接收可选 `(num_envs,1)` 张量，数值须有限且属于 `[0,1]`。
记上次实际提交累计命令为 $u_{k-1}$，本步候选增量为 $a_k$：

$$
u_k^{nominal}=u_{k-1}+a_k,\qquad
u_k^{requested}=\alpha_k u_k^{nominal},\qquad
a_k^{submitted}=\mathrm{clip}(u_k^{requested}-u_{k-1},\,-a_{max}\Delta t,\,a_{max}\Delta t).
$$

随后仍由原接口执行累计速度上限规则；本 suite 保持累计速度不额外限幅。
先使用原队列预测、求解，再加权本次候选绝对速度，最后只调用一次 `update_after_action()`，将同一增量提交给环境。
权重为 1 的行直接保留原增量，避免浮点重构差异。仅成功求解并启用 NMPC 的行应用权重；首步悬停和失败零增量回退保持原行为。
下一次求解读取实际提交的命令，不维护未加权的累计命令。历史队列仅正常出队和追加；保留条目逐位比较。

估计器在物理转移结束后更新，新的诊断只供下一步动作使用；权重、估计器、follow 时钟和队列均支持逐环境重置。
在线策略不读取真实目标。运行审计采用 `atol=1e-6, rtol=0` 对比 predictor、环境累计/延迟命令，非有限物理状态或非法后验诊断触发失败并保留现场。

### 不确定性与冻结校准

使用目标边缘方差 $s_k^2=\operatorname{Cov}[G,G]$ 和先验方差 $s_0^2=0.7^2/12$：

$$
c_{raw}=\mathrm{clip}(1-s_k^2/s_0^2,0,1),\qquad m(t)=1-e^{-t/4}.
$$

`c_raw` 仅表示方差收缩程度，不解释为正确概率。容差 `1e-10 m²` 内的微小负方差截零，其余非法值报错。
动态目标权重依次使用 $m$、$c_{raw}$、$mc_{raw}$、$c_{cal}$、$mc_{cal}$ 作为因子 $f$：

$$
\alpha_k^*=0.3+0.7 f_k,\qquad
\alpha_k=\alpha_{k-1}+(1-e^{-\Delta t/0.75})(\alpha_k^*-\alpha_{k-1}).
$$

时间从首次激活 follow 开始；动态方案首次权重为 0.3。`full=1`、`constant=0.5` 不平滑。
置信度变差时允许权重回落；不使用历史最大值，不强制到时切换至 1。

历史来源固定为 `closed_loop_20261118_wait15_bounded_500/runs/bayes_continuous__follow__{weak,middle,strong}`。
仅重建历史首次后验及每 0.5 s 后验，不启动历史仿真；重建中位数与已存值偏差必须不超过 `1e-7 m`。
按 env_id 使用 seed=20261119 划分 70% 拟合、30% 留出，同编号跨三档共享划分。
三档等权、回合等权，以 $|\hat g-g_h|\le0.02m$ 为标签执行 NumPy 加权 PAVA。
线上只对 `c_raw` 做冻结节点线性插值，超出节点范围取端点值；时间、human 类别、真实目标和人内部参数均不作为输入。
模型保存来源 SHA256、分组清单、拟合节点、估计器参数和版本。报告历史留出的可靠性、Brier、10 个等宽箱 ECE。
本次 seed=2027 轨迹只评价控制与校准适用性，不参与拟合或重跑选参。

### 运行和恢复

使用项目的 Isaac Sim / Isaac Lab / acados 环境。确保 acados 共享库可加载，例如在已配置 `ACADOS_SOURCE_DIR` 后：

```bash
export LD_LIBRARY_PATH="${ACADOS_SOURCE_DIR}/lib:${LD_LIBRARY_PATH}"
python3 -B scripts/velocity_weighting_suite.py --validate-only

# 新目录完整执行，单次只启动一个 Isaac 实例。
python3 -B scripts/velocity_weighting_suite.py --stage all

# 或分阶段执行；后续阶段显式恢复同一冻结协议。
python3 -B scripts/velocity_weighting_suite.py --stage calibrate
python3 -B scripts/velocity_weighting_suite.py --stage smoke --resume
python3 -B scripts/velocity_weighting_suite.py --stage runs --resume

# 保留失败现场并使用新的 attempt 目录重试。
python3 -B scripts/velocity_weighting_suite.py --stage all --resume --retry-failed

# 不启动 Isaac，从原始轨迹重建报告。
python3 -B scripts/velocity_weighting_suite.py --stage analyze
```

上面的完整执行与分阶段执行是两种选项；已有目录不能作为新实验覆盖。
默认结果目录为 `online_human_intent_control/results/velocity_weighting_100_20261119_001/`，可用 `--output` 指定新 run ID。
`--config` 可指定同结构模板，`--historical-source` 指定历史归档根目录；历史仍须是 seed=2026 的 Bayesian-follow。
恢复时核对冻结配置、输入和源码摘要，仅跳过完整且审计通过的匹配组；七组 weak smoke 通过才启动三档的 100 回合比较。

目录包含 `protocol/` 参数、输入与源码快照，`diagnostics/` 后验重建，`calibration/` 冻结模型与留出诊断，
`smoke/`、`runs/` 各组 attempt，`comparison/` 图表与中文报告，`console/` 子进程日志。
`weighted` 归档新增动作前估计/方差/分位数/时间戳、原始与校准评分、目标与实际权重、候选增量/绝对速度、加权请求、最终命令、限幅/回退/生效标志、提交前后队列。
原 `compact`、`full` 及旧归档分析入口保持兼容。字段使用 `velocity_weight` 命名，与梁角加速度 `alpha` 区分。

### 分析口径

固定窗口 `(0,5]`、`(0,30]`、`(25,30]`。完整 30 秒首回合用于主误差比较，同时提供全部有效首回合前缀及样本数；额外 autoreset 回合仍保存在原始归档中。
指标包括球和意图的 MAE/RMSE、回合均值/中位数/分布，早停与终止原因、原生成功率、求解失败率，提交/执行速度及增量 RMS、命令总变化量、限幅率，权重时间轨迹和达到 0.9 的时间/未达到比例。
误差采用物理转移后位置和已发布估计；校准可靠性采用动作前估计和置信度。不能以幸存回合低误差单独宣称改进。
每组进行 2,000 次独立整回合 bootstrap，保存均值描述性 95% 区间和相对 `full` 的差值区间；同 seed 不当作严格配对。
输出 CSV、PNG/PDF 和 `comparison/report_zh.md`。结论只针对 100 回合、单 seed 的探索性趋势，不作跨 seed 稳健性判断。

针对性与兼容性检查：

```bash
PYTHONPATH=".:tests:${PYTHONPATH}" python3 -B -m pytest -q \
  tests/test_velocity_weighting.py tests/test_velocity_weighting_protocol.py \
  tests/test_acados_nmpc_policy.py tests/test_online_human_intent_config.py \
  tests/test_online_human_intent_policy.py tests/test_online_human_intent_runner.py \
  tests/test_online_human_intent_scaling.py
```

### 本轮完成结果（2026-11-19）

`velocity_weighting_100_20261119_001` 已完成全部 21 组、2,100 个首回合，均跑满 30 s，零提前终止、零 NMPC 求解回退。
147 项针对性/回归测试通过，全部完成归档通过独立命令与因果时序审计，报告重建结果一致。
按缩减后的协议，必需 smoke 为 weak 七方案共 14 回合；用户调整前已完成的额外 8 回合单独保留，不计入性能比较。

全程球 MAE（cm）：

| 方案 | weak | middle | strong |
|---|---:|---:|---:|
| full | 3.442 | 3.289 | 3.140 |
| constant | 2.122 | 2.067 | 2.326 |
| time | 2.264 | 1.912 | 2.206 |
| raw | 2.186 | 1.818 | 2.032 |
| raw_time | 2.411 | 1.778 | 1.902 |
| calibrated | 2.271 | 1.803 | 1.977 |
| calibrated_time | 2.482 | 1.788 | 1.892 |

降低权重的全程误差收益较一致，但动态方案间多数直接差值区间仍跨零。
weak 的固定 0.5 均值和成功率最好，两个置信度与时间乘积方案存在持续摆动的离群回合；
middle/strong 的部分动态方案有额外收益迹象。历史校准在新控制轨迹上的概率解释明显变差，尚未显示一致控制收益。
这些结果不支持把“后期必须接近 1”作为优化目标，也不支持直接更换默认方案。

详细结论、区间、校准适用性和离群轨迹见
[中文趋势判断](../online_human_intent_control/results/velocity_weighting_100_20261119_001/comparison/interpretation_zh.md)，
全部窗口表见 [自动生成报告](../online_human_intent_control/results/velocity_weighting_100_20261119_001/comparison/report_zh.md)。
结论仅针对每组 100 回合、单 seed 的探索性比较。

## 15. raw 阈值调度：500 回合与综合比较

后续评估新增可选 `velocity_weighting.c_full`，表示允许全量控制的方差收缩阈值。
默认值为 1.0，保留旧 raw/raw_time 行为；取值范围为 `(0,1]`，非默认值仅适用于 raw/raw_time。
分数仍为方差收缩程度，不是经过概率校准的估计正确率；后验与估计器发布规则保持原样。

首次 500 回合评估（alpha_min=0，现保留归档）的固定配置为：

```yaml
velocity_weighting:
  mode: raw
  alpha_min: 0.0
  c_full: 0.6
  smoothing_seconds: 0.75
  calibration_file: null
  audit: true
```

$$
c_{\rm raw}=\operatorname{clip}(1-s_k^2/s_0^2,0,1),\qquad
\alpha_k^\star=\alpha_{\min}+(1-\alpha_{\min})\operatorname{clip}(c_{\rm raw}/c_{\rm full},0,1),\qquad
s_0^2=0.7^2/12.
$$

即本次目标权重为 `clip(c_raw / 0.6, 0, 1)`；方差下降 60% 时允许全量控制。
保留原首步悬停，首次激活 follow 时权重为 0；随后使用原 0.75 s 平滑器，置信度下降时允许权重回落。
不额外乘时间递增因子。加权仍只影响下一条候选绝对速度命令，不修改历史队列。

入口为 `scripts/raw_velocity_suite.py`，配置为 `online_human_intent_control/configs/raw_velocity_500.yaml`。
每档 weak/middle/strong 使用 500 个并行环境，统计 500 个首回合，共 1,500 回合，seed=2026。
沿用原 comprehensive 在线实验的冻结环境、NMPC、人模型及估计器输入；启动前逐字段核对环境、policy、hover、control、估计器参数和控制周期。
仍为 30 s、60 Hz、4 步动作延迟、无额外累计速度限幅。smoke 仅 weak、2 回合、seed=202699；所有 Isaac 实例串行运行。

```bash
python3 -B scripts/raw_velocity_suite.py --validate-only
python3 -B scripts/raw_velocity_suite.py --stage all
# 或分阶段：
python3 -B scripts/raw_velocity_suite.py --stage smoke
python3 -B scripts/raw_velocity_suite.py --stage runs --resume
python3 -B scripts/raw_velocity_suite.py --stage integrate
# 失败轨迹保留；重试使用新 attempt：
python3 -B scripts/raw_velocity_suite.py --stage all --resume --retry-failed
```

默认归档至 `online_human_intent_control/results/raw_velocity_500_20261119_001/`，包含冻结源码/输入、配置、console、smoke、三档 runs 和审计结果。
目录存在时拒绝覆盖；`--resume` 要求源码及配置哈希匹配。运行时和独立归档审计均核对提交命令、FIFO 历史、估计因果顺序与阈值平滑公式。

整合阶段将新方法 `bayes_follow_raw` 加入原 `comprehensive_20261118` 的两张图、CSV 与中文报告。
旧方法只读取既有数据，不重跑 average-position 或其他基线；旧比较快照保存为新实验的 `protocol/comprehensive_before/`。
整合后逐项核对旧方法的窗口、轨迹、汇总和样本来源数值保持不变。
图表仍使用完整首回合和原三个时间窗口，排除的早停回合数量在 `source_cohorts.csv` 中保留，早停本身必须随性能一起解释。
新结果与旧 100 回合 raw 参数不同，不合并样本；同 seed 不视为严格配对。

也可显式重建综合比较：

```bash
python3 -B scripts/compare_human_intent_control.py \
  --raw-velocity online_human_intent_control/results/raw_velocity_500_20261119_001 \
  --output online_human_intent_control/results/comprehensive_20261118
```

已整合目录会从 `comparison_protocol.yaml` 继续读取新增 raw 来源，后续省略 `--raw-velocity` 重建也会保留该条目。

### 首次 alpha_min=0 的完成结果（2026-11-19，保留归档）

三档各 500 个首回合已全部跑满 30 s，零提前终止、零 NMPC 求解回退；weak smoke 2 回合也完成。
4 个归档均通过独立命令、FIFO 历史、因果顺序和权重公式审计。
102 项不同的针对性/回归测试通过；运行源码与冻结输入哈希核对通过。
综合比较新增 6 个指标/分组数据集、9,000 行回合窗口指标；原 4 份 CSV 中旧方法的数值逐项保持不变。

| human | 球 MAE：full → raw (cm) | 估计 MAE：full → raw (cm) | 原生成功率：full → raw |
|---|---:|---:|---:|
| weak | 3.454 → 3.214 | 2.788 → 2.556 | 56.4% → 57.6% |
| middle | 3.311 → 1.824 | 2.612 → 1.562 | 69.2% → 87.8% |
| strong | 3.202 → 1.910 | 2.472 → 1.517 | 77.8% → 98.6% |

middle/strong 的三个窗口均显示误差下降；独立整回合 2,000 次 bootstrap 差值区间均低于零。
weak 全程两项误差的差值区间均跨零，末 5 秒反而退化：球 MAE 从 1.371 增至 1.882 cm，估计 MAE 从 1.360 增至 1.781 cm。
这些是单 seed 下的描述性趋势，未做多重比较校正，不作跨 seed 稳健性判断。

三档最终平均权重分别为 0.807、0.842、0.826；未曾达到 0.9 的回合比例分别为 62.8%、74.0%、83.0%。
该阈值方案不保证最终权重达到 1，实际是否饱和取决于后验方差收缩。

完整结果与三窗口区间见 [raw 500 回合报告](../online_human_intent_control/results/raw_velocity_500_20261119_001/comparison/report_zh.md)，
综合图表见 [comprehensive 报告](../online_human_intent_control/results/comprehensive_20261118/report_zh.md)。
此处保留首次评估的历史报告。复评替换 comprehensive 后，旧版分析脚本直接读取当前综合目录，
不再适合直接执行；复核旧 raw 的窗口指标应读取新实验目录的 `protocol/comprehensive_before/` 快照。
新实验的分析脚本改为读取自己的 `comparison/comprehensive_snapshot/`，避免后续替换改变其分析输入。

### alpha_min=0.3 复评：替换当前综合比较

新配置为 `online_human_intent_control/configs/raw_velocity_500_alpha03.yaml`。
只把上述 500 回合配置中的 `alpha_min` 从 0.0 改为 0.3；`c_full=0.6`、
0.75 s 平滑、seed=2026、三档各 500 个首回合及冻结输入全部保持一致。
首次 follow 激活使用 0.3，后续目标权重为 `0.3 + 0.7 * clip(c_raw / 0.6, 0, 1)`。
方差收缩 60% 仍允许目标权重为 1，实际权重保留平滑与回落机制。

按本次请求跳过 smoke，直接串行执行三个 500 回合实验：

```bash
python3 -B scripts/raw_velocity_suite.py \
  --config online_human_intent_control/configs/raw_velocity_500_alpha03.yaml \
  --output online_human_intent_control/results/raw_velocity_500_alpha03_20261119_001 \
  --skip-smoke --stage all
```

可追加 `--validate-only` 仅检查配置、`--resume` 继续相同冻结配置，或
`--stage integrate` 从完成的归档重建综合比较。需要重试时追加 `--retry-failed`，
保留失败 attempt。使用 `--resume` 时也须保留原先的 `--skip-smoke` 选择；
不传该选项仍使用原来的 weak-only smoke 要求。

新结果只替换 `comprehensive_20261118` 中现有的 `bayes_follow_raw` 条目，
不增加第二条 raw 曲线，也不合并两种参数的回合。图例、公式与参数说明从冻结配置读取。
整合前的综合比较保存在新目录的 `protocol/comprehensive_before/`，
旧 alpha_min=0 的原始轨迹及其报告继续保留。全部非 raw 方法的四份 CSV 数值逐项核对不变。
新旧权重下限之间的分析使用各自的 500 个回合；同 seed 不视为严格配对。

#### 复评完成结果（2026-11-19，当前 comprehensive 使用）

三档各 500 个首回合全部完成 30 s，零提前终止、零 NMPC 求解回退；本次没有运行 smoke。
108 项针对性/回归测试通过，三个归档均通过命令、历史队列、因果时序与权重公式审计。
综合比较中的 raw 数据已替换：9,000 行窗口指标、10,800 行误差轨迹、18 行汇总和 6 行样本来源。
其余方法数值逐项不变，8 份 CSV/协议/报告/PNG 产物在省略 raw 参数的独立重建中逐字节一致。

| human | 球 MAE：full → raw (cm) | 估计 MAE：full → raw (cm) | 原生成功率：full → raw |
|---|---:|---:|---:|
| weak | 3.454 → 2.276 | 2.788 → 1.997 | 56.4% → 70.8% |
| middle | 3.311 → 2.029 | 2.612 → 1.605 | 69.2% → 90.2% |
| strong | 3.202 → 2.264 | 2.472 → 1.757 | 77.8% → 97.2% |

相对 full，三档的全程球误差和估计误差均下降，独立整回合 2,000 次 bootstrap 差值区间均低于零。
weak 的末 5 秒也改善：球 MAE 从 1.371 降至 0.810 cm，估计 MAE 从 1.360 降至 0.886 cm。

相对上一组 alpha_min=0，提高下限使 weak 全程球/估计 MAE 分别下降 29.2% / 21.9%；
middle 全程球 MAE 上升 11.2%，估计 MAE 上升 2.7%（该估计误差差值区间跨零）；
strong 全程球/估计 MAE 分别上升 18.5% / 15.8%。因此提升下限对三档的影响并不一致。
原生成功率相对旧 raw 分别为 57.6% → 70.8%、87.8% → 90.2%、98.6% → 97.2%。

最终平均权重为 0.896、0.885、0.877，未曾达到 0.9 的回合比例为 43.0%、51.8%、59.6%。
结论只针对这一个 seed；描述性区间不作跨 seed 稳健性或多重比较校正后的显著性声明。

[新 500 回合报告与新旧参数对照](../online_human_intent_control/results/raw_velocity_500_alpha03_20261119_001/comparison/report_zh.md)
包含全部三窗口区间、有效样本数、控制量和权重诊断。原 alpha_min=0 归档完整保留。

补充分析使用本次综合结果快照，可独立重建：

```bash
python3 -B online_human_intent_control/results/raw_velocity_500_alpha03_20261119_001/comparison/analyze_results.py
```

## Reactive 与 measured NMPC 的四组对照

在仓库根目录、Isaac Sim Python 环境中运行以下入口。默认输出为
`online_human_intent_control/results/reactive_follow_500_20261201_001/`，
用 `--output` 指定其他实验目录。

```bash
python -m online_human_intent_control.reactive_suite --stage validate
python -m online_human_intent_control.reactive_suite --stage all
python -m online_human_intent_control.reactive_suite --stage runs --resume --retry-failed
python -m online_human_intent_control.reactive_suite --stage report
```

每种估计器（5 s window average、连续贝叶斯 response）与权重（full、raw）组合内，
比较 `policy_overrides.human_motion.enabled=false` 的 reactive 控制器与取 true 的 measured 控制器。
这个参数控制 NMPC 和四步延迟预测器对当前人端速度的使用。实际人行为及转移后送给估计器的人速度均保留。
按组使用 weak、middle、strong 三种行为以及 500 个首回合，时限 30 s、60 Hz、seed 2026。
四种 reactive 组合和 measured + window average + raw 新跑，另外三种 measured 组合引用冻结归档。

window average 以每次转移后的球位置发布窗口均值，积满 300 帧后滑动。full/raw 窗口组额外记录
`window_count`、`window_mean`、`window_variance`、`window_std`，时间为同帧 `estimate_time_s`。
动作前使用的方差为 `policy_velocity_weight_window_variance`。窗内方差采用总体方差，单样本为零，
仅吸收实际观测，不除以样本数估算均值标准误。贝叶斯组使用目标的边缘后验方差。
两种 raw 均采用 `0.3 + 0.7 * clip((1 - variance / (0.7²/12)) / 0.6, 0, 1)`
作为目标权重，首次 follow 使用 0.3，此后按 0.75 s 平滑实际权重。
首步沿用悬停，第二步即可跟随。

套件依次启动一个 Isaac 实例，保存每组配置、逐步轨迹、输入哈希、命令和估计时序审计。
恢复时验证冻结配置、源码和已完成归档。失败组在显式重试时创建新的 attempt。
报告读取 24 个单元的首回合，在每档、每种估计器与权重下给出 reactive 减 measured 的误差与成功率差值，
并给出两种控制器下的 raw 减 full、以及两者的差中差。使用各单元独立整回合 bootstrap，
保留早停的有效前缀、终止原因及求解回退。比较产物见运行目录下的 `comparison/report_zh.md`。

本次评估完成于 2026-12-01。新跑的 7,500 个首回合全部达到 30 s，零提前终止、零求解回退。
与相同估计器及权重的 measured 对照相比，reactive + 窗口均值在六个组合中的球全程 MAE
降低 8.00–8.80 cm。reactive + 贝叶斯 raw 在三档取得 2.064、1.898、2.086 cm 的球 MAE。
窗口 raw 在全部有效 follow 步请求权重 1，实际权重均在约 1.48 s 达到 0.9。
详见[本轮中文报告](../online_human_intent_control/results/reactive_follow_500_20261201_001/comparison/report_zh.md)及[整回合差值区间](../online_human_intent_control/results/reactive_follow_500_20261201_001/comparison/contrasts.csv)。

## Reactive NMPC 动作权重消融与隐藏目标切换

独立实验入口 `online_human_intent_control.weight_ablation` 比较 reactive NMPC、原连续贝叶斯估计器和 follow 的七种权重设置。固定系数为 0.30、0.50、0.75、0.90、1.00，另有时间递增（4 s）和原始后验方差调度（先验方差 0.7²/12、收缩阈值 0.6）。两种动态方案从 0.3 开始，平滑时间常数 0.75 s。仅新提交的候选绝对速度参与加权。固定 0.75 根据之前独立的 reactive 归档预选。

使用本项目的 Isaac Sim 与 acados 环境，将 acados 的 lib 目录追加到已有共享库搜索路径，并设置 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`。从仓库根目录运行以下命令。单独运行 smoke 后接 runs 时需要 `--resume`。中断的 attempt 会保留，重试使用 `--resume --retry-failed`。

```bash
python -B -m online_human_intent_control.weight_ablation --stage validate
python -B -m online_human_intent_control.weight_ablation --stage all
python -B -m online_human_intent_control.weight_ablation --stage report
```

协议位于 `online_human_intent_control/configs/reactive_weight_ablation_100.yaml`。可选实验字段 `goal_switch: {seconds: 20, min_jump_m: 0.10}` 将初始常值目标保持至第 1,200 次转移结束。在第 1,201 次转移的无人机动作选定之后、人的动作准备之前，runner 更新当前环境的任务目标。每个环境从初始目标两侧可行区间按长度均匀采样新目标，独立随机数流按 seed、人行为、环境及回合编号派生。policy、估计器、延迟队列、人模型和时间调度继续使用原状态。`schedule_second_goal` 仅供轨迹审计，物理转移的真实标签是 `step_pg`。

正式比较使用 seed 2027，每组 100 个并行环境的首回合，固定目标 30 s 和切换目标 40 s 各 21 组。先用 seed 202699 跑 2 环境的 weak + raw 切换 smoke。默认结果根目录为 `online_human_intent_control/results/reactive_weight_ablation_100_20261202_001/`。每个正式组审核轨迹和命令，核对同场景同人档的初始状态和目标清单。可用 `--output` 指定新目录。

主指标分别为 30 s 全程及切换后 20 s 的回合级球 MAE，并单列切换后前 5 s、估计误差和实际平均权重。恢复时间从切换计至球或估计首次连续 1 s 落在新目标 ±2 cm 内的确认时刻。原生成功率仍来自完整回合的 evaluator。报告包含完整回合及有效前缀的样本数、恢复者比例和整回合独立 bootstrap 差值区间。所有百分比区间和误差差值都限于单个 seed。

本轮 4,200 个正式首回合均完成，全部 882 万次转移通过命令审计。在两种任务、三档行为的六个主要比较中，固定 0.50 均比全量控制降低球 MAE；raw 的实际平均权重为 0.735–0.764，六组相对固定 0.75 的球 MAE 差值区间均低于零。施加权重的时间过程与闭环表现有关。raw 与纯时间调度的六组差值区间均包含零。目标跳变后首秒，三档 raw 的估计 MAE 增加 14.58–14.90 cm，后验标准差仅增加约 0.01–0.02 cm，实际平均权重略升，随后才回落。该方差信号对突然的目标改变反应较慢。详见[中文消融报告](../online_human_intent_control/results/reactive_weight_ablation_100_20261202_001/comparison/report_zh.md)及[切换响应图](../online_human_intent_control/results/reactive_weight_ablation_100_20261202_001/comparison/switch_raw_response.png)。

## 不知道目标切换时刻的连续贝叶斯回放

[估计器设计、盲回放协议与复现命令](../online_human_intent_control/intent_change_replay/README.md)描述原估计器、短滑窗估计器，以及只允许目标跳变并保留人响应增益的贝叶斯滤波器。实验读取 reactive + raw 的 600 个已归档首回合，按环境编号隔离开发与留出，分别评分后验和重建权重的响应。

[本轮留出结果](../online_human_intent_control/results/intent_change_replay_20261203_001/comparison/report_zh.md)中，30 s 平均保持时间的变点模型相对原方法将切换后前 5 s 估计 MAE 降低 2.17 cm，固定目标全程 MAE 增加 0.34 cm。三秒内平滑权重回落确认率提高 9.5 个百分点，三种方法的首秒确认率都为零。

## 变点贝叶斯闭环权重消融

`bayes_changepoint` 将盲回放验证过的共享人响应增益滤波器接入 reactive NMPC 的 follow 策略。配置沿用连续贝叶斯的 `estimator.source_run` 和 `selection_key`，并可用 `changepoint_selection` 指向冻结的盲回放 selection.yaml。其相邻 sources.yaml 必须通过哈希和响应模型匹配检查。默认选型为平均保持时间 30 s，以及目标和两个增益上的 129 × 24 × 24 节点。详见[滤波器设计与观测模型](../online_human_intent_control/intent_change_replay/README.md)。

每个环境维护独立的后验和上一帧实测人速度。首步悬停，转移结束后初始化人速度并发布均匀先验。之后的每次更新使用动作前的球位置和速度、动作后的实测人速度。中位数、目标边缘方差和七个分位数自下次决策起生效。环境改变人的目标时，滤波器持续推断。首帧无似然，两个分支的对数预测密度标记为 NaN。轨迹还记录本步后验跳变概率和分支间方差贡献，单位分别为无量纲和 m²。

运行前激活项目 Isaac 环境并配置 acados 动态库。每次仅启动一个仿真实例。

```bash
python -m online_human_intent_control.changepoint_weight_ablation --stage validate
python -m online_human_intent_control.changepoint_weight_ablation --stage all
# 从已核验的阶段继续，失败重试写入新的 attempt
python -m online_human_intent_control.changepoint_weight_ablation --stage runs --resume --retry-failed
python -m online_human_intent_control.changepoint_weight_ablation --stage report
```

结果保存到 `online_human_intent_control/results/changepoint_weight_ablation_100_20261203_001/`。六条历史轨迹使用留出集中最小的环境编号逐帧验证。weak 切换 raw 的 2 个 smoke 回合需通过独立盲回放。正式组沿用 30/40 s 两项任务、三档人、五个固定系数、time 和 raw，共 4,200 个首回合，seed 2027。raw 沿用 0.3 起点、0.6 方差收缩阈值和 0.75 s 平滑常数。速度权重只作用于将要提交的候选绝对速度。

以完整回合的固定目标全程、切换后 20 s 球 MAE 为主要指标，另列全部有效前缀、切换后 1/3/5 s 误差、权重回落、控制强度以及球和估计的恢复情况。原连续贝叶斯的 42 组轨迹单独读取，在相同任务和权重下对照。报告还比较两个估计器各自的 raw 减 time 之差，并按盲回放留出的 70 个环境编号重算。区间采用 2,000 次独立整回合 bootstrap，结论限定于本 seed。

本轮 4,200 个正式首回合全部跑满，共 882 万个转移通过命令审计。以 weak、middle、strong 为序，切换后 3 s 内确认降权的回合比例从原 raw 的 6%、8%、8% 上升至变点 raw 的 23%、19%、14%。变点 raw 相对相同估计器的 time 将切换后 20 s 球 MAE 分别降低 0.13、0.07、0.15 cm，三档描述性区间均包含零。完整结果见[闭环中文报告](../online_human_intent_control/results/changepoint_weight_ablation_100_20261203_001/comparison/report_zh.md)。
