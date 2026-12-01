# ARJ 与正弦命令 Oracle：实现验证

2026-11-28，Isaac Sim 4.2 / Isaac Lab 环境。方法及使用入口见
[acados 文档第 16 节](acados_unified_nmpc.md#16-arj-与正弦命令-oracle)。
以下是实现与短时运行验证，不是已完成的控制性能研究或滤波参数调优。

## 自动化检查与旧方法兼容性

- 修改前的 acados、人速度、predictor、正弦相关基线：99 passed、1 skipped。
- 最终相关 CPU 回归：257 passed、3 skipped。跳过项均为沙箱中不可用的 CUDA 测试。
- 上述 3 项 CUDA 测试另在可访问 GPU 的环境中全部通过，包括 ARJ CPU/CUDA 一致性。
- 项目 `tests/` 广泛检查：486 passed、3 skipped、4 failed；随后新增的 6 个 horizon
  参数化案例已包含在上述最终相关回归中。
- 修改过的 Python 文件编译和 `git diff --check` 通过。

相关检查覆盖常值序列与旧标量路径逐元素一致、时变序列与 NumPy 动力学一致、
D=0/1/4、N=1/5/30、tau=0/0.187、Euler/RK4、Oracle 非零初相位、局部 reset、
输入校验、旧日志读取、ARJ 解析预览、线性 Kalman 等价更新及单环境数值故障隔离。

使用修改前 predictor/policy 的源码快照进行 8 组独立对照：
`reactive/measured × D=0/4 × tau=0/0.187`，每组 25 步，含局部 reset。
模型状态、OCP 参数、动作、既有日志字段（排除计时）和 RNG 状态均逐元素一致；
solver fingerprint 不变。基线状态轨迹和检查报告保存在验证目录。

4 项项目级失败均在隔离的修改前源码副本中复现：

- NFFB D=8 响应配置测试：期望 tau=0.155，当前 YAML 解析为 0.187。
- RL predictor 配置契约：期望 delay_step=`auto`，当前 YAML 为 8。
- 两项既有 `velocity_response_compensator` 逆响应数值断言。

未为本次功能修改这些配置或断言。直接从仓库根执行不限定路径的 pytest 还会
收集 `online_human_intent_control/results/` 中的多份归档测试，出现模块重名冲突；
本项目验证显式使用 `tests/`，未删除或修改归档产物。

## Isaac 短测

共 6 组，每组 2 个并行环境、每环境 2 个 1 秒 episode，共 120 个控制步。
N=30、h=1/60 s、seed=666，保留当前控制权重。所有组均完成 4 个 episode，
solver success=100%、solver fallback=0；所有 ARJ 组滤波 fallback=0、协方差修复=0。

| 人行为 | 方法 | D | 标称 tau (s) | 整批 act 平均 (ms) | p95 (ms) |
|---|---|---:|---:|---:|---:|
| sine | reactive | 4 | 0.187 | 6.759 | 7.651 |
| sine | measured velocity | 4 | 0.187 | 7.472 | 8.905 |
| sine | ARJ | 4 | 0.187 | 11.997 | 13.866 |
| sine | Oracle | 4 | 0.187 | 7.979 | 9.011 |
| cooperative | ARJ | 0 | 0 | 8.494 | 13.344 |
| random-walk | ARJ | 4 | 0.187 | 12.887 | 14.727 |

这是整批两个环境的动作计算耗时，包括 runner 的人输入准备，不能替代长期
实时性能验证。cooperative 组用于覆盖无延时、零响应时间常数，不能与其他行作
同条件性能比较。其余组沿用基础环境的无人机响应随机化及噪声。

四组 sine 的环境设置相同：幅值 [0.01,0.03] m/s、周期 [2,6] s，初相位固定
0.4 rad，专门覆盖非零命令启动。逐项核对四组 episode 的幅值、周期和相位完全一致。
非 reset 步的动作前测量与上一物理步日志逐元素一致；reset 后首帧读取新 episode
的零初始实测速度，ARJ 更新计数重新从 1 开始，终止步仍保留旧 episode 日志。

Oracle 验证结果：

- 完整预览与独立解析正弦计算的最大绝对误差：2.04e-9 m/s。
- 排除跨 reset 样本后，各提前量的命令预览 RMSE 均不超过 1.36e-9 m/s。
- 实际手速相对命令的 RMSE：2.45e-5 m/s。

前两项检查命令预览，后一项检查物理关节跟踪，三者不混作“精确未来实测手速”。
物理子步右端点采样与控制模型左端点保持之间的离散近似仍存在。

## 产物与复算

本次运行产物位于 `/tmp/arj-oracle-validation`，未覆盖历史实验：

- `runtime/`：各组输入配置、resolved metadata、summary 和 rollout NPZ。
- `analysis.json`：现有分析脚本输出的各提前量预测误差。
- `smoke_checks.json`：时序、参数配对、数值和运行状态检查。
- `legacy_comparison.json`、`legacy_states.npz`：旧方法逐元素比较。
- `tests_project.log`、`tests_related.log`、`tests_cuda.log`、`tests_baseline_failures.log`：检查记录。
- `prepare_smoke.py`、`run_smoke.py`、`check_smoke.py`：本次短测配置生成、运行和核对脚本。

```bash
python scripts/analyze_human_motion_rollouts.py \
  /tmp/arj-oracle-validation/runtime/*/ \
  --output /tmp/arj-oracle-validation/analysis.json
```

正式实验应另设输出目录，并保持四种方法的环境、种子和控制器参数一致。
ARJ 默认 Q/R/P0 尚未调优；本次没有根据短测结果调整它们或控制权重。
