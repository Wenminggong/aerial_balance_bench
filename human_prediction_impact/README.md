# Human prediction impact

研究问题：在无人机与人协作平衡球时，人行为预测在何种延时、执行响应和控制 horizon 下有帮助？

本目录提供实验工具，**实现阶段不运行 Isaac 预检或正式实验**。下列完整运行命令由使用者主动执行。

## 选择人行为

从仓库根目录运行，每条命令独立启动一种人行为和一种设计。

```bash
bash human_prediction_impact/run_all.sh --human-behavior random-walk
bash human_prediction_impact/run_all.sh --human-behavior cooperative --passive-joint-armature 0.0001
bash human_prediction_impact/run_delay_tau_grid.sh --human-behavior random-walk
bash human_prediction_impact/run_delay_tau_grid.sh --human-behavior cooperative --passive-joint-armature 0.0001
```

如需单独复现标准六维 ARJ 对照，可在上述任一命令末尾添加
`--calibrated-arj`。例如：

```bash
bash human_prediction_impact/run_all.sh --human-behavior random-walk --calibrated-arj
```

启用后会创建独立 study，完整参数进入实验协议。续跑使用该 study 的 `--resume`
路径即可。比较预测精度时，尤其要区分 random-walk 在短、中、长提前量的差异。
参见[参数与留出验证](../docs/composite_arj_calibration.md)。

| 行为 | 方法 | 单因素正式评估 / 预检 | 网格正式评估 / 预检 |
|---|---|---:|---:|
| sine（默认） | Reactive、Measured、ARJ、Oracle | 64 / 7 | 36 / 4 |
| random-walk | Reactive、Measured、OU 漂移与手部位置回中（`ou_recenter`） | 48 / 6 | 27 / 3 |
| cooperative | Reactive、Measured、结合球、梁状态和短历史的多步反馈回归（`cooperative_feedback_history`） | 48 / 6 | 27 / 3 |

两种新行为共 45,000 个首个 episode。每次正式评估使用 300 个环境，最长 20 s。单因素按 21 次粗扫描、27 次补充扫描执行，网格逐格执行三种方法。每个行为的单因素预检覆盖公共条件的三种方法，以及对应预测器的长延时、大 τ、短 horizon。网格预检覆盖最重组合的三种方法。加 `--dry-run` 可先核对任务清单，`--skip-preflight` 跳过本次仿真预检。结果分别位于 `results/<行为>_300_<指纹>/` 和 `results/<行为>_delay_tau_grid_300_<指纹>/`，每个 study 独立核算磁盘预算。

两种专用预测器直接使用离线验证选出的冻结参数，在每个动作前读取实测手速。手部相对位移由本 episode 的手速梯形积分得到。OU 预测器估计潜在漂移，再逐步施加均值回归与位置回中。协作回归读取球位置误差、球速、梁角和角速度、无人机实测速度及最近 18 步历史，各预测节点之间做线性插值。两者使用完整预览，第 0 步等于当前实测手速。60 Hz 下支持最大 `D + N = 60` 步，延时补偿使用前 D 步，NMPC 从第 D 步使用到终端。局部 reset 清除对应环境的历史。[冻结模型](../baselines/configs/frozen_human_velocity.yaml)

协作预测器先将回归节点插值到每个控制步，再从当前实测手速出发，逐步向原预测速度靠近。相邻两步的预测速度变化量上限等于 `robustness.human_vel_max_acc × step_dt`。当前协议为 0.5 m/s²、60 Hz，每步最多变化 0.00833 m/s。递推覆盖整个延时和 NMPC 时域，在第 D 步连续。两条 cooperative 命令均给三个对照方法使用相同的被动关节惯量 0.0001 kg·m²。

新建非正弦 study 的协议会写入 `prediction_method`。评估新版预测器时直接运行上面的命令，新 study 按代码与协议指纹创建。每个新预测器的 HDF5 保存模型参数、时间偏移和 `data/frozen_preview_state`。OU 记录相对位移与漂移，协作回归记录原始节点增量和实际采用的加速度上限（`frozen_velocity_model.spec.max_acceleration_m_s2`）。读取器用记录中的上限重建预览；缺少该字段的历史日志按原回归重建。

```bash
# STUDY_DIR 指向前一次输出的同一设计的目录。续跑自动识别保存的人行为。
bash human_prediction_impact/run_delay_tau_grid.sh --resume "$STUDY_DIR" --skip-preflight
```

继续使用原有的完整性校验、进度监控、超时重试、进程回收和 5 s 等待。两套历史 sine 实验通过显式 `--resume` 及精确的源码版本匹配续跑。下文四种方法的运行顺序和历史耗时估算对应默认 sine 协议。

### 非正弦运动参数和配对

两种行为均使用 OU 均值 0、扩散系数 σ ∈ [0.01, 0.05]、命令加速度上限 0.5 m/s²，按环境采样位置回中参数。cooperative 使用已有协作 CPID、OU 系数 θ ∈ [0.5, 1.0] 和漂移限幅 0.03 m/s。random-walk 使用 θ ∈ [0.1, 0.3] 和漂移限幅 0.10 m/s。限幅作用于 OU 漂移分量，实际手速另行测量。两种实验使用各自的完整人参数快照及相同的 HPI 无人机和任务协议。[行为配置](configs/composite_humans.yaml) · [random-walk 参数来源](../logs/human_drone_collaboration/reactive_control/random_human_vel_0.1/input_env_config.yaml)

评估用独立 Torch 随机数流在每个控制步按固定环境顺序生成整批标准正态输入。版本 1 的种子为 `study_seed ^ 0x485049`；其他环境的提前 reset 和 policy 的随机抽样独立于此序列。HDF5 metadata 保存种子和版本，`initial/` 保存实际采样的人参数，`data/human_ou_drift_vel_z` 保存每步 OU 状态。配对时逐环境核对初值、参数及共同有效时段（含终止步）的 OU 状态。cooperative 人的协作反馈会随控制器产生的球、梁轨迹变化。预测配对取各方法自身闭环轨迹上未来的实测手速。

非正弦报告提供 Measured−Reactive、预测器−Measured、预测器−Reactive 三组格内差异。实测手速绝对值的 P95、最大值及各条件的末端预览误差见 `report.md`，全部提前量的手速 MAE/RMSE 和有效样本数见 `tables/forecast_errors.csv`。网格另报告当前行为预测器相对 Measured 的四角交互量。

## 行为专用手速预测器的离线验证

从仓库根目录使用项目 Python 回放已有的 60 Hz 轨迹：

```bash
python -m scripts.composite_prediction all
```

入口也支持顺序执行 `fit`、`freeze`、`score`。random-walk 比较手速均值回归和带手部位置回中的 OU 预测；cooperative 在相同的多步岭回归下比较 PD、梁状态和短历史特征。输入为动作前 11 维观测与实测手速，输出为未来实测手速的预测值。每个模型的零步预测等于当前手速。离线接口 `VelocityPredictor(spec, num_envs)` 支持 `reset(env_ids)`、`update(observations, velocity)` 和 `preview(lead_steps)`；提前量为 0–60 的整数控制步。冻结文件的 `modes[行为].selected` 指向对应 `candidates` 中可直接加载的参数。

拟合与开发按完整 episode 分组。主测试使用专门留给这次模型的已有轨迹，另外逐个来源检查跨控制器或工况的表现。产物在 `results/composite_predictor_offline/<指纹>/`。其中 `manifest.json` 保存数据、代码指纹和组内编号，`fit.json` 保存选型依据，`frozen.json` 保存冻结模型。`report.md` 给出验收结论和 0.30、0.80 s 的配对比较；完整 0–60 步指标、位移分层、逐 episode 误差与曲线图在同一目录。再次执行会校验并复用已完成的结果。[离线预测器和回放入口](../scripts/composite_prediction)

本次主测试中，带回中的 OU 模型和带短历史的协作反馈模型对五个提前量的 RMSE 综合改善率分别为 **15.82%** 和 **56.66%**，相对基线为实测速度常值外推。[本次报告](results/composite_predictor_offline/0f255a9fd5b22a11/report.md)

## 延时 × 响应时间网格

从仓库根目录执行

```bash
bash human_prediction_impact/run_delay_tau_grid.sh
```

[网格协议](configs/sine_delay_tau_grid.yaml) 固定 NMPC horizon 为 30。依次取延时 10、20、30 步和响应时间常数 100、300、500 ms，每格依次运行 Reactive、Measured、ARJ、Oracle。正式评估共 36 次，每次记录 300 个环境的首个 episode，最长 20 s。按上一轮耗时和原始文件大小估算，正式部分约需 6.1 小时、1.17 GiB 原始 HDF5，预检、报告、重试和构建缓存另计。

默认先在 30 步、500 ms 下为四种方法各做一次 4 环境预检。预检检查正弦四角参数、采样的延时和 τ、未来速度的时间偏移，以及进入响应模型的命令是否来自对应环境的延时队列。正式评估沿用已有调度器的运行时和磁盘检查、进度监控、超时清理与最多两次自动重试。

```bash
# 只查看任务清单与预算
bash human_prediction_impact/run_delay_tau_grid.sh --dry-run
# 跳过四次仿真预检，执行剩余正式评估
bash human_prediction_impact/run_delay_tau_grid.sh --skip-preflight
# 把 STUDY_DIR 设置为首次启动时打印的网格目录
bash human_prediction_impact/run_delay_tau_grid.sh --resume "$STUDY_DIR" --skip-preflight
```

每次续跑核对协议、源码和依赖，逐任务验证完成标记及文件哈希。失败或损坏的 attempt 留在原位置，下一次尝试使用新目录。监控阈值通过下文的 `--watchdog-*` 参数调整。完整原始数据、运行记录和报告均位于 `results/sine_delay_tau_grid_300_<指纹>/`。

每完成一格，`report.md` 更新九格数值表和热图，缺失值显示为横线。`tables/paired_differences.csv` 给出各格内四组方法配对差异，符号为 candidate − baseline。收益热图统一正值表示改善。`tables/interaction_contrasts.csv` 报告 ARJ 相对 Measured 的误差改善（cm）和目标区时间增益（百分点）的四角交互量。初值、人行为参数和归一到各中心的延时、τ 偏移配对通过后，按共同环境编号计算 5000 次 bootstrap 区间。跨格配对失败时保留点估计并记录不匹配字段。条件内提前失败计入完成率和失败惩罚误差。5–20 s 维持误差的分母限于存活 episode。

## 一条命令

从 `aerial_balance_bench` 根目录执行：

```bash
bash human_prediction_impact/run_all.sh
```

如已检查过之前的预检，希望本次直接进入正式实验，可显式跳过7次仿真预检：

```bash
bash human_prediction_impact/run_all.sh --skip-preflight
```

此选项只跳过预检仿真，仍执行依赖/GPU/磁盘检查、正式数据校验、进程退出清理和5秒间隔；64次正式评估及其顺序不变。`manifest.yaml` 中记录 `preflight_mode: skipped_by_request`，报告注明本次跳过；不会把未运行的预检标为完成，也不会将旧版本预检冒充为当前版本的验证。每次希望跳过时都需带上该选项，不带时恢复默认预检流程。同一代码/协议下该选项不改变 study 身份或正式结果的续跑规则。

继续已有实验时，显式指定 study 目录：

```bash
bash human_prediction_impact/run_all.sh \
  --resume human_prediction_impact/results/sine_300_84df36ffacbd1ee0 \
  --skip-preflight
```

这会在同一目录补齐剩余任务。进度监控更新时，该目录已有 **40 次评估**通过完整性校验，剩余 **24 次**，首个待运行任务为 `d00_tau100_n30/reactive`。实际数量以每次启动的校验结果为准。后续中断后仍执行这条命令。加上 `--dry-run` 可先查看逐项 `SKIP` / `RUN` 和剩余数量，不启动仿真或修改结果。

默认使用 `/home/wenminggong/anaconda3/envs/isaac-sim/bin/python`，可通过 `HPI_PYTHON` 指定其他已配置 Isaac 的解释器。需要 Isaac Sim/Lab、CUDA GPU、acados、CasADi、Torch、Gymnasium、NumPy、PyYAML、h5py 和 matplotlib。默认 acados 在仓库父目录的 `acados`，可以设置 `ACADOS_SOURCE_DIR`。

入口补充 `PYTHONPATH` 和 `LD_LIBRARY_PATH`，保留原路径；子进程固定 `OMP_NUM_THREADS=1`，acados batch threads 为 1。不会安装依赖、启动训练或修改已有实验数据。

先查看配置和完整任务清单：

```bash
bash human_prediction_impact/run_all.sh --dry-run
# 也可查看跳过预检时的任务清单：
bash human_prediction_impact/run_all.sh --skip-preflight --dry-run
```

dry-run 只读取配置、代码和已有结果的完整性信息，不检查 GPU、不导入 Isaac runner、不启动仿真、不创建或写入结果目录。CPU 工具依赖 NumPy、PyYAML、h5py。可通过 `--config path.yaml` 指定完整协议文件；扫描轴和频率是固定协议，未知字段或不支持的扫描会报错。`--resume` 默认读取该目录的 `protocol_resolved.yaml`；同时提供 `--config` 时必须与保存的协议一致。

## 协议

默认配置：[configs/sine_300.yaml](configs/sine_300.yaml)。

- 每次 300 个并行环境，仅保留每个环境首个 episode，共 300 个；最长 20 s / 1200 个控制步。
- 控制 60 Hz、物理 180 Hz。目标为 episode 内不变的 uniform[0.1,0.6] m，初始球位置独立采样且避开目标 ±0.05 m。
- sine 幅值 uniform[0.1,0.2] m/s，周期 uniform[4,6] s，初相位 0，episode 内参数不变。最大加速度 0.314 m/s²，小于配置上限 3.0 m/s²；理想最大位移 0.382 m。
- 四种方法：reactive、measured velocity、ARJ、oracle sine。使用现有 acados 控制器、动力学、代价、约束；ARJ 使用当前默认参数，2026-11-30 已离线校准，见 [参数说明](../docs/arj_parameter_calibration.md)。
- delay：0/6/12/18/24/30 控制步，正值按中心 ±2 步离散均匀采样；固定 τ=0、N=30。
- τ：0/100/200/300/400/500 ms，正值按中心 ±20 ms 连续均匀采样；固定 delay=0、N=30。
- N：5/10/15/20/25/30；固定 delay=0、τ=0。
- 零值不随机化。环境参数按 episode 冻结，模型只使用中心值，gain=1、bias=0、响应噪声关闭；物理响应补偿参数保持现有值。
- τ=0 是零**目标**响应时间常数，并非宣称仿真的实际速度瞬时跟踪。Oracle 是正弦**命令**的控制边界采样，控制模型区间内保持常值；不是精确实际手速预览或严格上界。
- seed=666，在 policy 初始化后重新设随机种子再正式 reset。四种方法逐元素核验初值、目标、sine 参数、实际 delay/τ/gain/bias。
- 参考预览 60 步，condensing horizon=min(10,N)。公共锚点只执行一次。

总计 16 个条件 × 4 种方法 = **64 次评估、19,200 个 episode**。先完成粗扫描 28 次，再补齐 36 次。默认完整流程：7 次小规模预检 → 公共锚点四方法 → 其余粗扫描 → 中间报告 → 剩余扫描 → 最终报告。预检四环境覆盖 A/T 四角点，四方法验证共同基准，ARJ 额外验证 D=30、τ=500ms、N=5；均设置完整 20 s，正常控制失败仍允许提前终止。

此前短测外推基础约 9.8 h，建议预留 12–14 h，**不是本实现已执行的实验结果**。运行中按已完成进程的平均端到端耗时更新 ETA，horizon 不同会使 ETA 变化。单个仿真子进程顺序运行；每次实际启动的任务退出后检查进程组、清理残留进程并等待 5 s，再进入后续分析或任务。64 次正式评估和7次预检的固定等待合计约 5.9 分钟，端到端耗时及 ETA 包含这部分时间。

## 结果、续跑和失败处理

产物位于 `results/sine_300_<配置和代码指纹>/`，包含：

```text
protocol_resolved.yaml   manifest.yaml   budget.json
provenance/             preflight/      build_cache/
runs/<condition>/<method>/attempt_001/
tables/                 figures/        report.md
```

每个 attempt 保存输入环境/运行/策略配置、resolved 配置、console.log、process_cleanup.json、rollout.h5、benchmark_episodes.npz、episode_metrics.npz、forecast.json、diagnostics.json、runtime.json、summary.json 和 complete.json。

未指定 `--resume` 时，入口仍按当前配置和代码指纹选择目录；代码更新可能生成新目录。指定 `--resume <study目录>` 则固定使用已有目录，并在任何实验启动前核对协议、任务清单和源文件哈希。允许启动文件、`process_supervisor.py`、`execution_progress.py` 的执行管理更新。对于 compact runtime 和 unified runner，仅允许插入约定的进度上报调用及其导入：校验归档源码哈希，并在移除这些调用后比较完整 AST，原有可执行代码必须一致。环境、控制器、ARJ 参数、配置生成、采集计算和分析代码的变化仍会拒绝混合续跑。依赖版本或 GPU 改变时同样拒绝。

跳过依据是任务身份匹配的 `complete.json` 及全部产物 SHA-256 校验，**仅有目录不算完成**。已审计导入的 `reused_*` 结果保留使用；不扫描其他 study，不重新引入被排除的旧 ARJ 结果。如果完成标记已落盘、但 manifest 尚未来得及更新，也能恢复其完成状态。中断、失败或损坏的 attempt 保留，新建下一个 attempt 并从 reset 重跑；不恢复中途物理状态。study 文件锁阻止两个调度器同时写同一目录。

续跑保留原有 study 身份、完成标记及原始 `provenance/` 快照。启动脚本升级单独记录在 `provenance/continuations/<代码哈希>/`，包含新源码哈希、变更的启动文件和运行环境；新任务通过 manifest 的 `execution_provenance` 关联该记录。旧结果不会被重新标记成由新代码运行。

配置、配对、重建、产物完整性或非超时进程错误会停止调度并更新 manifest/report；控制任务正常失败和 solver fallback 作为数据记录。`console.log` 每 120 步报告首个 episode 进度。默认另启用下面的实际进度监控。

### 关节系统数值稳定性

HPI 每个物理子步在读回 PhysX 后检查关节位置、速度、无人机刚体状态和球状态。默认 `--physics-failure-mode raise`，首次出现 NaN 或 Inf 时在 attempt 中写入 `failure.json`。其中包含从 1 开始的控制步和物理子步、从 0 开始的环境编号、关节名、异常分量、前一子步状态、近期命令，以及进入该子步积分的油门、机体系推力和力矩。主进程也检查此文件，因此 Isaac 关闭时即使返回 0，仍会报告物理故障并保留部分轨迹。

在 cooperative 实验中可以显式为绳链被动转动关节设置等效惯量，单位 kg·m²。其值加入关节空间惯量，会改变被控对象。示例命令使用 180 Hz 物理积分、60 Hz 控制及严格故障检测。

```bash
bash human_prediction_impact/run_all.sh --human-behavior cooperative --passive-joint-armature 0.0001
```

网格入口接受相同选项。比较各方法时统一设置该值，使用新 study 进行配对。省略参数时沿用资产的关节惯量。各 attempt 的 `resolved_run.yaml` 记录 PhysX 实际读回的关节名、惯量范围、积分步长及旋翼滤波系数。`--physics-hz 360` 用于缩小积分步长的对照，在 60 Hz 控制周期内执行 6 个子步，按 180 Hz 时的滤波极点换算旋翼响应。

如需保留发生故障的环境并继续评估其他样本，可以显式使用 `--physics-failure-mode isolate`。故障环境结束本 episode 并复位。首个 episode 的原始记录以 `termination_reason=32` 结束，保留该步动作和动作前观测，末端无效物理量以 NaN 表示。故障步起按 0.5 m 计算失败惩罚，实测误差和预测配对仅使用有效观测。复位后状态仍异常会停止整次运行。每个故障子步的现场保存在 `physics_failures/`，`summary.json` 分别统计首个 episode 中的故障数和全批运行期间发生故障的环境步数。

### 实际进度监控与重试

父进程检查每个 attempt 的 `progress.json`。工作进程只在启动阶段推进或一个完整控制步执行完毕后更新它；步数更新最多每秒写一次，阶段变更立即写入。没有后台心跳线程，重复日志、CPU/GPU 占用、同一步的重复上报均不算有效进度。普通 runner 未设置 `HPI_PROGRESS_PATH` 时不上报。

|选项|默认值|含义|
|---|---:|---|
|`--watchdog-startup-idle-s`|120|启动、导入、环境构建、reset、保存等单个阶段的停滞窗口，秒|
|`--watchdog-build-idle-s`|600|policy 构建阶段的停滞窗口，容纳首次 solver 编译，秒|
|`--watchdog-rollout-idle-s`|60|仿真步数无增长的基础窗口，秒|
|`--watchdog-max-rollout-idle-s`|300|正常较慢时允许放宽的窗口上限，秒|
|`--watchdog-progress-factor`|8|最近最多20次实际进度上报间隔中位数的倍数|
|`--watchdog-max-retries`|2|同一任务允许的自动重试次数；默认最多3次尝试|

仿真停滞窗口为 `min(上限, max(基础窗口, 倍数 × 最近进度间隔中位数))`。只在有效进度推进时更新基准，持续刷相同步数不会延长窗口。**没有总运行时长上限**；只要持续推进，超过20分钟也不会因总时长被终止。有限停滞窗口仍可能将异常缓慢的正常调用判为超时，机器负载变化时可通过上述参数放宽。`--no-watchdog` 关闭进度监控和自动重试，保留原有退出清理及保存后的30秒退出检查。

进度超时或保存后的退出超时会先清理本 attempt 的进程组、回收直接子进程并等待5秒，然后创建新的 attempt，以相同 seed、配置和初始 reset 重跑同一个任务。清理失败、磁盘不足、数据/配置错误、普通非零退出、Ctrl-C/SIGTERM 都不会触发自动重试。重试前仍检查磁盘预算。

每次尝试保存 `watchdog_settings.json`，超时的阶段、最后步数、空闲时长及清理结果写入 `process_cleanup.json`。manifest 保存 `watchdog_failures` 和 `timeout_history`；次数跨启动持久化，耗尽时停止，避免无限重启。人工检查后如确需追加尝试，可显式提高 `--watchdog-max-retries`。旧 attempt 的部分原始数据和日志保留；只有最终通过完整性校验的 attempt 参与性能统计。超时属于执行异常，不作为一个额外的控制失败 episode。

监控参数属于执行管理设置，独立于实验协议，不修改 `sine_300.yaml`，也不会使已完成实验失效。续跑沿用上面的命令即默认开启监控；本次更新仅做 CPU 子进程与假环境验证，未启动新的 Isaac 实验。

退出保障应用于预检和正式评估的每个实际启动进程（已验证并跳过的任务无需等待）：

1. 等待 runner 正常退出。`runtime.json` 在完整原始数据关闭后生成；若生成后 30 s 进程仍未退出，判为关闭超时。此限制不作用于仍在仿真或求解的任务。
2. 无论正常退出、异常退出、Ctrl-C、SIGTERM 或磁盘检查失败，都检查本次启动的独立进程组。残留进程先收到 SIGTERM，最多等待 10 s；仍存活则发送 SIGKILL，再等待最多 5 s。直接子进程会被回收，已退出的僵尸不视为仍占用执行资源的进程。
3. 等待 5 s，并写入 `process_cleanup.json`：进程组、runner/最终退出码、残留 PID、终止信号、关闭超时和清理结果。重复 Ctrl-C/SIGTERM 延后到这段清理完成再处理。
4. 只有成功退出、清理完成且数据验证通过的任务才标记 complete。明确的进度/退出超时按上述次数重试；普通异常退出或无法清理时停止调度。数据和失败记录保留，下次运行重建 attempt。

清理只针对调度器为本次任务创建的进程组，不扫描并终止其他 Python/Isaac 程序，不执行 GPU reset。脱离该进程组的外部服务不属于清理范围。主机断电或调度器被 SIGKILL 时无法保证执行退出处理。这个机制补强退出管理；历史 native heap 错误的根因仍未由这些 CPU 测试确认。

2026-11-30 修复同时更正了 collector 的目标轨迹分类。因此代码指纹会改变，下一次运行创建新的 study 目录，默认执行预检，也可显式使用 `--skip-preflight`；旧目录和历史数据保留，不与修复后的汇总混用。已有预检的只读复核结果和适用范围见 [VALIDATION.md](VALIDATION.md)。

同日后续调整了 ARJ 的默认 Q/R/P0（60 Hz 低噪声仿真），其他方法的控制计算未改。
入口通过现有 policy 配置自动采用新值，resolved policy metadata 保存全部具体数值。
这次参数变更同样生成新的 study 指纹，不会把旧 ARJ 的完成结果当作新参数结果跳过。
新参数已做 CPU 回放和单元测试，随后完成 D=0、D=18 两组 ARJ 正式重评及 D=18 Oracle 补评。
这三次新评估与五次经审计复用的其他方法结果一起保存在 `sine_300_84df36ffacbd1ee0`，
见该目录的 `reevaluation.md`。旧 ARJ 结果未纳入此目录的对比统计。继续这组实验应使用上面的
`--resume` 命令；原始记录及单独保存的离线校准产物不受影响。

## 数据契约与磁盘

所有环境首个 episode 的控制步均保留，60 Hz、不量化。基础观测前缀固定为 `[pb,vb,ab,theta,omega,alpha,drz,vrz,arz,pg,a_prev]`。未来恒定参考由初始 pg 和记录的配置恢复，不重复存储 60 步参考列。

HDF5 `data/<field>` 为 `(steps,num_envs,...)`，gzip level 4 + byte shuffle 无损压缩，每 120 步写一个时间块。`lengths` 给出各首个 episode 有效步数，之后的行填零，**不代表物理测量**。`initial/observations` 与 `terminal_observations` 分别保存初始和 autoreset 前终止观测。

|字段|时序 / 含义|
|---|---|
|observations、actions、human_measurement、actual_human_velocity_pre|动作前观测、实际返回动作、policy 收到的人速度及独立实测速度（reactive 的 policy 测量为零）|
|human_pos_z、human_vel_z、human_acc_z、human_target_vel_z|物理步后、autoreset 前；加速度沿用环境控制步内统计语义|
|command_z、executed_command_z、velocity_response_input_z、velocity_response_target_z|当前命令、延时执行命令及一阶响应模型输入/目标|
|predicted_pb/vb/theta/omega/vrz|仅 D>0 保存，动作前的延时末端预测|
|arj_state|动作前 UKF 的 v/a/j，float64|
|solver_status、solver_fallback、arj_fallback、arj_covariance_repaired|逐步事件，可恢复全部事件索引|
|termination_reason|位掩码：1 梁角、2 球越界、4 跟踪误差、8 超时、16 其他终止。32 单独表示关节或刚体的物理数值故障|
|policy_wall_s、env_wall_s|同步 CUDA 后测得的整批 wall time，重复在仍有效的环境列中；不是单环境耗时|

`metadata` 属性记录完整配置、偏移、dt、物理频率、重建版本和容差。`initial/` 保存每环境参数。ARJ 预览用 v/a/j、λ 和偏移重建（fallback 后状态同样保存）；Oracle 用 A/T/φ、物理步计数 `k*decimation` 和偏移重建。CPU 重建与执行值在预检每步、正式运行每 120 步检查，rtol=atol=1e-6；不承诺不同硬件逐比特相同。命令/测量比较可包含最后一个物理边界，但不会跨 reset。

协方差、创新和 solver 内部诊断保存每 episode 的有限值 count/mean/std/min/max；全部事件索引保留，前 10 次异常保存完整诊断快照。浮点输入保持原始精度。物理 180 Hz 的每个子步、完整 UKF 协方差矩阵和逐步重复的完整预测序列不保存。

预计完整 study 2–2.5 GiB，实际大小取决于轨迹。首次预算 `min(3 GiB, 启动时可用空间−2 GiB)`，保存到 budget.json；每个任务及写块前检查。续跑时将本 study 已占用字节计入总容量，重新检查可用空间，硬上限仍为3 GiB。锚点四方法完成后根据实测文件大小加余量预测剩余空间。超预算时停止，不删除、不降采样；先查看报告并释放同一分区的其他空间后重试。硬性 3 GiB 上限若确实不够，应另行调整协议预算，不能通过删改完整性标记绕过检查。

中断时已写出的块保存在 `rollout.partial.h5`，不作为有效完成结果；硬中断可能使 partial 文件无法读取。当前未提交的至多 120 步内存块不保证保存。完整 run 的原始数据不会被后续任务覆盖。

CPU 读取接口：

```python
from pathlib import Path
from human_prediction_impact.storage import load_raw, reconstruct_preview
raw = load_raw(Path(".../rollout.h5"))
# raw["observations"][:raw["lengths"][0], 0]：第0个episode的有效观测
# load_raw也接受历史rollout.npz，保留原字段名。
```

## 指标和报告

独立实例复用原 UnifiedTrackingEvaluator，只有各环境的首个 done 可计入汇总，不修改环境自身 evaluator 的行为。目标轨迹类型取自各环境首次 reset 的实际 `trajectory_type_id` 并独立保存，避免后续 autoreset 改写归类；本协议应计入 constant 目标类别，人的 sine 行为不影响目标分类。在线 per-episode MAE/RMSE/max error 与离线原始数据核对；收敛、climbing time、success、最后1秒误差保持原定义（短 episode 使用其可用尾段）。

主指标为20s完成比例和失败惩罚RMSE（失败后余下步误差取0.5m）。另外报告实际轨迹误差、目标±0.01m时间比例、存活episode的5–20s维持误差、动作RMS/饱和、fallback、逐提前量预测误差和D>0的状态预测误差。Oracle 命令预测误差与实际人速度跟踪误差分开。预检及正式summary同时记录人的最大实际位移/速度/加速度和无人机实际速度相对响应目标的RMSE，便于核查运动范围与τ=0时的响应残差。

`tables/intervals.csv` 保存逐点95%区间；`paired_differences.csv` 保存 measured−reactive、ARJ−measured、Oracle−measured，按配对 episode bootstrap 5000 次。仅对双方有限的指标形成配对，维持误差因此限于共同存活样本；主失败惩罚指标包含全部样本。单一 seed、sine 行为结论不外推到其他人行为。图表为可独立导出的 SVG。

## CPU 验证

```bash
/home/wenminggong/anaconda3/envs/isaac-sim/bin/python -m pytest -q human_prediction_impact/tests
```

测试使用 CPU 张量、假环境、合成数据和短时 CPU 子进程；不会创建 Isaac AppLauncher。退出测试包括孤立子进程、SIGTERM/SIGKILL、关闭超时、中断、磁盘异常、冷却间隔和其他进程隔离。真实 Isaac 的退出行为、GPU执行和闭环性能仍需在运行环境中验证。
