# 随机目标下的反馈型人行为仿真采集

本批数据用于研究不同人行为对应的运动历史。每组有 2,000 个正式回合，共 12 组。每个回合有独立的指定目标、初始球位和无人机扰动，最长 30 s。真实数据的用途是确定两个参照参数集合。本文记录生成和读取方法，实测数量、终止和覆盖统计见[本批采集结果](../results/feedback_startup_24k_v1_seed2026/collection_report.md)。

## 工况与时序

基准为 [middle 档归档的实际运行配置](../../logs/human_behavior/middle_cooperative_human_random_target_03/resolved_config.yaml)。统一跟踪任务采用常值目标。每回合独立均匀抽取目标 [0.10, 0.60] m、初始球位 [0.05, 0.65] m，最小初始目标距离取零。首次任务 reset 在物理状态和人端历史初始化前装入清单值，后续自动 reset 沿用任务的原生采样。保留基准的转子随机初始化、0.60 m 跟踪误差终止阈值、出梁和梁角终止。实际首帧球位记录在索引中。目标标签是下达的常值。

无人机采用随机悬停增量速度接口。高度回中增益 1.0，OU 回归系数 1.5–2.5 s⁻¹，稳态标准差 0.02–0.03 m/s，速度指令上限 0.10 m/s，加速度指令上限 0.50 m/s²。噪声参数和逐步创新使用 RandomPolicy 的两个设备随机流。控制频率为 60 Hz，每步含三个 180 Hz 物理子步。

人端每回合使用同一套七元组。沿梁球位向人侧增大，手速向上为正，梁角单位为 rad。令控制步序号从零开始，当前未滤波手速为

$$
u_k=k_p(p_{b,k}-g)+k_vv_{b,k}+k_\theta\theta_k+b.
$$

指令先乘以启动因子，启动时间大于零时该因子为 $1-\exp(-k\Delta t/T_a)$，为零时因子为 1。接着延迟 $D$ 个控制帧，队列未满时取第零帧的渐入值。最后用 $\exp(-\Delta t/T)$ 保留上一时刻的滤波速度，$T=0$ 时直接采用延迟指令。子步在人端关节执行线性插值。使用当前环境的 feedback_startup 路径，源端不叠加旧人模型的 PID 和 OU 动作。实际测量速度与目标速度均归档。[人端实现与单位](human_model_closed_loop.md)

## 参数组

| 组 | 手速偏置幅度（cm/s） | 数量与反馈范围 |
|---|---|---|
| G01 | A 原始值及反号 | 1,000 套基础组合各两个方向，至少使用全部 184 套真人拟合行一次 |
| G02 | B 原始值及反号 | 同法覆盖全部 519 套原始拟合行 |
| G03 / G04 | 精确 0 | 每组 2,000 套不同组合，分别为低/中高位置反馈 |
| G05 / G06 | (0, 0.10] | 每组 500 套幅度落在 (0, 0.01]，另 500 套在 (0.01, 0.10]，每套均取两个符号 |
| G07 / G08 | (0.10, 0.40] | 每组 1,000 套组合，每套均取两个符号 |
| G09 / G10 | (0.40, 1.20] | 同上 |
| G11 / G12 | (1.20, 2.00] | 同上 |

G01 和 G02 从 [真人拟合表](../results/human_model_by_operator_v1/analysis/near_optimal_parameters.csv.gz) 筛选 logged 手速与 feedback_startup 结构，按完整七元组去重。先将按位置增益排序的原始行分块打乱，分配到互斥分区，代表行进入训练分区。各分区在其原始行间轮换抽样，分别构造 800、100、100 对。每个镜像对共享其余六个参数。重复拟合行使用同一个 base_id，单次重复与其镜像使用同一个 pair_id。

扩展组在给定范围内独立构造。奇数组每组 200 条 $k_p\in[-0.035,0)$，200 条精确为零，1,600 条在 $(0,0.06]$。偶数组每组 1,000 条在 $(0.06,0.22]$，1,000 条在 $(0.22,0.35]$。位置增益单位为 s⁻¹。球速增益为 0–1，梁角反馈增益为 −2.4 至 0 (m/s)/rad。

连续参数用组内拉丁超立方及区间内随机分层采样。正的延迟从 1–48 个整数控制帧采样，正的一阶时间覆盖 (0, 1.2] s，正的启动时间覆盖 (0, 4] s。每组的立即响应、仅延迟、仅一阶、同时延迟和一阶四类各占 200、200、200、1,400 条，各类各取 50 条精确零启动时间。成对组先在基础参数级分配配额，再复制两个符号。所有实验范围描述本次采样先验。实际的末段球位偏移同时受扰动、梁的边界和初始误差影响。

## 清单、随机流与复现

基准种子 2026。NumPy SeedSequence 使用三项熵输入（基准种子、组号、流编号）。1 用于人参数与家族划分，2 用于目标，3 用于初始球位，4 产生物理场景种子，5 产生无人机种子，6 用于最终槽位顺序。目标和初态按环境 float32 精度写入冻结清单，镜像两条各自独立抽取。无人机实际种子及其参数、创新流编号保存在 resolved_run.yaml 中。逐环境重放还需要原硬件、软件、并行槽序和 reset 顺序。

prepared/episodes.csv 共 24,000 行。uid 是正式回合的跨组标识，env_id 是组内槽位。每行提供 group、base_id、pair_id、split、source_row、representative、direction、goal_m、initial_pb_m 和七个参数。kp、kv、ktheta、bias、delay_frames、tau_s、startup_s 的单位依次为 s⁻¹、无量纲、(m/s)/rad、m/s、控制帧、s、s。source_row 是近优表从零计的原始数据行号，扩展组记为 −1。同一基础组合的重复与镜像固定在一个分区。每组 1,600/200/200 个分区标签只用于今后的可复现取样。

prepared/manifest.json 记录输入文件、SHA-256、实际基准配置、旧字段轴与 dtype、随机流、清单哈希和协议签名。每组完成标记另记录环境、人端、无人机策略、资产与输出文件指纹。

本批归档迁入离线 SBI 项目时更新了日志输出目录、源码路径及相关校验记录。迁移前各文件的 SHA-256 清单、原始配置和校验记录可用于追溯。[迁移前元数据](../results/feedback_startup_24k_v1_seed2026/validation/pre_relocation_metadata.zip)

## 运行与恢复

从仓库根目录启动。在包含 Isaac Sim 4.2 和 Isaac Lab 的 isaac-sim 环境中执行以下命令。prepare 和 audit 在 CPU 上工作，smoke 与 collect 启动真实 GPU 物理仿真。

~~~bash
conda activate isaac-sim
python -m offline_sbi_with_flow_matching.feedback_collection prepare
python -m offline_sbi_with_flow_matching.feedback_collection smoke --headless
python -m offline_sbi_with_flow_matching.feedback_collection collect --headless
python -m offline_sbi_with_flow_matching.feedback_collection audit
~~~

逐帧复核早停原因可运行 `python -m offline_sbi_with_flow_matching.scripts.analyze_feedback_early_stops`。[早停分析与对照图](../results/feedback_startup_24k_v1_seed2026/early_termination_analysis/report.md)

只采单个组可运行 `python -m offline_sbi_with_flow_matching.feedback_collection collect --group G01 --headless`。collect 读取已校验的 smoke。默认设备是 cuda:0，可用 --device 指定设备。一组对应一个 Kit 子进程，完整保留 2,000 槽的原生 benchmark 统计。smoke 使用独立目录、8 个槽位和 3 s 时长。CPU 回归测试入口是 `python -m pytest -q offline_sbi_with_flow_matching/tests/test_feedback_collection.py`。

同一运行目录用文件锁避免重复启动。组内逐步按字段写临时 NPY，压缩、核对旧布局并写齐校验和后一次发布整个组。中断后再次执行相同命令，已完成的组通过指纹验证后直接复用，其余按同一冻结清单采集。若发现已发布文件被修改，应先核查完成标记及其指定的文件。console 下的每次尝试各有一份日志。旧归档每组约 621 MiB，正式运行应另外计入当前一组原始字段的临时空间。

## 逐步记录和读取

每组的 rollout.npz 提供原 149 个字段及新增的 step_vb、step_theta、三个 step_human_feedback_* 手速阶段和三个 step_termination_* 原因。observations 是物理步前的 11 维观测，轴次序为时间、槽位、通道。actions 为本步提交的增量，policy_* 对应该动作。step_* 是物理步后、自动 reset 前的快照。terminated 与 truncated 可同时成立。标量 benchmark_* 是全场每步累计统计，其未发生的任务类型按旧协议允许 NaN。配置、诊断和汇总文件的命名沿用 _03。

旧格式 summary.csv 的 completed_episodes 和 benchmark_* 统计整个场景内已结束的回合，formal_episodes 与组内 episodes.csv 给出正式队列大小。每槽仅首个 episode_id=0 的片段纳入正式数据。首个终止转移计入有效长度。该槽后续片段继续保存在原始包中，保留旧读取器要求的 episode_id 边界。组内 episodes.csv 提供从零计的 start_step 和右端不含的 stop_step_exclusive、时长、首帧实测标签与终止原因。以下代码读取一个正式回合，适用于到时和物理早停两种情况。

~~~python
from pathlib import Path
import numpy as np
import pandas as pd

group = Path("offline_sbi_with_flow_matching/results/feedback_startup_24k_v1_seed2026/G01")
row = pd.read_csv(group / "episodes.csv").iloc[0]
slot = int(row.env_id)
valid = slice(int(row.start_step), int(row.stop_step_exclusive))
with np.load(group / "rollout.npz", allow_pickle=False) as raw:
    obs_before = raw["observations"][valid, slot]
    ball_after = raw["step_pb"][valid, slot]
    hand_after = raw["step_human_vel_z"][valid, slot]
    assert (raw["episode_id"][valid, slot] == 0).all()
~~~

## 数据质量口径

audit 核查配额、来源行、独立目标流、清单签名、全部原始包 SHA-256、字段与 dtype。按首次终止重建每个片段，再用既有 load_dataset 独立复读每组。对有效步检查目标恒定、动作上限、步前步后球位连续性和物理原因标志。各组另选固定分布槽位和参数边界独立递推手速，最大误差须小于 1e−5 m/s。

每条轨迹在 (20, 30] s 完整时才计算末段有符号平均误差和 MAE。早期手速指标使用第 6 至第 300 帧，长度不足 5 s 的正式轨迹单列为缺失。手速 RMS 以 m/s 保存。换向次数统计幅值达到 1 cm/s 的手速样本的符号变化。连续 6 帧超过 2 cm/s 时取首帧的步后时间为启动时刻，5 s 内未发生记为 5 s 并标记截尾。分组分母和截尾数量在 groups.csv 中给出。scenario_histograms.csv 提供逐组目标和实测起点的直方计数。conditional_coverage.csv 将各组按目标和初始绝对误差分层，中部目标 [0.15, 0.55] m 另统计左右偏移幅度。图中箱线按单条正式轨迹汇总。完整末段、物理早停、悬停诊断和跟踪误差分别报告，所有物理上有效的首段都保留。
