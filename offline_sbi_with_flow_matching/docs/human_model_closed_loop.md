# 随机悬停工况下的真人模型闭环验证

本轮冻结真人手速回放中排名第一的状态反馈结构及两套个人代表参数。在 Isaac 中，人端动作改变真实求解的机构、梁和球，下一步读取这些状态继续控制。实验针对从同一中央静止起点追踪固定目标的能力。采用实物固定位置悬停的 21 条试验作为行为形态参照。[分人辨识](human_model_by_operator.md) · [闭环结果](../results/human_model_closed_loop_v1/analysis/report.md)

## 人端配置与时间约定

下面的 YAML 可并入现有场景的 robustness 配置。示例取 A 的代表参数，正式入口从已校验的个人重拟合 CSV 加载全精度值。

~~~yaml
robustness:
  enabled: true
  external_disturbance_enabled: true
  human_behavior_type: feedback_startup
  human_feedback_kp: 0.1754202842216453
  human_feedback_kv: 0.46976487574112247
  human_feedback_ktheta: -1.4442984509089138
  human_feedback_bias: -0.010777883816975121
  human_feedback_delay_frames: 12
  human_feedback_tau_s: 0.05
  human_feedback_startup_s: 1.0
~~~

这七个参数各接受一个标量或一组与环境数量一致的值，默认均为零。球位沿梁向人端增大，手速向上为正，梁角直接使用环境的弧度观测。误差取球位减目标。位置增益单位为 s⁻¹，球速增益无量纲，梁角增益单位为 (m/s)/rad，偏置单位为 m/s。每个回合的第一个控制步记为零，采取以下递推。

~~~text
raw[k]     = kp * (pb[k] - goal) + kv * vb[k] + ktheta * theta[k] + bias
ramped[k]  = (1 - exp(-k * dt / startup_s)) * raw[k]
delayed[k] = ramped[max(0, k - delay_frames)]
rho        = exp(-dt / tau_s)
h[k+1]     = rho * h[k] + (1 - rho) * delayed[k]
~~~

启动时间常数为零时渐入系数为 1，一阶时间常数为零时当前延迟指令直接成为目标手速。延迟以控制帧计，正式运行使用 60 Hz，A 的 12 帧与 B 的 18 帧分别为 0.20 和 0.30 s。初始滤波状态和子步插值的起速取复位后的实测关节速度。在同一个控制步内将速度指令从上一步末值线性插值至新目标，并在三个 180 Hz 物理子步中提交给人端滑动关节。后续滤波状态来自自身递推。设置正的 human_vel_max_speed 时，关节和提交的指令应用该限速，原始滤波输出仍可追溯。正式实验使用归档的默认不限幅设置。

默认模型及原三类模式的采样和 PID、回中、OU、加速度整形路径保留。新模式的 ID 为 3，步后诊断增加 human_feedback_ramped_z、human_feedback_delayed_z 和 human_feedback_filtered_z。常用的 random_policy_eval 采集入口也会随新模式保存这三个字段。human_target_vel_z 记录最后子步的速度指令，human_vel_z 记录物理关节速度。统一策略观测仍使用原来的 11 个通道。

## 配对协议

- 以 middle_cooperative_human_random_target_03 的 resolved_config.yaml 和 rollout.npz 为准。统一跟踪任务使用常值目标 0.25、0.35、0.45 m，球位从 0.35 m 开始，初始球速和梁角为零。转子初始油门、推力和转矩取速度接口复位范围的中点，以保证不同控制器的起始条件一致。physics.json 记录实际设备、物理时钟、相关代码及资产指纹。每个转子的初始油门为 0.5415，推力为 1.761 N，四个转子绕竖直轴的初始转矩依次为 −0.0282、+0.0282、−0.0282、+0.0282 N·m。
- 从完整的 1,800 步、正常到时的归档环境编号中，用 NumPy 种子 2026 无放回抽取十二个编号。只重播以 m/s 计的无人机 OU 分量。高度反馈、限幅、增量指令和低层速度控制均由当前实体状态在线更新。准备阶段在归档步前高度上逐帧重建无人机增量指令，允许最大差 10⁻⁶ m/s。
- 原中等强度 PID 复用这十二个归档环境的人端增益、OU 参数、回中和限幅规则，三个目标使用独立于物理引擎的同一条人端随机数流，种子 2029。零手速对照保留同一关节伺服。A、B 及其近优参数不叠加旧 PID 的噪声或回中。
- 各人的近优集合取 logged 手速和 feedback_startup 结构。先保留代表，追加位置增益最小与最大的两行，再按七维个人极差归一化空间中的最大最小欧氏距离依次选四行。并列取同人内层 RMSE 较小者，然后取归档行号较小者。每个编号都代表同一行完整参数组合。
- 短程检查对两个人、两个侧向目标和前两条扰动各运行 3 s。正式主实验运行 144 条，近优参数另运行 432 条。每个物理场景保持固定向量槽位，复位后从头使用同一条无人机扰动。每条轨迹只保留首个终止步及之前的记录。

## 验收与统计

准备阶段对每人 0.35 m 目标的第一次真人试验验证时序递推，从实测第六帧起速初始化，要求目标手速最大绝对差小于 10⁻⁵ m/s。报告阶段用每条闭环轨迹实际经历的步前状态、目标和初始手速独立重建其速度指令，并核对归档扰动、步前步后球位连续性与终止原因。短程检查验证人端指令与实测运动方向一致，并观察球位变化。

每条试验按物理时钟评分。记录前 5 s 及 (20, 30] s 球位 MAE、后段有符号误差、最大绝对偏移、首次终止时间、原因和人端伺服误差。提前终止计入总数并使该工况失败。只用完整窗口报告相应的均值，记录每个窗口的有效轨迹数。对同一扰动计算远近目标球位差及新旧模型差值。配对均值区间按整条扰动有放回抽样 5,000 次，解释范围为本轮场景与扰动。

同一扰动的三个目标均到时完成，两个侧向目标的后段 MAE 各 ≤5 cm，中心目标后段 MAE ≤3 cm，记通过一次。至少 10/12 条扰动通过意味着该参数组合达到工程门槛。代表通过且追加六套近优组合中至少四套通过，才将该人的参数区域列入局部试采。近优组合抽查不用于估计人群比例。动作形态按分人拟合的口径，从第六帧初始化后至 5 s 计算手速越阈、截尾、低速占比和换向，再按目标等权与真人并列。

## 运行和产物

在仓库根目录的 Isaac Sim 环境执行。准备和报告使用 CPU，三个 run 阶段使用 GPU。

~~~bash
conda activate isaac-sim
python -m offline_sbi_with_flow_matching.closed_loop prepare
python -m offline_sbi_with_flow_matching.closed_loop run --stage smoke --headless
python -m offline_sbi_with_flow_matching.closed_loop run --stage primary --headless
python -m offline_sbi_with_flow_matching.closed_loop run --stage sensitivity --headless
python -m offline_sbi_with_flow_matching.closed_loop report
~~~

各命令支持 --run-id，默认 human_model_closed_loop_v1。准备阶段保存输入指纹、原始配置、扰动和参数选择。运行器逐场景启动独立的 Kit 进程，核对输出后再接受该工况。重新执行同一阶段将校验已有工况并续跑缺项。cases 下的每个 trajectory.npz 含字段名、实际步数、扰动编号、初始观测和逐步记录。终止后补 NaN 以保留统一的时间索引。analysis 下的独立中文报告包含逐人结论，并链接逐轨迹指标、失败清单、配对比较与四张图。
