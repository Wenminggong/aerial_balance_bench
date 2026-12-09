# feedback_startup 仿真训练与实物后验估计验证

本实验比较使用完整五通道输入的 GRU + FMPE 和 Transformer + FMPE。两种架构分别从头训练种子 2026、2027、2028，用仿真验证集选择各自的 checkpoint。冻结六份权重后，用两组实物试验的全程中位数 MAE 选择架构，并把获选架构加入原实物比较图。

## 数据与划分

输入是 `results/feedback_startup_24k_v1_seed2026/` 中正式采集的 12 组仿真。每组 2,000 个场景，目标位置独立均匀采样于 [0.10, 0.60] m，初始球位采样于 [0.05, 0.65] m。采集前已按组固定 1,600/200/200 条训练、验证、测试轨迹，同一参数基例及其镜像留在同一分区。G01、G02 来自两名操作者的近优参数库及偏移镜像，余下十组扩展增益、偏移和响应动力学。[采集协议](feedback_startup_collection.md)

数据准备同时读取采集前的 `prepared/episodes.csv` 和采集后的 `episodes.csv`，核对每个 `uid` 的组、分区、参数族、目标和初始球位。然后按 `(group, env_id, episode_id=0)` 与各组的原始观测配对。仅使用从第 0 帧开始、长度 1,800 帧、结束原因为 timeout、truncated 为真且 terminated 为假的首段。物理早停优先于时限标志。每个分区分别过滤，保留原来的归属，自动复位后产生的片段单独计入审计。所有分配和剔除均可通过新快照的 `prepared/episodes.csv` 查询。

| 分区 | 预先分配 | 物理早停剔除 | 进入实验 |
|---|---:|---:|---:|
| 训练 | 19,200 | 2,840 | 16,360 |
| 验证 | 2,400 | 335 | 2,065 |
| 测试 | 2,400 | 352 | 2,048 |

每条轨迹以完成一个 1/60 s 步长时可用的观测为一帧，按 `[pb_before, vb_before, theta_before, pb_after, human_vel_z_after]` 排列。平坦的 float32 缓存形状为 `(20473, 1800, 5)`，约 703 MiB，每行单独绑定组、环境编号和目标。模型读到五个物理信号，目标单独用于监督或评分。输入归一化统计来自 29,448,000 个训练帧。缓存、划分、原始 rollout 和配置由 SHA-256 绑定。

## 模型和优化

沿用 `models.py` 的 GRU（隐藏宽度 64）和因果 Transformer（两层、宽度 32、四个注意力头、前馈宽度 128、投影到 64 维）。同一条件速度场学习一维目标的流。训练标签使用 `log(g/(0.70-g))`，推断时用 `0.70 × sigmoid(z)` 转回 m，因此输出的物理支持覆盖 [0, 0.70] m。仿真真实采样标签位于其内部。

每个 epoch 将保留的训练轨迹随机排列，每条轨迹使用一次。每条在 (0,5]、(5,20]、(20,30] s 各抽一个原生帧，编码器从起点读入历史。相同训练种子的两个架构共享样本顺序、前缀帧、流时间和高斯噪声。AdamW 学习率 0.001，权重衰减 0.01，FM 最小噪声 0.001，有效 batch 32，每轮 512 次更新，末批 8 条。GRU 微批次 32，Transformer 微批次 4。

每轮在 2,065 条验证轨迹上按 1 s 读出后验，64 个确定性正态分位点、16 步 Heun。CRPS 以 m 计算，先在轨迹内平均，再求组均值，最后对 12 组等权平均。严格改善时保留权重，最多 100 轮，连续 10 轮无改善即停止。这一优化停止规则与仿真轨迹的物理早停独立。

## 测试、选优与比较

正式回放对每个模型使用每 0.2 s 一个读出、128 个分位点、16 步 Heun。按最后已收到的帧编码。各组前 4 条验证轨迹另做 256 个分位点、32 步的数值分辨率核查。仿真每条有 150 个规则时刻。实物使用原生时戳，`zero_action` 有 12 条，`zero_action_mj` 有 9 条。每条实物轨迹有 149 个共同规则时刻（0.2–29.8 s），逐帧压缩归档还保存实际末帧。

两种新架构均报告仿真与实物的 CRPS、后验中位数 MAE 和 RMSE、中心 50%/90% 区间覆盖率及宽度。统计采用规则时刻，分别汇总全程和三个训练时窗。先算逐轨迹指标，再统计各组、各实物目标、各训练种子和种子间标准差。仿真汇总对 12 个组等权。

对每个操作者、试验和规则时刻，先求三个种子各自中位数的绝对误差，再对三个误差取平均。每组等权平均试验与时刻，两个操作者各占一半。用两组平均全程 MAE 最小的架构作为新曲线。若未舍入的值完全相同，用三个种子的平均最佳仿真验证 CRPS 打破平局，仍同分则用 GRU。

旧 GRU 和连续贝叶斯的 596 行逐时刻汇总直接复制自 `results/real_gru_fmpe_vs_bayes_continuous_response/pointwise_mae.csv`。复核时读取已归档的三种子中位数和贝叶斯外折预测，按操作者、试验、目标、评分时刻、观测帧和原生时戳配对。新表追加 298 行，每组一幅子图，均值曲线的阴影为跨试验 ±1 个样本标准差，绘图下界截于零。CSV 同时保留方差（cm²）和标准差（cm）。

比较报告给出各时窗内“新模型减参照”的绝对误差差值（cm）。同一操作者内配对重采样整条试验，抽 2,000 次，保留整条轨迹的所有种子和各方法结果。两个操作者独立抽样，组间等权，取 2.5% 和 97.5% 分位数。实物参与了仿真人模型设计和本次架构选择，所得差值和区间描述这批试验。仿真表现也以完整到达时限为条件。

## 复现

从仓库根目录运行。默认输出 `offline_sbi_with_flow_matching/results/feedback_startup_fmpe_3seed_v1/`。

```bash
conda activate isaac-sim
python -m offline_sbi_with_flow_matching.feedback_fmpe prepare
python -m offline_sbi_with_flow_matching.feedback_fmpe selfcheck
python -m offline_sbi_with_flow_matching.feedback_fmpe train --device cuda
python -m offline_sbi_with_flow_matching.feedback_fmpe evaluate --device cuda
python -m offline_sbi_with_flow_matching.feedback_fmpe report
```

训练默认执行全部六个作业。可用 `train --models gru_fmpe --seeds 2026 --device cuda` 单独运行其中一个。各阶段支持 `--run-id`。再次训练时核验并跳过已完整发布的权重，中断的单个训练作业从其种子重新开始。正式回放先核验全部六份权重，可从已完整发布的单个回放继续。报告阶段直接核验并使用已有预测。

| 路径 | 内容 |
|---|---|
| `experiment.json`、`prepared/` | 冻结的实验设计、24,000 行分区及过滤索引、按组计数、特征缓存与训练归一化 |
| `seeds/<seed>/models/<model>/` | 最佳权重、每轮损失与验证 CRPS、实际轮数和耗时 |
| `evaluation/<seed>/<model>/` | 逐时刻后验统计、数值分辨率、输入与输出校验值 |
| `analysis/` | 两种新模型的逐轨迹、分组、分目标、分种子指标和选优得分 |
| `real_comparison/` | 两组实物的三方法 PNG/PDF、逐时刻曲线、时窗 MAE 和配对差值区间 |
| `report.md` | 独立实验结果及结论 |

## 两套仿真测试集与连续贝叶斯的对比

运行以下命令可对比两种新 FMPE 和 `simulation_02/formal_001` 标定的连续贝叶斯 response。新测试集沿用 2,048 条完整轨迹的正式预测，并在这些轨迹上回放贝叶斯。原 `_03` 使用参考图的 600 条测试轨迹和归档贝叶斯中位数，将新 FMPE 及其训练归一化直接用于这些观测。每个数据集分别绘图，分组的曲线和阴影使用与原图一致的逐时刻 MAE 和跨轨迹样本标准差。[两套仿真的图与数值结果](../results/feedback_startup_fmpe_3seed_v1/simulation_comparison/README.md)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m offline_sbi_with_flow_matching.feedback_fmpe.compare_simulation --device cuda --workers 8
```
