# 后验中位数 MAE 早停与最大训练轮数实验

训练使用 `feedback_startup_24k_v1_seed2026` 的仿真观测。协议 A 是已归档的 CRPS/100，B 是 MAE/100，C 是 MAE/150。B − A 衡量在 100 轮上限内更换早停和权重选择指标的效果，C − B 衡量采用 MAE 后延长上限的增量收益。C − A 是两项改动的总效果。两种架构与连续贝叶斯的比较以 C 为本轮正式结果。[原协议](feedback_startup_fmpe.md) · [实验结果](../results/feedback_startup_fmpe_mae150_3seed_v2/report.md)

## 数据与模型

新配置只读引用原实验的划分、训练集归一化和特征缓存。12 个采集组分别预分区，再剔除物理早停轨迹，得到 16,360 条训练、2,065 条验证、2,048 条测试轨迹。检查原始文件、划分、缓存及归一化指纹。每条轨迹含 1,800 个 60 Hz 观测。五通道是动作前球位、球速、梁角，动作后球位和人端竖直速度。采集目标独立均匀取自 [0.10, 0.60] m，后验使用 [0, 0.70] m 的物理支持。[采集设计](feedback_startup_collection.md)

GRU 为单层 64 维，因果 Transformer 为两层 32 维、四头注意力，输出 64 维上下文。两者均使用相同结构的 128 维条件速度场。优化目标为流速度匹配 MSE，AdamW 学习率固定为 0.001，权重衰减为 0.01。有效 batch 为 32，每轮更新 512 次。每轮每条轨迹在 (0,5]、(5,20]、(20,30] s 各抽一个历史前缀。两种架构在相同种子下共享轨迹顺序、前缀、生成时间和流噪声。分别用 2026、2027、2028 三个种子从头训练。

## 权重选择

每轮在全部验证轨迹的 1、2、…、30 s 使用 64 个确定性分位点和 16 步 Heun 回放一次，同时得到物理单位的 CRPS 和中位数 MAE。每个时刻计算后验中位数与真目标之差的绝对值，依次对轨迹内时刻、组内轨迹、12 个组等权平均。按未舍入的宏平均 MAE 取最小，严格改善时保存，连续 10 轮未改善或到第 150 轮停止。权重所报 CRPS 是所选轮次的值。

每个作业在第 100 轮复制当时的最佳权重为 `best_100.pt`，提前停止时在停止轮复制。`best.pt` 是整个作业的最佳权重。B 和 C 相同的文件以同一校验和登记并共享预测。每次作业原子发布；重新运行会核验并跳过完整作业，中断的单个训练从相同种子开始。A 使用旧冻结权重和其仿真实物预测，补算原档缺少的同网格验证 MAE 与原 _03 后验统计。

## 评估与统计

六次训练均冻结后才回放正式测试和实物数据。新仿真包含 12 组，原级联 PID 数据包含弱、中、强三组各 200 条。两套仿真每条轨迹从 0.2 到 30 s 每 0.2 s 评分。实物使用 zero_action 的 12 条和 zero_action_mj 的 9 条，各有 149 个共同评分时刻（0.2–29.8 s）。回放每次只使用截至当时已收到的观测。FMPE 使用 128 个确定性分位点、16 步 Heun，在原 _03 上同样使用反馈仿真训练的归一化。另在每个反馈组的四条验证轨迹上复核加倍数值分辨率的影响。

仿真连续贝叶斯从 simulation_02/formal_001 取冻结的 response 配置，在原生 60 Hz 累计充分统计量，于相同评分帧求目标分位数和连续 CDF 的 CRPS。逐帧核对先前归档的中位数。实物使用 real/formal_001 的外折预测。根据操作者、轨迹、外折、目标、源帧和时戳提取归档的分位数、CRPS。每个测试域仅准备一套贝叶斯结果供所有对照复用。

主结果为两名操作者等权的后验中位数 MAE。先在单条轨迹的同一时刻对每个种子分别求误差，再等权平均种子。汇总全程和三个时窗的 MAE、CRPS、RMSE、中心 50% / 90% 覆盖率和宽度。逐时刻图带为跨轨迹一个样本标准差。配对差值用 2,000 次 bootstrap，种子 2026。新仿真按组抽基础参数组合并带入同组合的所有完整轨迹，按轨迹数归一化。原 _03 把同一环境 ID 的三个强度同步抽取。实物按操作者独立抽取整条试验。结果按组等权，区间条件于这三个种子与两名操作者。

实物主图沿用历史比较，追加 C 中两名操作者等权全程 MAE 最低的新架构。若精确同分，取所选权重的三种子平均验证 CRPS 较低者，仍同分取 GRU。两种新架构都完整入表。新旧配置及贝叶斯均评分相同的目标、轨迹及物理帧。实物参与仿真人模型开发和架构回顾性选优。

## 命令与产物

从仓库根目录在 isaac-sim 环境运行。

```bash
conda activate isaac-sim
RUN_ID=feedback_startup_fmpe_mae150_3seed_v2
python -m offline_sbi_with_flow_matching.feedback_fmpe prepare --profile mae150 --run-id "$RUN_ID"
python -m offline_sbi_with_flow_matching.feedback_fmpe selfcheck --run-id "$RUN_ID"
python -m offline_sbi_with_flow_matching.feedback_fmpe train --run-id "$RUN_ID" --device cuda
python -m offline_sbi_with_flow_matching.feedback_fmpe evaluate --run-id "$RUN_ID" --device cuda
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m offline_sbi_with_flow_matching.feedback_fmpe.compare_simulation --run-id "$RUN_ID" --workers 8 --device cuda
python -m offline_sbi_with_flow_matching.feedback_fmpe report --run-id "$RUN_ID"
```

比较入口支持 `--dataset feedback_startup` 或 `--dataset simulation_03`。添加 `--benchmark-only` 可在每个仿真组各两条验证轨迹上测贝叶斯吞吐量，计时写入 `bayes_benchmark.json`。训练命令可用 `--models gru_fmpe` 或 `--seeds 2026` 指定单个作业。

新运行目录的 `seeds/` 保存逐轮损失、两项验证指标及两份权重，`evaluation/` 保存带指纹的预测与贝叶斯计时。协议、种子、轨迹、时间窗及配对区间的表保存于 `analysis/`。其中 `feedback_startup/`、`simulation_03/`、`real/` 分别保存逐时刻 CSV 与 PNG/PDF。根目录的 `report.md` 汇总效果和适用范围。数表默认使用 m，带有 `_cm` 后缀的列以及报告正文使用 cm。
