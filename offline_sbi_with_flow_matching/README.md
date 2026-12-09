# 人–无人机平衡球的离线目标后验估计

用仿真的人平衡行为训练固定目标球位的后验估计器，在冻结权重后回放仿真测试与真人试验。三组 `_03` 仿真用于种子 2026 的原实验，以及六种配置、三个训练种子和一个解析先验的扩展比较。另一个实验使用 12 组 `feedback_startup` 数据，对比三个种子下的 GRU + FMPE 和 Transformer + FMPE。

## 真人平衡行为的分人辨识

分别在两名操作者的完整实物试验上拟合级联 PID 与状态反馈，按人的留出手速 RMSE 等权选结构。运行 `python -m offline_sbi_with_flow_matching.operator_fit` 的 `prepare`、`selfcheck`、`fit`、`report` 四个阶段，结果写入独立的 `results/human_model_by_operator_v1/`。[协议与运行命令](docs/human_model_by_operator.md) · [结果、图表与个人参数](results/human_model_by_operator_v1/analysis/report.md)

## 拟合人模型的闭环验证

使用归档的无人机随机悬停扰动，检验两个个人代表模型、十二套近优参数以及中等强度 PID 和零手速对照对三个不同目标的追踪能力。[模型配置与运行命令](docs/human_model_closed_loop.md) · [闭环结果与逐人判断](results/human_model_closed_loop_v1/analysis/report.md)

## 随机目标下的反馈型人行为仿真采集

使用 `feedback_startup` 人模型采集了 12 组、共 24,000 条正式轨迹。采集入口为 `python -m offline_sbi_with_flow_matching.feedback_collection`，数据位于 `results/feedback_startup_24k_v1_seed2026/`。[采集协议与读取示例](docs/feedback_startup_collection.md) · [分组结果与覆盖图](results/feedback_startup_24k_v1_seed2026/collection_report.md) · [早停原因分析](results/feedback_startup_24k_v1_seed2026/early_termination_analysis/report.md)

## 使用反馈型人行为数据训练 FMPE

沿用采集时的划分，保留完整的 30 s 轨迹。用 16,360 条轨迹训练 GRU 和 Transformer，两种架构各训练三个种子。在两组实物数据上选出全程 MAE 最低的新架构，与已归档的原 GRU 和连续贝叶斯比较。运行入口为 `python -m offline_sbi_with_flow_matching.feedback_fmpe`。[训练协议与命令](docs/feedback_startup_fmpe.md) · [实验结果](results/feedback_startup_fmpe_3seed_v1/report.md)

本批反馈仿真还支持按后验中位数 MAE 早停的三种子复训，比较原 CRPS/100、MAE/100 与 MAE/150。两套仿真和两名操作者均与连续贝叶斯逐帧配对。[MAE 复训设计与命令](docs/feedback_startup_fmpe_mae150.md) · [三套测试结果与设置差异](results/feedback_startup_fmpe_mae150_3seed_v2/report.md)

## 仿真与实物的人端行为差异

用目标和起始球位匹配的轨迹比较手速、纠偏时机及球–梁响应，再在相同的实物状态历史上比较级联 PID、一阶响应、纯延迟和状态反馈。运行 `python -m offline_sbi_with_flow_matching.behavior_gap` 可重建 `results/sim03_real_behavior_gap/` 下的数表与图。[分析结果与下一批仿真采集建议](docs/sim03_real_behavior_gap.md)

## 少量实物数据上的 FMCPE 校正

用已冻结的 GRU + FMPE 主干比较仅目标校正、仅观测校正和双流联合校正。观测校正分别作用于原始五通道轨迹和 GRU 的四维主成分。每轮外折用 14 条实物试验拟合，留出 7 条评估。运行前需要本仓库原 `sbi_03_seed2026`、`sbi_03_ablation_3seed_v1` 和连续贝叶斯 `real/formal_001` 归档及其原始数据。[数据、模型和统计协议](docs/fmcpe_calibration.md)

从仓库根目录运行。2026 筛选六种配置，2027 和 2028 复核仅目标流和两种双流。更新数由内折从 100、300、600 次中选择。

~~~bash
conda activate isaac-sim
python -m offline_sbi_with_flow_matching calibration prepare
python -m offline_sbi_with_flow_matching calibration selfcheck
python -m offline_sbi_with_flow_matching calibration train --phase screen --device cuda
python -m offline_sbi_with_flow_matching calibration evaluate --phase screen --device cuda
python -m offline_sbi_with_flow_matching calibration report --phase screen
python -m offline_sbi_with_flow_matching calibration train --phase replicate --device cuda
python -m offline_sbi_with_flow_matching calibration evaluate --phase replicate --device cuda
python -m offline_sbi_with_flow_matching calibration report --phase replicate
~~~

各阶段支持 `--run-id`。训练和回放按折续跑。可重复执行 `evaluate --phase screen --refresh-timing --device cuda`（或 `--phase replicate`）在空闲 GPU 上复测时延和数值分辨率，再执行对应的 `report`。在新运行目录下，`<主干种子>/<方法>/fold_<编号>/fit/` 保存外折权重，`evaluation/` 保存逐时刻后验摘要和诊断。`analysis_screen/` 和 `analysis_replicate/` 保存按试验配对的表和图。[本次结果与结论](results/sbi_03_fmcpe_calibration_v1/report.md)

## 六种方法与三个训练种子的实验

从仓库根目录运行。第一阶段复用单种子快照、两个正式 checkpoint 和对应回放。初始化与 CPU 自检可以重复执行。

~~~bash
conda activate isaac-sim
python -m offline_sbi_with_flow_matching suite init --source-run sbi_03_seed2026
python -m offline_sbi_with_flow_matching suite selfcheck
~~~

运行 `python -m pytest -q offline_sbi_with_flow_matching/tests` 可复验回归测试。有 CUDA 设备时，测试还会在 GPU 上为每种配置执行一次短前缀反向传播，并检查 128 个后验分位点。

正式训练分两批手动启动。第一条训练命令补齐种子 2026 下的四个模型，第二条训练其余十二个。每轮按仿真验证 CRPS 选权重，最多 100 轮，连续 10 轮未改善即结束。

~~~bash
python -m offline_sbi_with_flow_matching suite train --seeds 2026
python -m offline_sbi_with_flow_matching suite train --seeds 2027 2028
python -m offline_sbi_with_flow_matching suite evaluate
python -m offline_sbi_with_flow_matching suite report
~~~

单个作业可用 `suite train --seeds 2026 --models gru_rqs`。在同一套实验中重跑训练命令会核验并跳过已完成作业。中断的单个模型从其训练种子重新开始。显存紧张时可加 `--microbatch 2`，有效 batch 仍为 32。各子命令均支持 `--suite-id`。

新产物位于 `results/sbi_03_ablation_3seed_v1/`。初始化生成 `suite_manifest.json` 和 `budget.json`，自检生成 `selfcheck.md`。新增权重位于 `seeds/<种子>/models/<模型>/`。全部 18 个模型冻结后执行回放，再生成 `analysis/` 和独立的 `report.md`。数据、模型、配对差值和排期依据见[扩展实验协议](docs/ablation_protocol.md)。

## GRU + FMPE 与连续贝叶斯的后验中位数对比

实物图使用两种方法对同一条实物轨迹的归档预测。仿真图使用三类 `_03` 留出轨迹，将 `simulation_02/formal_001` 中冻结的连续贝叶斯 response 参数回放到 GRU 的测试集上。图中每条曲线是逐时刻的跨试验 MAE，阴影为 ±1 个样本标准差。[实物对比结果](results/real_gru_fmpe_vs_bayes_continuous_response/README.md) · [仿真对比结果](results/simulation_03_gru_fmpe_vs_bayes_continuous_response/README.md)

~~~bash
python -m offline_sbi_with_flow_matching.compare_real_median_mae
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m offline_sbi_with_flow_matching.compare_simulation_median_mae --workers 8
~~~

## 原单种子实验的数据准备与功能验收

从仓库根目录运行。已有 `isaac-sim` conda 环境提供所需 Python 包，离线程序直接读取日志。其他环境可使用本目录的 [requirements.txt](requirements.txt)。

~~~bash
conda activate isaac-sim
python -m offline_sbi_with_flow_matching prepare
python -m offline_sbi_with_flow_matching selfcheck
python -m offline_sbi_with_flow_matching estimate-time --save
python -m pytest -q offline_sbi_with_flow_matching/tests
~~~

默认运行目录为 `offline_sbi_with_flow_matching/results/sbi_03_seed2026/`。同一次实验的各条命令应使用相同的 `--run-id`。准备阶段检查原始文件、生成分区和训练尺度，缓存五个物理通道。重复准备会核对指纹；替换同名原始日志后，请指定新的运行 ID 保存新快照。

`selfcheck` 在 CPU 上对两个模型分别执行一次优化更新，使用仿真训练分区的三个短前缀。评分、bootstrap、作图和报告排版使用临时合成试验，验收记录见 `selfcheck.json`。`estimate-time` 直接按工作量和理论预算计算。

## 原单种子实验的训练与回放

下列命令分别训练两个模型、评估冻结的最佳 checkpoint、生成独立结果文档。训练入口每次运行一个模型，默认设备为 CUDA。

~~~bash
python -m offline_sbi_with_flow_matching train --model gru_fmpe
python -m offline_sbi_with_flow_matching train --model transformer_fmpe
python -m offline_sbi_with_flow_matching evaluate
python -m offline_sbi_with_flow_matching report
~~~

Transformer 默认每次反传 4 条轨迹。显存较少时可对其训练命令指定 `--microbatch 2` 或 `--microbatch 1`，有效 batch 始终为 32。每个模型和评估阶段在完整成功后发布到运行目录。新的正式实验使用独立运行 ID。

| 产物 | 内容 |
|---|---|
| `prepared/audit.json`、`prepared/splits.json` | 原始与缓存 SHA-256、配对检查、分区、训练均值和标准差 |
| `selfcheck.md`、`selfcheck.json`、`budget.json` | 本阶段验收总结、机器可读检查记录与理论预算 |
| `models/<模型>/` | 最佳权重、输入尺度、配置、训练与验证历史、最佳轮次及更新次数 |
| `evaluation/` | 两个模型逐时刻的米制后验摘要、数值精度对照、真人时间对齐信息与 checkpoint 指纹 |
| `analysis/`、`report.md` | 逐轨迹与分目标指标、配对差值及区间、图表和中文结果总结 |

数据、建模与统计约定见[设计文档](docs/design.md)。本机排期与计算依据见[理论耗时预算](docs/experiment_budget.md)。
