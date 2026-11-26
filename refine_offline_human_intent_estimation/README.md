# 统一离线人意图估计

独立于 Isaac Sim 的 NumPy/SciPy 离线包。统一比较位置测量、线性行为模型＋RLS、连续联合贝叶斯和离散联合贝叶斯。原始日志只读，正常运行不导入旧估计包。

## 方法与实验

| 方法 | 主配置 |
|---|---|
| `current_position` | 当前球位置 |
| `window_average` | 训练验证选择的因果窗口平均 |
| `static_rls` | 静态模型＋完整输出保护 |
| `increment_rls` | 累计增量模型＋完整输出保护 |
| `bayes_continuous` | 连续目标，瞬时/0.3 s 响应 |
| `bayes_discrete_5cm` | 0–0.7 m、15 个候选，瞬时/0.3 s 响应 |
| `bayes_discrete_2p5cm` | 0–0.7 m、29 个候选，瞬时/0.3 s 响应 |

共 10 个主配置。全部贝叶斯固定附加时延 τ=0，主点估计为边缘中位数。两个增益始终是连续变量。RLS 另运行原始输出、仅门控保持、去平滑、去限速四种消融，固定主配置选出的模型参数。

## 阅读代码

```mermaid
flowchart LR
  A[只读原始日志] --> B[data: 对齐与整轨迹划分]
  B --> C[不含目标标签的 ObservableStep]
  C --> D[registry: 创建统一估计器]
  D --> E[发布估计与后验/保护诊断]
  E --> F[按方法保存 NPZ]
  F --> G[统一指标、CSV 与图表]
  B --> H[训练折选参和必要噪声标定]
  H --> D
```

`methods/estimators.py` 中的公开接口是 `reset(env_ids=None)` 和 `update(observation) -> Estimate`。`Estimate.estimate`、`Estimate.raw` 为 `(batch_size,)` 的 float64 数组，诊断以字典返回。贝叶斯另有 `get_posterior_summary()`。padding 通过 `active` 指定，不推进对应环境状态。

`evaluation/selection.py` 只处理训练/验证，`evaluation/replay.py` 负责无标签估计回放，`evaluation/reporting.py` 从归档重建呈现。增加新估计器时在 registry 注册工厂和配置，不需要复制指标或绘图流程。

`simulation_02` 使用 weak/middle/strong 三组，每组 200 校准＋800 测试，校准内两折验证。`real` 使用 zero_action 的 12 条、zero_action_mj 的 9 条轨迹，外层三折、内层两折。所有方法按完整验证轨迹 MAE 选择参数；真实目标不进入估计器。实物全数据最终配置与生成成绩的折配置分开保存。

## 从仓库根目录运行

安装 `requirements.txt` 所列依赖，无需启动仿真。本机已验证解释器是 `/home/wenminggong/anaconda3/envs/isaac-sim/bin/python`；下面的 `python3` 应指向具有这些依赖的环境。

```bash
python3 -B -m refine_offline_human_intent_estimation audit --suite real
python3 -B -m refine_offline_human_intent_estimation audit --suite simulation_02

python3 -B -m refine_offline_human_intent_estimation run \
  --suite real --smoke --run-id smoke_example --workers 4

python3 -B -m refine_offline_human_intent_estimation run \
  --suite simulation_02 --run-id formal_example --workers 16

python3 -B -m refine_offline_human_intent_estimation run \
  --suite real --run-id formal_example --workers 4
```

命令内部限制 BLAS 为单线程，`--workers` 控制独立离线工作进程。默认 `run` 完成选参、冻结、留出评估、RLS 消融和报告。已有目录拒绝覆盖；失败后使用原命令加 `--resume`，只允许 worker 数改变。恢复时检查源代码、输入摘要、配置和划分。

`--config refine_offline_human_intent_estimation/configs/real.yaml` 可覆盖参数和搜索范围，仿真对应 `configs/simulation_02.yaml`；`--methods static_rls bayes_discrete_5cm` 可选择方法。请求 RLS 时会内部选择其回退窗口，但报告仅包含请求的方法。

冻结重放使用**已完成运行目录**：

```bash
python3 -B -m refine_offline_human_intent_estimation run \
  --suite real --frozen refine_offline_human_intent_estimation/results/real/formal_001 \
  --run-id frozen_example --workers 4
```

配置、方法列表、smoke 标志、输入和划分必须与来源一致；原运行使用自定义 YAML 时同时传入该配置。冻结运行仍使用各折配置生成留出预测，不以全数据最终配置替代。

## 结果与复核

仿真和实物分别保存于 `results/simulation_02/<run_id>` 和 `results/real/<run_id>`。各方法、变体、数据组独立归档。正式结果入口：

- [仿真报告](results/simulation_02/formal_001/comparison/report.md)
- [实物报告](results/real/formal_001/comparison/report.md)

每份报告提供三个时间窗口的量化表、平均绝对误差时间曲线、episode MAE 箱线图及均值置信区间。主表包含 MAE/RMSE、bootstrap 区间和有效样本数；概率指标及 RLS 消融另存 CSV。图中误差为 cm，归档为 m。

本批完整仿真归档约 7 GB，重复生成完整运行时应预留至少 8 GB 输出空间。正式运行清单中的 `source_archive` 指向产生预测的代码快照，`run.log` 保存运行进度；`postprocessing` 记录后续报告展示和清单元数据的补充，预测文件保持不变。验证证据汇总于 [validation.json](results/validation.json)。

```bash
python3 -B -m refine_offline_human_intent_estimation summarize \
  --run refine_offline_human_intent_estimation/results/real/formal_001

python3 -B -m refine_offline_human_intent_estimation verify \
  --run refine_offline_human_intent_estimation/results/real/formal_001 --workers 4

python3 -B -m pytest refine_offline_human_intent_estimation/tests -q -p no:cacheprovider
```

`summarize` 仅从预测归档重建表图。`verify` 重新读取原始数据、核对输入摘要及时间对齐、重算汇总指标，并使用每条归档中的冻结参数回放全部预测。`--limit N` 仅限制回放数量，验证文件明确标记为部分回放。

smoke 使用每条轨迹前 1 s，仿真每组校准/测试各 4 条，实物保留全部轨迹及划分；候选网格不缩减。smoke 的前/后 5 s 指标为空，不能用于正式结论。

## 设计文档

详细推导建议按以下顺序阅读：

1. [RLS 如何估计目标](docs/rls_estimation.md)：归一化、岭回归目标、逐步递推、系数还原和目标比值。
2. [联合贝叶斯后验如何计算](docs/bayesian_inference.md)：观测似然、联合先验、充分统计量、条件增益后验和边缘化。
3. [中位数、均值、众数优化什么](docs/posterior_point_estimates.md)：后验决策、边缘与联合众数的区别、可信区间和 CRPS。

各方法文档进一步说明特征构造、数值实现、初始化、超参数、输出字段和局限：

- [当前位置](docs/current_position.md)、[窗口平均](docs/window_average.md)
- [静态 RLS](docs/static_rls.md)、[累计增量 RLS](docs/increment_rls.md)、[输出保护](docs/output_stabilization.md)
- [连续联合贝叶斯](docs/bayesian_continuous.md)、[离散联合贝叶斯](docs/bayesian_discrete.md)、[响应变体](docs/response_variants.md)
- [评估协议与选参](docs/evaluation_protocol.md)、[归档格式](docs/result_schema.md)、[迁移说明](docs/migration.md)

方法文档区分三个问题：episode 内怎样从观测得到估计，离线怎样按验证全程 MAE 选参，以及冻结后怎样报告留出成绩。贝叶斯部分使用概率推断和网格选参，没有使用贝叶斯优化的代理模型或采集函数。

不包含独立的已知目标拟合、时延搜索、目标轮廓或残差分析。训练噪声标定仅作为贝叶斯选参的内部步骤。已有数据曾参与模型开发；实物成绩只描述已有两组 zero-action 数据，不代表新受试者泛化。
