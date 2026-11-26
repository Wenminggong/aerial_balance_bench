# 归档与重算

路径层级为 `results/<suite>/<run_id>/methods/<method>/<variant>/<group>/predictions/<env_id>_<episode_id>.npz`。NPZ 禁止 pickle，保留 float64 原始计算精度；同一 episode 不存 padding。统计量、时间和目标均以物理 SI 单位保存。

共用字段：sample_time_s、原始 pre/post source 索引、env_id、episode_id、fold、goal、method、variant、spec_json、active、estimate、raw。实物额外保留源时钟时间。仿真 pre/post 同行索引指向原始 rollout 对应的不同字段。

RLS 增加 coefficients、denominator、residual、reason 和 guard_*。无保护变体有 clipped 字段。原始 NaN 比值允许存在，但发布 estimate 必须有限。

贝叶斯增加 statistics(T,14)、quantiles(T,7)、mean(T,3)、covariance(T,3,3)、crps(T)。参数顺序 `[g,kp,kv]`；分位水平 `[.025,.05,.25,.5,.75,.95,.975]`。离散方法增加 candidate_goals(N) 与 probability(T,N)。给定某一帧 statistics 和 spec_json 中的 posterior 参数可重建后验，不必保存三维密度网格。

## 从一条归档理解后验和点估计

以下示例从已有的连续或离散贝叶斯 NPZ 重建一帧后验，只读取归档。将 `path` 替换为实际文件；不需要真实目标来构造后验。

```python
import json
from pathlib import Path
import numpy as np
from refine_offline_human_intent_estimation.methods.bayesian.conditional import SufficientStatistics
from refine_offline_human_intent_estimation.methods.estimators import posterior, point_value

path = Path("path/to/bayesian_episode.npz")
with np.load(path, allow_pickle=False) as saved:
    frame = len(saved["statistics"]) - 1
    spec = json.loads(str(saved["spec_json"].item()))
    stats = SufficientStatistics.unpack(saved["statistics"][frame])
    post = posterior(stats, spec)
    print({rule: point_value(post, rule) for rule in ("median", "mean", "mode")})
    print("分位数:", post.quantiles())
    print("联合均值 [g, kp, kv]:", post.mean)
    print("联合协方差:", post.covariance)
    gain_mean, gain_cov = post.conditional(np.array([0.35]))
    print("给定 g=0.35 的截断增益均值/协方差:", gain_mean, gain_cov)
    if spec["representation"] == "continuous":
        print("CDF(0.35):", post.cdf(0.35))
        print("若干目标处的密度:", post.density(np.array([0.25, 0.35, 0.45])))
    else:
        print("候选与质量:", np.column_stack((post.goals, post.probability)))
    # 只有评分才读取真实目标；不回传给 posterior()。
    print("CRPS:", post.crps(float(saved["goal"].item())))
```

同时计算三个点估计是为了理解同一后验的不同决策；原运行发布哪一个由 `spec["point_estimate"]` 决定，不能将新计算值当作原 `estimate`。连续重建无需上一帧分位数，但积分分段可能不同，比较时应使用数值容差。

定义和推导见[联合后验](bayesian_inference.md)、[连续数值实现](bayesian_continuous.md)、[离散质量](bayesian_discrete.md)和[点估计的损失](posterior_point_estimates.md)。

## 配置、来源与汇总文件

每个方法/变体保存 selected_configs.yaml；实物还保存 final_config.yaml。selection_scores.csv 包含候选设置、外层折/最终阶段及验证全程 MAE；中间候选预测不落盘。总 selection.json 用于恢复及冻结运行。

manifest.json 包含运行状态、smoke、完整解析配置、数据和代码摘要、依赖版本、实际命令参数、工作目录、方法列表、划分和耗时。data_audit.json 记录原始输入 SHA-256 与审计；splits.json 保存实际外层划分。输入日志继续保留在原位置。本批正式运行另保留运行日志及对应 source_digest 的代码 ZIP 快照。

`identity.source_digest` 对应产生预测时的运行代码；`postprocessing` 记录其后仅修改报告展示或运行清单的代码版本。`verification.json.source_digest` 对应复核时的工作区版本。代码快照保留相应历史实现，使这些版本区别可以追溯。

comparison/ 下的 metrics.csv 是长表，key 为 group/method/variant/window/metric，包含 mean/std/ci_low/ci_high/n_episodes/n_valid。macro 的 std 记 NaN，因为它不是单一 pooled episode 分布。error_curves.csv 保存每个实际绘图网格的均值与置信带；paired_differences.csv 给出对当前位置基线的配对全程 MAE 差值。

`summarize --run ...` 只读取预测归档即可重建所有表图。`verify --run ...` 从原始数据冻结回放，逐数组与归档比较，并独立重算主要汇总；verify 不改写预测文件。完整验证和 `--limit` 部分回放在 verification.json 中明确区分。
