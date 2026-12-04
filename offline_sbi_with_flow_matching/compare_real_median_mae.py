"""Compare archived GRU + FMPE and continuous Bayesian response posteriors on real trials."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .median_mae import BAYES, GRU, SUITE, aggregate, plot_curves as plot_group_curves, read_gru_errors, window_table
from .protocol import REAL_GROUPS, REPO, ROOT, SUITE_ID, write_text


BASELINE = REPO / "refine_offline_human_intent_estimation/results/real/formal_001"
OUTPUT = ROOT / "results/real_gru_fmpe_vs_bayes_continuous_response"


def read_trial_errors() -> tuple[pd.DataFrame, list[int]]:
    """Pair both archives by physical trial and the last observed frame at each score time."""
    manifest = json.loads((SUITE / "suite_manifest.json").read_text())
    source = SUITE.parent / manifest["source_run"] / "evaluation/manifest.json"
    audit = json.loads((BASELINE / "data_audit.json").read_text())
    if json.loads(source.read_text())["real_sources"] != audit:
        raise ValueError("The two archives describe different physical trials or source files")

    paired, seeds = read_gru_errors("real", manifest)

    splits = json.loads((BASELINE / "splits.json").read_text())
    trials = {(group, trial["env_id"]): trial for group in REAL_GROUPS for trial in audit[group]["trials"]}
    by_trial = paired.groupby(["group", "id"], sort=False)
    if set(by_trial.groups) != set(trials):
        raise ValueError("Incomplete pairing of real trials")
    interval = manifest["protocol"]["score_interval_s"]
    score_grid = np.sort(paired["score_time_s"].unique())
    np.testing.assert_allclose(score_grid, np.arange(1, len(score_grid) + 1) * interval, rtol=0, atol=1e-9)
    paired[BAYES] = np.nan
    for (group, trial_id), rows in by_trial:
        trial = trials[group, trial_id]
        archive = BASELINE / "methods" / BAYES / group / "predictions" / f"{trial_id:04d}_{trial['episode_id']}.npz"
        with np.load(archive, allow_pickle=False) as pred:
            held_out = [s["fold"] for s in splits if trial_id in s["groups"][group]["test"]]
            if (pred["method"].item(), pred["variant"].item(), int(pred["env_id"]), int(pred["episode_id"])) != (
                "bayes_continuous", "response", trial_id, trial["episode_id"]
            ) or held_out != [int(pred["fold"])]:
                raise ValueError(f"Incorrect out-of-fold prediction in {archive}")
            goal = float(pred["goal"])
            np.testing.assert_allclose(rows["goal_m"], goal, rtol=0, atol=1e-8)
            np.testing.assert_array_equal(rows["score_time_s"], score_grid)
            times = pred["sample_time_s"]
            frames = np.searchsorted(times, score_grid + 1e-9, side="right") - 1
            np.testing.assert_array_equal(rows["frame"], frames)
            np.testing.assert_allclose(times[frames], rows["source_time_s"], rtol=0, atol=1e-9)
            median = pred["quantiles"][:, 3]  # Archived order: .025, .05, .25, .50, .75, .95, .975.
            np.testing.assert_array_equal(pred["estimate"], median)
            paired.loc[rows.index, BAYES] = 100 * np.abs(median[frames] - goal)
    if not np.isfinite(paired[[GRU, BAYES]]).all().all():
        raise ValueError("Nonfinite paired errors")
    return paired, seeds


def plot_curves(curves: pd.DataFrame) -> None:
    plot_group_curves(curves, {group: group for group in REAL_GROUPS}, OUTPUT)


def write_summary(curves: pd.DataFrame, seeds: list[int]) -> None:
    times = np.sort(curves["score_time_s"].unique())
    write_text(OUTPUT / "README.md", f"""# 两种实物意图估计方法的后验中位数误差

图中每个点对应试验的同一物理时刻。横坐标从 {times[0]:g} 到 {times[-1]:g} s，每 {times[1]-times[0]:g} s 取一次，共 {len(times)} 个时刻。每条轨迹均使用该时刻之前或恰在该时刻的最后一个观测帧。两种方法逐试验使用相同的目标、时间戳和帧索引。每条轨迹另存的不规则终点未计入，图中的 30 s 刻度仅标示时间轴。

先对每条试验取后验中位数与该试验目标的绝对差，并从 m 换算到 cm。GRU + FMPE 使用完整输入，分别对训练种子 {", ".join(map(str, seeds))} 求绝对误差，再在同一条试验的同一时刻对三个误差取平均。连续贝叶斯 response 方法使用该试验外层留出折的后验第 50 百分位。每个时刻对试验等权计算 MAE，阴影为试验间均值 ±1 个样本标准差（分母为试验数减一），绘图下界截于 0 cm。CSV 同时保留样本方差（cm²）及标准差（cm）。

| 数据集 | 时段 | GRU + FMPE（cm） | 连续贝叶斯 response（cm） | GRU 减连续贝叶斯（cm） |
|---|---|---:|---:|---:|
{window_table(curves, REAL_GROUPS)}

表中对所选时段内各网格点的 MAE 等权平均，差值在四舍五入前计算。前 5 s 含 5 s，20 s 后从 20.2 s 起算。

在这批实物试验上，连续贝叶斯方法在两个数据集的前 5 s 和全时段均取得更低的 MAE。20 s 后，两种方法在 `zero_action` 上的时段平均误差接近，`zero_action_mj` 上仍以连续贝叶斯方法的误差更低。GRU + FMPE 仅用仿真数据训练。连续贝叶斯方法在每个外层折使用另外 14 条实物轨迹标定和选参，然后预测该折的 7 条留出轨迹。

## 来源与复现

- GRU + FMPE 的三个预测文件由 `offline_sbi_with_flow_matching/results/{SUITE_ID}/evaluation/manifest.json` 指定，使用 `median` 列及 `on_grid=1` 的实物记录。
- 连续贝叶斯预测位于 `refine_offline_human_intent_estimation/results/real/formal_001/methods/bayes_continuous/response/<group>/predictions/`。使用 `quantiles[:, 3]` 并核对其与归档点估计和外层折编号一致。
- 图像为 `median_mae_over_time.png` 和 `median_mae_over_time.pdf`。逐时刻统计保存在 `pointwise_mae.csv`。
- 在仓库根目录运行 `python -m offline_sbi_with_flow_matching.compare_real_median_mae` 可重新生成本目录的图表。
""")


def main() -> None:
    paired, seeds = read_trial_errors()
    curves = aggregate(paired)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    curves.to_csv(OUTPUT / "pointwise_mae.csv", index=False, float_format="%.12g")
    plot_curves(curves)
    write_summary(curves, seeds)


if __name__ == "__main__":
    main()
