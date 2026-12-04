"""Replay the frozen continuous Bayesian response model on the GRU's _03 test split."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from refine_offline_human_intent_estimation.methods.bayesian.conditional import SufficientStatistics
from refine_offline_human_intent_estimation.methods.bayesian.model import statistics_series
from refine_offline_human_intent_estimation.methods.estimators import point_value, posterior
from .datasets import Prepared
from .median_mae import BAYES, GRU, SUITE, aggregate, plot_curves, read_gru_errors, window_table
from .protocol import GROUPS, REPO, ROOT, write_text
from .scoring import score_grid


BASELINE = REPO / "refine_offline_human_intent_estimation/results/simulation_02/formal_001"
CONFIG = BASELINE / "methods" / BAYES / "selected_configs.yaml"
OUTPUT = ROOT / "results/simulation_03_gru_fmpe_vs_bayes_continuous_response"
TITLES = {"weak": "弱协作", "middle": "中等协作", "strong": "强协作"}


def frozen_spec() -> dict:
    run = json.loads((BASELINE / "manifest.json").read_text())
    if run["status"] != "complete" or run["smoke"]:
        raise ValueError("Expected the completed formal simulation baseline")
    spec = yaml.safe_load(CONFIG.read_text())["0"]
    if (spec["representation"], spec["point_estimate"], spec["response_seconds"], spec["delay_seconds"]) != (
        "continuous", "median", 0.3, 0.
    ):
        raise ValueError("Unexpected archived Bayesian response configuration")
    return spec


def posterior_medians(values: np.ndarray, frames: np.ndarray, dt: float, spec: dict) -> np.ndarray:
    """Accumulate every native observation and integrate at the GRU readout frames."""
    series = statistics_series(np.asarray(values, dtype=np.float64), dt, spec["response_seconds"])
    return np.array([point_value(posterior(SufficientStatistics.unpack(series[k]), spec, moments=False), "median")
                     for k in frames])


def compare(workers: int) -> tuple[pd.DataFrame, list[int], dict]:
    manifest = json.loads((SUITE / "suite_manifest.json").read_text())
    prepared = Prepared.open(SUITE.parent / manifest["source_run"])
    if prepared.audit["fingerprint"] != manifest["fingerprint"]:
        raise ValueError("Prepared _03 data do not match the evaluation suite")
    trials = prepared.trials("test")
    dt = prepared.audit["dt"]
    grid, frames, regular = score_grid(trials[0].times, manifest["protocol"]["score_interval_s"])
    if not regular.all() or frames[-1] != len(trials[0].times) - 1:
        raise ValueError("Expected all complete _03 trials to end on the score grid")
    paired, seeds = read_gru_errors("simulation", manifest)
    rows = paired.groupby(["group", "id"], sort=False)
    if set(rows.groups) != {(t.group, t.trial_id) for t in trials}:
        raise ValueError("GRU predictions differ from the frozen _03 test IDs")
    for trial in trials:
        data = rows.get_group((trial.group, trial.trial_id))
        np.testing.assert_allclose(data["goal_m"], trial.goal, rtol=0, atol=1e-9)
        np.testing.assert_allclose(data["score_time_s"], grid, rtol=0, atol=1e-9)
        np.testing.assert_array_equal(data["frame"], frames)
        np.testing.assert_allclose(data["source_time_s"], trial.times[frames], rtol=0, atol=1e-9)

    spec = frozen_spec()
    medians = np.full(len(paired), np.nan)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        estimates = executor.map(posterior_medians, (t.values for t in trials), repeat(frames), repeat(dt), repeat(spec))
        for i, (trial, values) in enumerate(zip(trials, estimates, strict=True), 1):
            medians[rows.indices[trial.group, trial.trial_id]] = values
            if i % 100 == 0:
                print(f"Bayesian replay on the _03 test split: {i}/{len(trials)} trials", flush=True)
    if not np.isfinite(medians).all() or medians.min() < 0 or medians.max() > 0.7:
        raise ValueError("Invalid Bayesian posterior median")
    paired["bayes_median_m"] = medians
    paired[BAYES] = 100 * np.abs(medians - paired["goal_m"])
    return paired, seeds, spec


def write_summary(curves: pd.DataFrame, seeds: list[int], spec: dict, output: Path) -> None:
    times = np.sort(curves["score_time_s"].unique())
    means = curves.pivot(index=["group", "score_time_s"], columns="method", values="mean_abs_error_cm")
    lower_counts = (means[GRU] < means[BAYES]).groupby(level="group").sum()
    counts = "、".join(str(lower_counts[group]) for group in GROUPS)
    write_text(output / "README.md", f"""# 仿真测试集上的意图后验中位数误差

弱、中、强协作各取 `_03` 留出测试集的 200 条完整轨迹。组间共享 200 个环境编号和相应的初始球位、目标，每个子图内两种方法逐轨迹、逐帧配对。以试验起点为时间零，在 {times[0]:g}–{times[-1]:g} s 之间每 {times[1]-times[0]:g} s 读出一次后验，共 {len(times)} 个时刻，包含 30 s 末帧。

GRU + FMPE 使用完整五维输入，训练和验证均来自 `_03`，每类有 1,600 条训练轨迹、200 条验证轨迹。种子 {", ".join(map(str, seeds))} 各自产生后验中位数，先在单条轨迹的同一时刻对三次绝对误差取平均，再对轨迹等权平均。连续贝叶斯 response 使用 `simulation_02/formal_001` 冻结的仿真配置。该配置在 `_02` 每类 200 条校准轨迹上选定，响应时间为 {spec["response_seconds"]:g} s，噪声尺度为 {spec["posterior"]["sigma"]:.8g} m/s。回放 `_03` 时保留这些参数，在 60 Hz 原生观测上逐帧累计充分统计量，仅在评分时刻求连续后验的 0.5 分位数。测试轨迹的目标标签只用于计分。`_02` 和 `_03` 的目标采样范围分别为 [0.20, 0.50] m 和 [0.10, 0.60] m，因此两种冻结方法的训练和标定条件不同。

曲线为各时刻后验中位数相对目标的平均绝对误差（MAE，cm）。阴影为跨轨迹均值 ±1 个样本标准差，显示下界截于 0 cm。下表对窗口内的评分时刻等权平均，前 5 s 取 (0, 5]，20 s 后取 (20, 30]。差值在四舍五入前计算，负值表示 GRU 的误差较低。

| 协作强度 | 时段 | GRU + FMPE（cm） | 连续贝叶斯 response（cm） | GRU 减连续贝叶斯（cm） |
|---|---|---:|---:|---:|
{window_table(curves, GROUPS)}

每组均有 {len(times)} 个评分时刻。弱、中、强协作中，GRU + FMPE 的跨试验平均误差分别在 {counts} 个时刻更低。

## 文件与复现

- `median_mae_over_time.png` 与 `median_mae_over_time.pdf` 为三组对比图。逐时刻均值、样本方差（cm²）和样本标准差（cm）见 `pointwise_mae.csv`。
- `paired_test_readouts.csv.gz` 保存轨迹编号、目标、评分及原生时间、帧编号、贝叶斯后验中位数和两种方法的逐轨迹绝对误差。
- GRU 逐种子后验来自 `{(SUITE / "evaluation/manifest.json").relative_to(REPO)}`。贝叶斯参数来自 `{CONFIG.relative_to(REPO)}`。原始 `_02` 归档曲线基于 20 s 轨迹，本图全部曲线使用 30 s 的 `_03` 轨迹。
- 在仓库根目录运行 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m offline_sbi_with_flow_matching.compare_simulation_median_mae --workers 8` 可重新生成结果。
""")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8, help="Number of CPU processes for Bayesian replay")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    paired, seeds, spec = compare(args.workers)
    curves = aggregate(paired)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plot_curves(curves, TITLES, OUTPUT)
    paired.rename(columns={GRU: "gru_mean_seed_abs_error_cm", BAYES: "bayes_abs_error_cm"}).to_csv(
        OUTPUT / "paired_test_readouts.csv.gz", index=False, float_format="%.16g")
    curves.to_csv(OUTPUT / "pointwise_mae.csv", index=False, float_format="%.12g")
    write_summary(curves, seeds, spec, OUTPUT)


if __name__ == "__main__":
    main()
