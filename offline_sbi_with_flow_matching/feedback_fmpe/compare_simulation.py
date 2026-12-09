"""Compare feedback-trained FMPE and the frozen simulation Bayesian response on two test sets."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from refine_offline_human_intent_estimation.data.core import sha256
from ..compare_simulation_median_mae import CONFIG, OUTPUT as REFERENCE, TITLES, frozen_spec, posterior_medians
from ..datasets import Prepared, Trial
from ..median_mae import BAYES, aggregate, plot_curves
from ..protocol import (DT, GOAL_MAX, MODELS, N_STEPS, REPO, SOURCE_RUN, TRAIN_SEEDS, Protocol,
                        publish_directory, run_directory, write_text)
from ..scoring import STAT_FIELDS, WINDOWS, replay, score_grid
from ..suite import stage_lock
from ..training import load_frozen, microbatch_size
from .data import RUN_ID, FeedbackPrepared
from .report import _seal, _verify
from .runner import frozen_roster


DATASETS = ("feedback_startup", "simulation_03")
METHODS = (*MODELS, BAYES)
STYLES = {MODELS[0]: ("新 GRU + FMPE", "#1c6595", "-"), MODELS[1]: ("新 Transformer + FMPE", "#007a57", "-."),
          BAYES: ("连续贝叶斯（response）", "#b35319", "--")}
FEEDBACK_TITLES = {"G01": "G01 · A 拟合及镜像", "G02": "G02 · B 拟合及镜像"}
for i, bias in enumerate(("零偏置", "微偏置", "小偏置", "中偏置", "大偏置")):
    for j, gain in enumerate(("低增益", "中高增益")):
        group = f"G{3+2*i+j:02d}"
        FEEDBACK_TITLES[group] = f"{group} · {gain} / {bias}"
ID = ["group", "id", "frame"]
PHYSICAL = ["score_time_s", "source_time_s", "goal_m"]


def readout_table(trials: list[Trial]) -> tuple[pd.DataFrame, np.ndarray]:
    times = (np.arange(N_STEPS) + 1) * DT
    grid, frames, regular = score_grid(times, Protocol().score_interval_s)
    if not regular.all() or frames[-1] != N_STEPS - 1:
        raise ValueError("Expected the native terminal frame on the common simulation grid")
    for t in trials:
        np.testing.assert_array_equal(t.times, times)
        if t.domain != "simulation" or len(t.values) != len(times):
            raise ValueError(f"Incomplete simulation trial {t.group}/{t.trial_id}")
    readouts = pd.DataFrame({"group": np.repeat([t.group for t in trials], len(grid)),
                             "id": np.repeat([t.trial_id for t in trials], len(grid)),
                             "frame": np.tile(frames, len(trials)), "score_time_s": np.tile(grid, len(trials)),
                             "source_time_s": np.tile(times[frames], len(trials)),
                             "goal_m": np.repeat([t.goal for t in trials], len(grid))})
    return readouts.set_index(ID, verify_integrity=True), frames


def aligned(expected: pd.DataFrame, archived: pd.DataFrame) -> pd.DataFrame:
    indexed = archived.set_index(ID, verify_integrity=True)
    if len(indexed) != len(expected):
        raise ValueError("Archive and held-out split have different readout counts")
    indexed = indexed.loc[expected.index]
    np.testing.assert_allclose(indexed[PHYSICAL], expected[PHYSICAL], rtol=0, atol=1e-9)
    return indexed


def new_test_medians(run: Path, expected: pd.DataFrame, cell: dict) -> np.ndarray:
    path = run / cell["path"]
    if sha256(path) != cell["predictions_sha256"]:
        raise ValueError(f"Prediction archive changed: {path}")
    df = pd.read_csv(path, usecols=[*ID, *PHYSICAL, "domain", "on_grid", "median"], float_precision="round_trip")
    sim = df.loc[df.domain.eq("simulation")]
    if not sim.on_grid.eq(1).all():
        raise ValueError("Unexpected irregular simulation readout")
    return aligned(expected, sim)["median"].to_numpy()


def old_test_medians(run: Path, training: FeedbackPrepared, trials: list[Trial], frames: np.ndarray,
                     name: str, seed: int, device: torch.device) -> np.ndarray:
    cfg = Protocol(seed=seed)
    folder = run / "seeds" / str(seed) / "models" / name
    # The checkpoint and normalizer belong to the feedback training run, including on the PID test set.
    model = load_frozen(folder / "best.pt", name, training, device, cfg)
    scored = replay(model, trials, cfg.score_interval_s, cfg.score_particles,
                    cfg.heun_steps, microbatch_size(name, None, cfg))
    medians = []
    for trial, row in zip(trials, scored, strict=True):
        if row.trial is not trial or not row.on_grid.all():
            raise ValueError("FMPE replay returned a different trial or score grid")
        np.testing.assert_array_equal(row.indices, frames)
        np.testing.assert_allclose(row.score_times, trial.times[frames], atol=1e-9, rtol=0)
        medians.append(row.statistics[:, STAT_FIELDS.index("median")])
    return np.concatenate(medians).astype(np.float64)


def bayesian_replay(trials: list[Trial], frames: np.ndarray, spec: dict, workers: int) -> np.ndarray:
    medians = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        estimates = pool.map(posterior_medians, (t.values for t in trials), repeat(frames), repeat(DT), repeat(spec))
        for i, values in enumerate(estimates, 1):
            if values.shape != frames.shape:
                raise ValueError("Invalid Bayesian prefix count")
            medians.append(values)
            if i % 250 == 0:
                print(f"Bayesian response: {i}/{len(trials)} trials", flush=True)
    return np.concatenate(medians)


def window_errors(curves: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for window, (lo, hi) in WINDOWS.items():
        part = curves[(curves.score_time_s > lo + 1e-9) & (curves.score_time_s <= hi + 1e-9)]
        table = part.groupby(["group", "method"]).mean_abs_error_cm.mean().unstack()[list(METHODS)]
        table.loc["macro"] = table.mean()
        for name in MODELS:
            table[name + "_minus_bayes_cm"] = table[name] - table[BAYES]
        rows.append(table.reset_index().assign(window=window))
    return pd.concat(rows, ignore_index=True)


def compare(run: Path, training: FeedbackPrepared, roster: dict, dataset: str, workers: int, device: torch.device) -> Path:
    source = training if dataset == "feedback_startup" else Prepared.open(run_directory(SOURCE_RUN))
    trials = source.trials("test")
    expected, frames = readout_table(trials)
    spec = frozen_spec()
    inputs = {"dataset": dataset, "test_fingerprint": source.audit["fingerprint"],
              "training_fingerprint": training.audit["fingerprint"], "experiment": sha256(run / "experiment.json"),
              "checkpoints": {f"{s}/{m}": info["checkpoint_sha256"] for (s, m), info in roster.items()},
              "bayes_config": str(CONFIG.relative_to(REPO)), "bayes_config_sha256": sha256(CONFIG),
              "test_trials": len(trials), "readouts_per_trial": len(frames)}
    if dataset == "feedback_startup":
        manifest_path = run / "evaluation/manifest.json"
        manifest = json.loads(manifest_path.read_text())
        cells = {(c["seed"], c["model"]): c for c in manifest["cells"]}
        if (set(cells) != set(roster) or len(manifest["cells"]) != len(roster)
                or manifest["experiment_sha256"] != inputs["experiment"] or manifest["simulation_trials"] != len(trials)
                or any(c["checkpoint_sha256"] != roster[k]["checkpoint_sha256"] for k, c in cells.items())):
            raise ValueError("Archived feedback predictions do not match the six frozen models and test set")
        inputs["fmpe_evaluation_sha256"] = sha256(manifest_path)
    else:
        archived_bayes = REFERENCE / "paired_test_readouts.csv.gz"
        inputs["bayes_readouts_sha256"] = sha256(archived_bayes)
        inputs["reference_curve_sha256"] = sha256(REFERENCE / "pointwise_mae.csv")
    target = run / "simulation_comparison" / dataset
    with stage_lock(run, f"compare-simulation-{dataset}"):
        if target.exists():
            _verify(target, inputs)
            return target
        with publish_directory(target) as out:
            paired = expected.copy()
            if dataset == "feedback_startup":
                paired["bayes_median_m"] = bayesian_replay(trials, frames, spec, workers)
            else:
                archive = pd.read_csv(archived_bayes, usecols=[*ID, *PHYSICAL, "bayes_median_m", "bayes_abs_error_cm"],
                                      float_precision="round_trip")
                old = aligned(expected, archive)
                paired["bayes_median_m"] = old.bayes_median_m
                for group in TITLES:
                    trial = next(t for t in trials if t.group == group)
                    checks = frames[[0, 24, 99, -1]]
                    replayed = posterior_medians(trial.values, checks, DT, spec)
                    archived = old.loc[[(group, trial.trial_id, k) for k in checks], "bayes_median_m"]
                    np.testing.assert_allclose(replayed, archived, atol=1e-8, rtol=0)
            goal = paired.goal_m.to_numpy()
            paired[BAYES] = 100 * np.abs(paired.bayes_median_m - goal)
            if dataset == "simulation_03":
                np.testing.assert_allclose(paired[BAYES], old.bayes_abs_error_cm, atol=1e-10, rtol=1e-12)
            posterior_columns = ["bayes_median_m"]
            for name in MODELS:
                errors = []
                for seed in TRAIN_SEEDS:
                    print(f"{dataset}: {seed}/{name}", flush=True)
                    pred = (new_test_medians(run, expected, cells[seed, name]) if dataset == "feedback_startup"
                            else old_test_medians(run, training, trials, frames, name, seed, device))
                    column = f"{name}_median_m_seed{seed}"
                    paired[column] = pred
                    posterior_columns.append(column)
                    errors.append(100 * np.abs(pred - goal))
                paired[name] = np.mean(errors, axis=0)
            median = paired[posterior_columns].to_numpy()
            if not np.isfinite(median).all() or median.min() < 0 or median.max() > GOAL_MAX:
                raise ValueError("Invalid physical posterior medians")
            paired = paired.reset_index()
            curves = aggregate(paired, METHODS)
            if dataset == "simulation_03":
                reference = pd.read_csv(REFERENCE / "pointwise_mae.csv")
                fields = ["score_time_s", "n_trials", "mean_abs_error_cm", "sample_sd_cm", "sample_variance_cm2"]
                for group in TITLES:
                    select = (curves.group == group) & (curves.method == BAYES)
                    old_select = (reference.group == group) & (reference.method == BAYES)
                    np.testing.assert_allclose(curves.loc[select, fields], reference.loc[old_select, fields],
                                               atol=1e-9, rtol=1e-10)
            paired.rename(columns={m: m.split("/")[0] + "_abs_error_cm" for m in METHODS}).to_csv(
                out / "paired_test_readouts.csv.gz", index=False, float_format="%.16g")
            curves.to_csv(out / "pointwise_mae.csv", index=False, float_format="%.12g")
            window_errors(curves).to_csv(out / "window_mae_cm.csv", index=False, float_format="%.12g")
            plot_curves(curves, FEEDBACK_TITLES if dataset == "feedback_startup" else TITLES, out, STYLES)
            _seal(out, inputs)
    return target


def write_summary(root: Path) -> None:
    rows, macro, observations = [], {}, []
    labels = {"feedback_startup": "feedback_startup", "simulation_03": "原 _03"}
    figures = []
    for dataset in DATASETS:
        folder = root / dataset
        table = pd.read_csv(folder / "window_mae_cm.csv")
        full = table[table.window.eq("full")].set_index("group")
        macro[dataset] = full.loc["macro"]
        groups = FEEDBACK_TITLES if dataset == "feedback_startup" else TITLES
        group_means = full.loc[list(groups)]
        wins = [(group_means[m] < group_means[BAYES]).sum() for m in MODELS]
        observations.append(f"{labels[dataset]} 的 {len(groups)} 组中，新 GRU 和新 Transformer 的全程 MAE "
                            f"分别在 {wins[0]} 组和 {wins[1]} 组低于贝叶斯。")
        if dataset == "feedback_startup":
            hard = full.loc["G11"]
            observations.append(f"低位置反馈、大手速偏置的 G11 中，三者误差接近，分别为 "
                                f"{hard[MODELS[0]]:.2f}、{hard[MODELS[1]]:.2f}、{hard[BAYES]:.2f} cm。")
        else:
            late = table[table.group.eq("strong") & table.window.eq("20_to_30s")].iloc[0]
            observations.append(f"强协作组最后 10 s 的排序与全程不同，贝叶斯为 {late[BAYES]:.2f} cm，"
                                f"新 GRU 为 {late[MODELS[0]]:.2f} cm，新 Transformer 为 {late[MODELS[1]]:.2f} cm。")
        for group in (*groups, "macro"):
            values = full.loc[group, [*METHODS, *(m + "_minus_bayes_cm" for m in MODELS)]]
            label = "各组等权" if group == "macro" else groups[group]
            rows.append(f"| {labels[dataset]} | {label} | " + " | ".join(
                f"{v:.2f}" if i < 3 else f"{v:+.2f}" for i, v in enumerate(values)) + " |")
        figures.append(f"![{labels[dataset]} 仿真测试集]({dataset}/median_mae_over_time.png)")
    intro = []
    for dataset in DATASETS:
        m = macro[dataset]
        intro.append(f"{labels[dataset]} 测试集上，新 GRU、新 Transformer 和连续贝叶斯的各组等权全程 MAE "
                     f"分别为 {m[MODELS[0]]:.2f}、{m[MODELS[1]]:.2f}、{m[BAYES]:.2f} cm。")
    sections = ["# 新训练的两个 FMPE 与连续贝叶斯在两套仿真测试集上的比较", "".join(intro), "".join(observations),
                "两个神经网络均使用 feedback_startup 训练的 2026、2027、2028 三个种子的冻结权重与训练归一化。"
                "在每条轨迹的同一时刻，先取每个种子的后验中位数与真目标的绝对误差，再对三个误差等权平均。"
                "曲线给出各时刻跨轨迹的均值，阴影为均值 ±1 个跨轨迹样本标准差，显示下界截于零。"
                "时间网格为 0.2–30 s，每 0.2 s 一个读出，包含末帧。两种 FMPE 均使用 128 个分位点、16 步 Heun。",
                "新测试集沿用正式划分并剔除早停，12 组共 2,048 条完整轨迹。直接复用新模型的正式预测。"
                "连续贝叶斯使用参考图同一套 simulation_02/formal_001 仿真标定的 response 参数，"
                "响应时间 0.3 s、零延迟、噪声尺度约 0.01648 m/s。在新测试轨迹上从起点以 60 Hz 累积观测，"
                "按相同物理帧求后验中位数。该测试集与两个 FMPE 的训练数据来自同一采集设计。",
                "原 _03 测试集使用参考图的弱、中、强协作三组各 200 条轨迹。新 FMPE 直接跨人模型回放，"
                "连续贝叶斯复用参考比较归档的 90,000 个逐轨迹中位数，并逐组核对原图的均值、方差和标准差。"
                "两张图使用相同的三种冻结估计器。_03 使用级联 PID，feedback_startup 使用带启动渐入的状态反馈。",
                *figures, "## 全程后验中位数 MAE",
                "| 测试集 | 分组 | 新 GRU（cm） | 新 Transformer（cm） | 连续贝叶斯（cm） | GRU 减贝叶斯（cm） | Transformer 减贝叶斯（cm） |\n"
                "|---|---|---:|---:|---:|---:|---:|\n" + "\n".join(rows),
                "各组等权行先在每个组内对轨迹和时间平均，再等权平均各组。负差值表示对应新模型的 MAE 较小。"
                "G03–G12 每对的奇数组为低位置反馈增益，偶数组为中高增益。五对手速偏置幅度依次为 "
                "0、(0, 0.10]、(0.10, 0.40]、(0.40, 1.20]、(1.20, 2.00] cm/s。",
                "两套结果目录均含 PDF、逐时刻均值与方差表 pointwise_mae.csv、分时窗表 window_mae_cm.csv "
                "和逐轨迹配对的中位数与绝对误差 paired_test_readouts.csv.gz。文件及输入校验和见 receipt.json。",
                "从仓库根目录在 isaac-sim 环境中运行以下命令可复现。",
                "```bash\nOPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m "
                "offline_sbi_with_flow_matching.feedback_fmpe.compare_simulation --device cuda --workers 8\n```"]
    write_text(root / "README.md", "\n\n".join(sections) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=RUN_ID)
    parser.add_argument("--benchmark-only", action="store_true", help="Time the MAE profile on validation trials")
    parser.add_argument("--dataset", choices=DATASETS, help="Default: both held-out simulation sets")
    parser.add_argument("--device", default="cuda", help="Device for cross-dataset FMPE replay")
    parser.add_argument("--workers", type=int, default=8, help="CPU workers for Bayesian replay")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    run = run_directory(args.run_id)
    training = FeedbackPrepared.open(run)
    if training.profile == "mae150":
        from . import mae_replay
        if args.benchmark_only:
            print(json.dumps(mae_replay.benchmark(run, training, args.workers), indent=2))
        else:
            for dataset in (args.dataset,) if args.dataset else DATASETS:
                print(mae_replay.compare(run, training, dataset, args.workers, torch.device(args.device)))
        return
    if args.benchmark_only:
        parser.error("--benchmark-only requires the mae150 profile")
    roster = frozen_roster(run, training)
    for dataset in (args.dataset,) if args.dataset else DATASETS:
        print(compare(run, training, roster, dataset, args.workers, torch.device(args.device)), flush=True)
    root = run / "simulation_comparison"
    if all((root / domain / "receipt.json").is_file() for domain in DATASETS):
        write_summary(root)


if __name__ == "__main__":
    main()
