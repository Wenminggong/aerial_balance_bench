"""Score both frozen architectures, then add the selected one to the archived real comparison."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from refine_offline_human_intent_estimation.data.core import sha256
from ..compare_real_median_mae import OUTPUT as BASELINE_DIR, read_trial_errors
from ..median_mae import BAYES, GRU, aggregate, plot_curves
from ..metrics import METRICS, paired_trajectory_intervals, summaries, trial_metrics
from ..protocol import (BOOTSTRAP_SEED, DT, GOAL_MAX, MODELS, REAL_GROUPS, TRAIN_SEEDS, Protocol,
                        dump_json, publish_directory, write_text)
from ..scoring import STAT_FIELDS, WINDOWS
from ..suite import stage_lock
from .data import BASELINE_SHA, FeedbackPrepared
from .runner import frozen_roster


KEYS = ["group", "id", "score_time_s", "frame", "source_time_s", "goal_m"]
LABELS = {"gru_fmpe": "GRU + FMPE", "transformer_fmpe": "Transformer + FMPE"}
WINDOW_LABELS = {"first_5s": "0–5 s", "5_to_20s": "5–20 s", "20_to_30s": "20 s 后", "full": "全程"}


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, float_precision="round_trip")


def _seal(path: Path, inputs: dict) -> None:
    dump_json(path / "receipt.json", {"inputs": inputs, "files": {
        str(p.relative_to(path)): sha256(p) for p in sorted(path.rglob("*")) if p.is_file()
        and p != path / "receipt.json"}})


def _verify(path: Path, inputs: dict) -> None:
    saved = json.loads((path / "receipt.json").read_text())
    if saved["inputs"] != inputs or any(sha256(path / k) != v for k, v in saved["files"].items()):
        raise ValueError(f"Result inputs or published files changed: {path}")


def regular_frames(frames: pd.DataFrame, data: FeedbackPrepared) -> pd.DataFrame:
    """Check the excluded terminal rows as well as every retained physical grid point."""
    cfg = Protocol()
    if (set(frames.domain) != {"real", "simulation"}
            or frames.duplicated(["domain", "group", "id", "score_time_s"]).any()
            or not np.isfinite(frames[[*STAT_FIELDS, "goal_m", "score_time_s", "source_time_s"]]).all().all()
            or (frames.source_time_s > frames.score_time_s + 1e-9).any()
            or not frames.on_grid.isin((0, 1)).all() or not frames.terminal.isin((0, 1)).all()
            or not frames.groupby(["domain", "group", "id"]).terminal.sum().eq(1).all()
            or (frames.on_grid.eq(0) & frames.terminal.ne(1)).any()):
        raise ValueError("Incomplete grid, repeated readout, future frame, or invalid terminal")
    q = frames[["q05", "q25", "median", "q75", "q95"]].to_numpy()
    if (np.diff(q, axis=1) < 0).any() or q.min() < 0 or q.max() > GOAL_MAX + 1e-7:
        raise ValueError("Posterior quantiles are unordered or outside physical support")
    regular = frames[frames.on_grid.eq(1)]
    for domain, n_times in (("simulation", 150), ("real", 149)):
        part = regular[regular.domain.eq(domain)]
        grid = np.arange(1, n_times + 1) * cfg.score_interval_s
        np.testing.assert_allclose(np.sort(part.score_time_s.unique()), grid, atol=1e-9, rtol=0)
        if not part.groupby(["group", "id"]).size().eq(n_times).all():
            raise ValueError(f"Missing regular readout in {domain}")
    sim = regular[regular.domain.eq("simulation")]
    counts = data.rows.iloc[data.ids["test"]][["group", "env_id", "goal_m"]].rename(columns={"env_id": "id"})
    observed = sim[["group", "id", "goal_m"]].drop_duplicates().sort_values(["group", "id"])
    expected = counts.sort_values(["group", "id"])
    np.testing.assert_array_equal(observed[["group", "id"]], expected[["group", "id"]])
    np.testing.assert_allclose(observed.goal_m, expected.goal_m, atol=1e-7, rtol=0)
    np.testing.assert_array_equal(sim.frame, np.rint(sim.score_time_s / DT).astype(int) - 1)
    np.testing.assert_allclose(sim.source_time_s, (sim.frame + 1) * DT, rtol=0, atol=1e-9)
    real = regular[regular.domain.eq("real")]
    if real.groupby("group").id.nunique().to_dict() != dict(zip(REAL_GROUPS, (12, 9))):
        raise ValueError("Expected 12 and 9 real trials")
    return regular


def select_architecture(errors: pd.DataFrame, validation: dict) -> tuple[str, pd.DataFrame]:
    """Each column already holds seed-mean absolute errors for matched trials and times."""
    point = errors.groupby(["group", "score_time_s"])[list(MODELS)].mean()
    scores = point.groupby("group").mean().loc[list(REAL_GROUPS)].T
    scores["macro_mae_cm"] = scores.mean(axis=1)
    scores["mean_validation_crps_m"] = pd.Series(validation)
    if not np.isfinite(scores.to_numpy()).all():
        raise ValueError("Nonfinite candidate score")
    winner = min(MODELS, key=lambda m: (scores.loc[m, "macro_mae_cm"],
                                        scores.loc[m, "mean_validation_crps_m"], MODELS.index(m)))
    return winner, scores.rename_axis("model").reset_index()


def _analyze(run: Path, out: Path, cells: list[dict], roster: dict, data: FeedbackPrepared) -> None:
    metrics, by_seed, by_goal, models, trials = [], [], [], [], {}
    for cell in cells:
        name, seed = cell["model"], cell["seed"]
        print(f"Scoring {seed}/{name}", flush=True)
        frames = regular_frames(_read(run / cell["path"]), data)
        per_trial = trial_metrics(frames.assign(model=name))
        stats, goals = summaries(per_trial)
        metrics.append(per_trial.assign(seed=seed))
        by_seed.append(stats.assign(seed=seed))
        by_goal.append(goals.assign(seed=seed))
        real = frames[frames.domain.eq("real")]
        series = (100 * (real["median"] - real.goal_m).abs()).set_axis(
            pd.MultiIndex.from_frame(real[KEYS])).sort_index()
        if not series.index.is_unique or (trials and not next(iter(trials.values())).index.equals(series.index)):
            raise ValueError("Candidate seeds/models have different real trial, frame, time or target")
        trials[name, seed] = series
        info = roster[seed, name]
        models.append({k: info[k] for k in ("model", "seed", "best_epoch", "epochs", "optimizer_updates",
                       "validation_crps_m", "parameters", "training_validation_seconds", "checkpoint_sha256")})
    errors = pd.DataFrame({m: pd.concat([trials[m, s] for s in TRAIN_SEEDS], axis=1).mean(axis=1, skipna=False)
                           for m in MODELS}).reset_index()
    training = pd.DataFrame(models)
    winner, selection = select_architecture(errors, training.groupby("model").validation_crps_m.mean().to_dict())
    seed_summary = pd.concat(by_seed, ignore_index=True)
    macro = seed_summary.query("domain == 'real' and group == 'macro' and window == 'full'")
    np.testing.assert_allclose(selection.set_index("model").loc[list(MODELS), "macro_mae_cm"],
                               100 * macro.groupby("model").mae.mean().loc[list(MODELS)], rtol=1e-10)
    training.to_csv(out / "training.csv", index=False)
    errors.to_csv(out / "real_trial_errors_cm.csv.gz", index=False)
    selection.to_csv(out / "architecture_selection.csv", index=False)
    dump_json(out / "selection.json", {"winner": winner, "seed_aggregation": "mean of three absolute errors",
              "real_group_weight": 0.5, "regular_readouts_per_real_trial": 149})
    pd.concat(metrics, ignore_index=True).to_csv(out / "episode_metrics.csv.gz", index=False)
    seed_summary.to_csv(out / "summary_by_seed.csv", index=False)
    dims = ["model", "domain", "group", "window"]
    grouped = seed_summary.groupby(dims)
    mean = grouped[METRICS].mean()
    mean["n_trials"] = grouped.n_trials.first()
    mean.join(grouped[METRICS].std().add_suffix("_seed_sd")).to_csv(out / "summary.csv")
    goals = pd.concat(by_goal, ignore_index=True)
    goals.to_csv(out / "real_goals_by_seed.csv", index=False)
    goal_groups = goals.groupby(["model", "group", "goal_m", "window"])
    goal_groups[METRICS].mean().join(goal_groups.n_trials.first()).to_csv(out / "real_goals.csv")


def compare_real(out: Path, baseline: Path, old: pd.DataFrame, new: pd.DataFrame, winner: str) -> None:
    """Copy the old pointwise CSV verbatim; raw archived errors serve only for pairing and CIs."""
    key = f"feedback_startup/{winner}"
    a = old.set_index(KEYS, verify_integrity=True).sort_index()
    b = new.set_index(KEYS, verify_integrity=True).sort_index()
    if not a.index.equals(b.index):
        raise ValueError("Physical trial, frame, time or goal differs from the old baseline")
    paired = a.join(b[[winner]].rename(columns={winner: key})).reset_index()
    original = _read(baseline)
    numerical = ["n_trials", "mean_abs_error_cm", "sample_variance_cm2", "sample_sd_cm"]
    order = ["group", "method", "score_time_s"]
    old_check = aggregate(paired).sort_values(order)
    original = original.sort_values(order)
    np.testing.assert_array_equal(original[["group", "method"]], old_check[["group", "method"]])
    np.testing.assert_allclose(original[["score_time_s", *numerical]], old_check[["score_time_s", *numerical]],
                               atol=1e-9, rtol=1e-10)
    additional = aggregate(paired, (key,))
    if len(original) != 596 or len(additional) != 298:
        raise ValueError("Unexpected number of pointwise baseline or winner rows")
    target = out / "pointwise_mae.csv"
    target.write_bytes(baseline.read_bytes())
    additional[original.columns].to_csv(target, mode="a", header=False, index=False, float_format="%.12g")
    curves = _read(target)
    styles = {GRU: ("原 GRU + FMPE（_03）", "#1c6595", "-"),
              BAYES: ("连续贝叶斯（response）", "#b35319", "--"),
              key: (f"新 {LABELS[winner]}（feedback_startup）", "#007a57", "-.")}
    plot_curves(curves, {g: g for g in REAL_GROUPS}, out, styles)
    point, differences = [], []
    for window, (lo, hi) in WINDOWS.items():
        selected = paired[(paired.score_time_s > lo + 1e-9) & (paired.score_time_s <= hi + 1e-9)]
        trial = selected.groupby(["group", "id"])[[key, GRU, BAYES]].mean()
        within = curves[(curves.score_time_s > lo + 1e-9) & (curves.score_time_s <= hi + 1e-9)]
        group = within.groupby(["group", "method"]).mean_abs_error_cm.mean().unstack()[[key, GRU, BAYES]]
        group.loc["macro"] = group.mean()
        point.append(group.assign(window=window))
        delta = trial[[GRU, BAYES]].rsub(trial[key], axis=0)
        differences.append(delta.reset_index().assign(domain="real", window=window))
    pd.concat(point).reset_index().to_csv(out / "window_mae_cm.csv", index=False)
    intervals = paired_trajectory_intervals(pd.concat(differences), [GRU, BAYES], Protocol().bootstrap_draws,
                                            BOOTSTRAP_SEED)
    intervals.rename(columns={"metric": "reference", "delta": "new_minus_reference_cm",
                     "ci_low": "ci_low_cm", "ci_high": "ci_high_cm"}).to_csv(out / "paired_deltas_cm.csv", index=False)


def report(run: Path, data: FeedbackPrepared) -> dict:
    if data.profile == "mae150":
        from .mae_report import report as report_mae
        return report_mae(run, data)
    with stage_lock(run, "report"):
        roster = frozen_roster(run, data)
        archive = run / "evaluation/manifest.json"
        meta = json.loads(archive.read_text())
        signature = sha256(run / "experiment.json")
        cells = meta["cells"]
        if (meta["experiment_sha256"] != signature or len(cells) != len(roster)
                or {(c["seed"], c["model"]) for c in cells} != set(roster)):
            raise ValueError("Expected the six frozen replay archives")
        for cell in cells:
            info = roster[cell["seed"], cell["model"]]
            training = run / "seeds" / str(cell["seed"]) / "models" / cell["model"] / "training.json"
            if (cell["experiment_sha256"] != signature or info["checkpoint_sha256"] != cell["checkpoint_sha256"]
                    or sha256(training) != cell["training_sha256"]
                    or sha256(run / cell["path"]) != cell["predictions_sha256"]):
                raise ValueError("Archived predictions do not match frozen weights")
        inputs = {"experiment": signature, "evaluation": sha256(archive)}
        analysis = run / "analysis"
        if not analysis.exists():
            with publish_directory(analysis) as out:
                _analyze(run, out, cells, roster, data)
                _seal(out, inputs)
        _verify(analysis, inputs)
        winner = json.loads((analysis / "selection.json").read_text())["winner"]
        comparison = run / "real_comparison"
        baseline = BASELINE_DIR / "pointwise_mae.csv"
        if sha256(baseline) != BASELINE_SHA:
            raise ValueError("The historical pointwise reference has changed")
        sources = {"analysis": sha256(analysis / "receipt.json"), "baseline_pointwise_sha256": BASELINE_SHA}
        if not comparison.exists():
            with publish_directory(comparison) as out:
                old, seeds = read_trial_errors()
                if tuple(seeds) != TRAIN_SEEDS:
                    raise ValueError("Historical and new training seeds differ")
                compare_real(out, baseline, old, _read(analysis / "real_trial_errors_cm.csv.gz"), winner)
                _seal(out, sources)
        _verify(comparison, sources)
        from .summary import render_report
        write_text(run / "report.md", render_report(run, data, winner))
    return {"winner": winner, "report": str(run / "report.md"), "comparison": str(comparison)}
