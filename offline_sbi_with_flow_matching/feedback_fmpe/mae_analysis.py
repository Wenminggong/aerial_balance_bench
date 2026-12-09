"""Matched physical readouts, trial-first metrics and clustered A/B/C contrasts."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from refine_offline_human_intent_estimation.data.core import sha256
from ..compare_real_median_mae import read_trial_errors
from ..datasets import Prepared
from ..median_mae import BAYES, aggregate
from ..metrics import trial_metrics
from ..protocol import BOOTSTRAP_SEED, GOAL_MAX, MODELS, SOURCE_RUN, TRAIN_SEEDS, Protocol, run_directory
from .compare_simulation import ID, PHYSICAL, aligned, readout_table
from .data import RUN_ID, FeedbackPrepared
from .mae_replay import POSTERIOR, Weight


METRICS = ["mae", "crps", "rmse", "coverage50", "width50", "coverage90", "width90"]
DATASETS = ("feedback_startup", "simulation_03", "real")


def training_table(run: Path, roster: list[Weight], manifest: dict) -> pd.DataFrame:
    path = run / "evaluation/reference_validation/scores.json"
    if sha256(path) != manifest["reference_validation_sha256"]:
        raise ValueError("Historical validation scores have changed")
    reference = json.loads(path.read_text())
    rows = []
    for w in roster:
        folder = w.path.parent
        info = json.loads((folder / "training.json").read_text())
        hist = pd.read_csv(folder / "history.csv", float_precision="round_trip").set_index("epoch")
        if w.protocol == "A":
            row = hist.loc[w.epoch]
            scores = reference[f"{w.seed}/{w.model}"]
            mae = scores["mae"]
            np.testing.assert_allclose(scores["crps"], info["validation_crps_m"], atol=2e-6, rtol=0)
        else:
            info = info["control_100"] if w.protocol == "B" else info
            hist = hist.loc[:info["epochs"]]
            if hist.validation_macro_median_mae_m.idxmin() != w.epoch:
                raise ValueError(f"{w.path}: checkpoint is not the earliest strict MAE minimum")
            row = hist.loc[w.epoch]
            mae = row.validation_macro_median_mae_m
            np.testing.assert_allclose(mae, info["validation_median_mae_m"], atol=1e-14, rtol=0)
        np.testing.assert_allclose(row.validation_macro_crps_m, info["validation_crps_m"], atol=1e-14, rtol=0)
        old = run_directory(RUN_ID) / "seeds" / str(w.seed) / "models" / w.model / "history.csv"
        historical = pd.read_csv(old, float_precision="round_trip").set_index("epoch")
        shared = hist.index.intersection(historical.index)
        common = hist.loc[shared] - historical.loc[shared]
        rows.append({"protocol": w.protocol, "model": w.model, "seed": w.seed, "best_epoch": w.epoch,
                     "epochs": len(hist), "optimizer_updates": hist.total_updates.iloc[-1],
                     "validation_mae_cm": 100*mae, "validation_crps_cm": 100*row.validation_macro_crps_m,
                     "reason": "patience" if len(hist)-w.epoch >= w.cfg.patience else "epoch_limit",
                     "training_validation_seconds": (hist.training_seconds + hist.validation_seconds).sum(),
                     "shared_epochs_with_A": len(shared),
                     "max_common_train_loss_difference": common.training_loss.abs().max(),
                     "max_common_crps_difference_cm": 100*common.validation_macro_crps_m.abs().max(),
                     "checkpoint_sha256": w.digest, "state_dict_sha256": w.state_digest})
    return pd.DataFrame(rows).sort_values(["protocol", "model", "seed"])


def read_posterior(run: Path, entry: dict, dataset: str, expected: pd.DataFrame, is_bayes: bool) -> pd.DataFrame:
    path = run / entry["path"]
    if sha256(path) != entry["predictions_sha256"]:
        raise ValueError(f"Posterior checksum mismatch in {path}")
    columns = [*ID, *PHYSICAL, *POSTERIOR]
    table = pd.read_csv(path, usecols=columns if is_bayes else [*columns, "domain", "on_grid"],
                        float_precision="round_trip")
    if not is_bayes:
        required = "real" if dataset == "real" else "simulation"
        table = table[table.domain.eq(required) & table.on_grid.eq(1)]
    table = aligned(expected, table)[POSTERIOR]
    quantiles = table[POSTERIOR[:-1]].to_numpy()
    if (not np.isfinite(table.to_numpy()).all() or quantiles.min() < 0 or quantiles.max() > GOAL_MAX+1e-7
            or np.any(np.diff(quantiles, axis=1) < 0) or table.crps.min() < -1e-7):
        raise ValueError(f"Invalid posterior statistics in {path}")
    return expected.join(table).reset_index()


def dataset_scores(run: Path, dataset: str, data: FeedbackPrepared, roster: list[Weight], manifest: dict
                   ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    old = run_directory(RUN_ID)
    if dataset == "real":
        historical, seeds = read_trial_errors()
        if tuple(seeds) != TRAIN_SEEDS:
            raise ValueError("Incomplete historical real baseline")
        expected = historical.set_index(ID, verify_integrity=True)[PHYSICAL]
    else:
        source = data if dataset == "feedback_startup" else Prepared.open(run_directory(SOURCE_RUN))
        expected, _ = readout_table(source.trials("test"))
        archive = old / "simulation_comparison" / dataset / "paired_test_readouts.csv.gz"
        historical = aligned(expected, pd.read_csv(archive, float_precision="round_trip"))
    cells = manifest["cells"]
    if (manifest["experiment"] != sha256(run / "experiment.json") or len(cells) != len(roster) or
            {(c["protocol"], c["model"], c["seed"], c["checkpoint_sha256"], c["state_dict_sha256"]) for c in cells}
            != {(w.protocol, w.model, w.seed, w.digest, w.state_digest) for w in roster}):
        raise ValueError(f"Incomplete or stale {dataset} comparison roster")
    paired = expected.reset_index()
    tables, cached = [], {}
    baseline = {"protocol": "Bayes", "model": BAYES, "seed": 0, **manifest["bayes"]}
    for c in [*cells, baseline]:
        cache_key = c["predictions_sha256"]
        is_bayes = c["protocol"] == "Bayes"
        if cache_key not in cached:
            frames = read_posterior(run, c, dataset, expected, is_bayes)
            trials = trial_metrics(frames.assign(model=c["model"], domain=dataset), METRICS)
            error = 100*np.abs(frames["median"].to_numpy()-frames.goal_m.to_numpy())
            cached[cache_key] = trials, error
            if dataset != "real" and (is_bayes or c["protocol"] == "A"):
                column = "bayes_median_m" if is_bayes else f"{c['model']}_median_m_seed{c['seed']}"
                np.testing.assert_allclose(frames["median"], historical[column], rtol=0, atol=2e-6)
            if dataset == "real" and is_bayes:
                np.testing.assert_allclose(error, historical[BAYES], rtol=0, atol=1e-8)
        trials, error = cached[cache_key]
        tables.append(trials.assign(protocol=c["protocol"], seed=c["seed"]))
        key = BAYES if is_bayes else f"{c['protocol']}/{c['model']}"
        if key not in paired:
            paired[key] = 0.
        paired[key] += error if is_bayes else error / len(TRAIN_SEEDS)
    methods = tuple([f"{p}/{m}" for p in ("A", "B", "C") for m in MODELS] + [BAYES])
    return pd.concat(tables, ignore_index=True), aggregate(paired, methods), paired


def summaries(episodes: pd.DataFrame):
    dims = ["domain", "protocol", "model", "seed", "window"]
    groups = episodes.groupby([*dims, "group"])[METRICS]
    local = groups.mean().join(groups.size().rename("n_trials")).reset_index()
    macro = local.groupby(dims)
    overall = macro[METRICS].mean().join(macro.n_trials.sum()).reset_index().assign(group="macro")
    by_seed = pd.concat([local, overall], ignore_index=True)
    grouped = by_seed.groupby([k for k in dims if k != "seed"] + ["group"])
    summary = grouped[METRICS].mean().join(grouped[METRICS].std().add_suffix("_seed_sd"))
    return by_seed, summary.join(grouped.n_trials.first()).reset_index()


def verify_references(summary: pd.DataFrame) -> pd.DataFrame:
    """Check published A and Bayesian MAE in cm for every group and time window."""
    old = run_directory(RUN_ID)
    index = ["group", "window"]
    result = []
    for domain in DATASETS:
        prior = (old / "real_comparison" if domain == "real" else old / "simulation_comparison" / domain)
        historical = pd.read_csv(prior / "window_mae_cm.csv").set_index(index).sort_index()
        original = pd.read_csv(old / "analysis/summary.csv") if domain == "real" else None
        for model in (*MODELS, BAYES):
            p = "Bayes" if model == BAYES else "A"
            matching = summary[summary.domain.eq(domain) & summary.protocol.eq(p) & summary.model.eq(model)]
            actual = 100*matching.set_index(index).mae.sort_index()
            if domain == "real" and model != BAYES:
                ref = original[original.domain.eq(domain) & original.model.eq(model)]
                expected = 100*ref.set_index(index).mae.sort_index()
            else:
                expected = historical[model]
            pd.testing.assert_index_equal(expected.index, actual.index)
            np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=0)
            result.append({"domain": domain, "method": model, "n_groups_windows": len(expected),
                           "max_abs_difference_cm": (actual-expected).abs().max()})
    return pd.DataFrame(result)


def paired_contrasts(episodes: pd.DataFrame, data: FeedbackPrepared, n_draws: int = 2000) -> pd.DataFrame:
    """Pair methods within trials and resample the independent collection units."""
    cols = ["domain", "window", "group", "id", "goal_m"]
    means = episodes.groupby([*cols, "protocol", "model"])[["mae", "crps"]].mean()
    wide = means.unstack(["protocol", "model"])
    if wide.isna().any().any():
        raise ValueError("Paired contrasts require all three seeds and protocols on each trial")
    contrasts, labels = [], []
    for m in MODELS:
        for p, ref in (("B", "A"), ("C", "B"), ("C", "A"), ("C", "Bayes")):
            for metric in ("mae", "crps"):
                ref_model = BAYES if ref == "Bayes" else m
                contrasts.append(100*(wide[metric, p, m]-wide[metric, ref, ref_model]))
                labels.append((m, f"{p}-{ref}", metric))
    delta = pd.concat(contrasts, axis=1)
    delta.columns = range(len(labels))
    base = data.rows.set_index(["group", "env_id"]).base_id
    result = []
    def append(domain, window, group, point, boot, count):
        bounds = np.quantile(boot, [.025, .975], axis=0)
        result.extend(dict(domain=domain, window=window, group=group, model=m, contrast=c, metric=k,
                           delta_cm=point[j], ci_low_cm=bounds[0, j], ci_high_cm=bounds[1, j], n_trials=count)
                      for j, (m, c, k) in enumerate(labels))
    for (domain, window), block in delta.groupby(level=["domain", "window"]):
        means, boots, matched_ids = [], [], None
        for i, (group, rows) in enumerate(block.groupby(level="group")):
            ids = rows.index.get_level_values("id").to_numpy()
            if domain == "simulation_03":
                if matched_ids is not None:
                    np.testing.assert_array_equal(ids, matched_ids)
                matched_ids = ids
            family = (base.loc[[(group, v) for v in ids]].to_numpy() if domain == "feedback_startup" else ids)
            clusters = rows.set_axis(family).groupby(level=0, sort=True)
            sums, sizes = clusters.sum().to_numpy(), clusters.size().to_numpy()
            # Match the archived draws for paired PID IDs and the two real operators.
            stream = [BOOTSTRAP_SEED, 0 if domain == "simulation_03" else 1 + i]
            if domain == "feedback_startup":
                stream = [BOOTSTRAP_SEED, 3, i]
            rng = np.random.default_rng(stream)
            index = rng.integers(len(sizes), size=(n_draws, len(sizes)))
            boot = sums[index].sum(axis=1) / sizes[index].sum(axis=1)[:, None]
            point = rows.mean().to_numpy()
            append(domain, window, group, point, boot, len(rows))
            means.append(point)
            boots.append(boot)
        append(domain, window, "macro", np.mean(means, axis=0), np.mean(boots, axis=0), len(block))
    return pd.DataFrame(result)
