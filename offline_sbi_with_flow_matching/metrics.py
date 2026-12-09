"""Episode-first metrics, equal-group summaries and paired trajectory uncertainty."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .protocol import GROUPS, MODELS, REAL_GROUPS
from .scoring import WINDOWS


METRICS = ["crps", "mae", "rmse", "coverage50", "width50", "coverage90", "width90",
           "mass_below_010", "mass_above_060"]
TRIAL_KEYS = ["model", "domain", "group", "id", "goal_m"]


def trial_metrics(frames: pd.DataFrame, metrics: list[str] = METRICS) -> pd.DataFrame:
    error = frames["median"] - frames["goal_m"]
    scored = frames.assign(mae=error.abs(), rmse=error ** 2,
                           coverage50=frames["goal_m"].between(frames["q25"], frames["q75"]),
                           coverage90=frames["goal_m"].between(frames["q05"], frames["q95"]),
                           width50=frames["q75"] - frames["q25"], width90=frames["q95"] - frames["q05"])
    windows = []
    for label, (lo, hi) in WINDOWS.items():
        part = scored[(scored["score_time_s"] > lo + 1e-9) & (scored["score_time_s"] <= hi + 1e-9)]
        grouped = part.groupby(TRIAL_KEYS, sort=True)
        table = grouped[metrics].mean()
        table["rmse"] = np.sqrt(table["rmse"])
        table["n_readouts"] = grouped.size()
        windows.append(table.reset_index().assign(window=label))
    return pd.concat(windows, ignore_index=True)


def summaries(trials: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = ["model", "domain", "window"]
    grouped = trials.groupby([*keys, "group"])
    table = grouped[METRICS].mean()
    table["n_trials"] = grouped.size()
    table = table.reset_index()
    macro = table.groupby(keys)[METRICS].mean()
    macro["n_trials"] = table.groupby(keys)["n_trials"].sum()
    summary = pd.concat([table, macro.reset_index().assign(group="macro")], ignore_index=True)
    real = trials[trials["domain"] == "real"].groupby(["model", "group", "goal_m", "window"])
    goals = real[METRICS].mean()
    goals["n_trials"] = real.size()
    return summary, goals.reset_index()


def paired_differences(trials: pd.DataFrame, n_draws: int, seed: int) -> pd.DataFrame:
    """Transformer minus GRU. Draw complete paired IDs, jointly across simulation strengths."""
    keys = ["domain", "group", "window", "id", "goal_m"]
    first, second = [trials[trials["model"] == name].set_index(keys)[METRICS].sort_index()
                     for name in MODELS]
    if not first.index.is_unique or not first.index.equals(second.index):
        raise ValueError("Methods must have exactly matching trial, target and window keys")
    delta = (second - first).reset_index()
    return paired_trajectory_intervals(delta, METRICS, n_draws, seed)


def paired_trajectory_intervals(delta: pd.DataFrame, columns: list[str], n_draws: int,
                                seed: int) -> pd.DataFrame:
    """Bootstrap complete, paired trial contrasts with equal group weights."""
    rows = []

    def append(domain: str, window: str, group: str, mean: np.ndarray, boot: np.ndarray, n: int):
        bounds = np.quantile(boot, [.025, .975], axis=0)
        for j, metric in enumerate(columns):
            rows.append({"domain": domain, "window": window, "group": group, "metric": metric,
                         "delta": mean[j], "ci_low": bounds[0, j], "ci_high": bounds[1, j],
                         "n_trials": n})

    for (domain, window), part in delta.groupby(["domain", "window"]):
        means, draw_means, ids0 = [], [], None
        groups = GROUPS if domain == "simulation" else REAL_GROUPS
        for i, group in enumerate(groups):
            tab = part[part["group"] == group].sort_values("id")
            ids = tab["id"].to_numpy()
            if not len(ids) or (domain == "simulation" and ids0 is not None and not np.array_equal(ids0, ids)):
                raise ValueError("Missing or unpaired trial IDs in bootstrap")
            ids0 = ids
            # Recreate the same draws across windows/metrics. Real groups draw independently.
            rng = np.random.default_rng([seed, 0 if domain == "simulation" else 1 + i])
            indices = rng.integers(len(ids), size=(n_draws, len(ids)))
            values = tab[columns].to_numpy(dtype=np.float64)
            means.append(values.mean(axis=0))
            draw_means.append(values[indices].mean(axis=1))
            append(domain, window, group, means[-1], draw_means[-1], len(ids))
        append(domain, window, "macro", np.mean(means, axis=0), np.mean(draw_means, axis=0), len(part))
    return pd.DataFrame(rows)
