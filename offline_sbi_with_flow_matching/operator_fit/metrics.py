"""Scores, endpoint action descriptors and paired real-trial summaries."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..protocol import DT, REAL_GROUPS
from .data import GOALS, Record


def errors(time: np.ndarray, observed: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    error = predicted - observed
    return {
        f"{label}_rmse": float(np.sqrt(np.mean(error[mask] ** 2)))
        for label, mask in (("full", np.ones(len(time), bool)), ("early", time <= 5.0), ("late", time > 20.0))
    }


def action_shape(r: Record, velocity: np.ndarray) -> dict:
    early = r.time <= 5.0
    v, t = velocity[early], r.time[early]
    active = np.convolve((np.abs(v) > 0.02).astype(int), np.ones(6, int), mode="valid")
    events = np.flatnonzero(active == 6)
    quiet = np.abs(v) < 0.01
    edges = np.diff(np.r_[False, quiet, False].astype(int))
    lengths = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    signs = np.sign(v[np.abs(v) >= 0.02])
    first = t <= 1.0
    dt = np.diff(t, prepend=r.init_time)
    displacement = np.sum(v[first] * dt[first])
    return dict(
        onset_s=float(t[events[0]]) if len(events) else 5.0,
        censored=int(not len(events)),
        quiet=float(quiet.mean()),
        sustained_quiet=float(lengths[lengths >= round(0.25 / DT)].sum() / len(v)),
        reversals=int(np.count_nonzero(np.diff(signs))),
        displacement_m=float(displacement),
        directed_first_m=float(np.sign(r.initial_pb - r.goal) * displacement),
    )


def balanced(frame: pd.DataFrame, cols: list[str], keys: list[str]) -> pd.DataFrame:
    goal = frame.groupby([*keys, "group", "goal"], as_index=False)[cols].mean()
    person = goal.groupby([*keys, "group"], as_index=False)[cols].mean()
    macro = person.groupby(keys, as_index=False)[cols].mean().assign(group="macro")
    return pd.concat((person, macro), ignore_index=True)


def paired_stats(frame: pd.DataFrame, value: str, reference: str, draws: int = 5000) -> dict:
    """Stratified whole-trial percentile interval. Both columns must be paired row-wise."""
    rng = np.random.default_rng(2026)
    samples, centers = {}, {}
    for group in REAL_GROUPS:
        boot, point = [], []
        for goal in GOALS:
            part = frame[(frame.group == group) & (frame.goal == goal)].sort_values("trial")
            if part.empty or part.trial.duplicated().any():
                raise ValueError("Incomplete or duplicate paired trials")
            delta = (part[value] - part[reference]).to_numpy()
            boot.append(delta[rng.integers(len(delta), size=(draws, len(delta)))].mean(axis=1))
            point.append(delta.mean())
        samples[group], centers[group] = np.mean(boot, axis=0), np.mean(point)
    samples["macro"] = np.mean(list(samples.values()), axis=0)
    centers["macro"] = np.mean(list(centers.values()))
    return {g: (centers[g], *np.quantile(v, [0.025, 0.975])) for g, v in samples.items()}
