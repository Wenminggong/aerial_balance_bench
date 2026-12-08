"""Per-trial sufficient statistics and participant-only nested parameter selection."""

from __future__ import annotations

from dataclasses import asdict
import math
from typing import Iterator

import numpy as np
from scipy.signal import lfilter

from ..protocol import DT
from .data import GOALS, Record, goal_weights, operator_goals
from .models import (
    DELAY_FRAMES,
    MODES,
    RIDGES,
    SCALES,
    STARTUP,
    TIME_CONSTANTS,
    TIMINGS,
    Gains,
    Timing,
    feedback_inputs,
    gain_bank,
    pid_commands,
    ramp,
    timing_response,
)


def weighted(values: np.ndarray, ids: np.ndarray, weights: np.ndarray) -> np.ndarray:
    # Each input term belongs to the indicated training split, including its outcome.
    result = weights[0] * values[ids[0]]
    for i, weight in zip(ids[1:], weights[1:]):
        result += weight * values[i]
    return result


class FeedbackBank:
    """For each timing, store the normal equations for the four linear coefficients."""

    def __init__(self, records: list[Record], mode: str, timings=TIMINGS, ridges=RIDGES):
        self.core, self.mode, self.timings, self.ridges = "feedback", mode, timings, ridges
        self.goals = operator_goals(records)
        shape = (len(records), len(timings))
        self.gram = np.empty((*shape, 4, 4))
        self.xy = np.empty((*shape, 4, 2))
        self.yy = np.empty((*shape, 2))
        for i, r in enumerate(records):
            u = feedback_inputs(r, r.goal if mode == "goal" else 0.35)
            for j, t in enumerate(timings):
                x, init = timing_response(u, t)
                y = r.velocity - init[:, None] * r.initial
                self.gram[i, j] = (x.T @ x) / len(x)
                self.xy[i, j] = (x.T @ y) / len(x)
                self.yy[i, j] = np.mean(y * y, axis=0)

    def fit(self, ids: np.ndarray) -> np.ndarray:
        weights = goal_weights(self.goals[ids])
        g = weighted(self.gram, ids, weights)
        h = weighted(self.xy, ids, weights)
        penalty = np.asarray(self.ridges)[:, None, None] * np.diag([1.0, 1.0, 1.0, 0.0])
        return np.linalg.solve(
            g[:, None] + penalty, np.broadcast_to(h[:, None], (len(g), len(penalty), 4, 2))
        )

    def mse(self, i: int, beta: np.ndarray) -> np.ndarray:
        square = np.einsum("tpks,tkl,tpls->tps", beta, self.gram[i], beta)
        linear = np.einsum("tpks,tks->tps", beta, self.xy[i])
        return self.yy[i, :, None] - 2 * linear + square

    def config(self, t: int, p: int, s: int, beta: np.ndarray) -> dict:
        values = beta[t, p, :, s] / SCALES
        return dict(
            core=self.core,
            mode=self.mode,
            timing=asdict(self.timings[t]),
            ridge=self.ridges[p],
            **dict(zip(("kp", "kv", "ktheta", "bias"), map(float, values))),
        )


def delay_adjoint(values: np.ndarray, delay: int) -> np.ndarray:
    """Transpose of x[max(k-delay, 0)] applied to columns of values."""
    if not delay:
        return values
    out = np.zeros_like(values)
    out[:-delay] = values[delay:]
    out[0] += values[:delay].sum(axis=0)
    return out


def pid_trial_moments(r: Record, commands: np.ndarray, startups, taus, delays):
    """Exact RMSE(b)^2 = yy - 2*b*xy + b²*xx for every PID candidate and both sensors.

    Filter each ramped command once per time constant. Dot products against the
    transposed delay operator evaluate all delays without refiltering trajectories.
    """
    n = len(r.time)
    if max(delays) >= n:
        raise ValueError("Delay exceeds trial length")
    for startup in startups:
        engagement = ramp(n, startup)
        u = commands * engagement
        first = u[:, 0].copy()
        for tau in taus:
            if tau:
                rho = math.exp(-DT / tau)
                decay = rho ** np.arange(1, n + 1)
                steady, _ = lfilter([1 - rho], [1.0, -rho], u, axis=1, zi=(rho * first)[:, None])
                bias_steady, _ = lfilter([1 - rho], [1.0, -rho], engagement, zi=[rho * engagement[0]])
            else:
                decay = np.zeros(n)
                steady, bias_steady = u, engagement
            y = r.velocity - decay[:, None] * r.initial
            yy = np.sum(y * y, axis=0)
            y_decay, decay_square = y.T @ decay, decay @ decay
            square = np.einsum("ij,ij->i", steady, steady)
            designs, adjoints = [], []
            for d in delays:
                x = bias_steady[np.maximum(np.arange(n) - d, 0)] - decay * engagement[0]
                designs.append(x)
                adjoints.append(delay_adjoint(np.column_stack((x, y, decay)), d))
            dots = (steady @ np.column_stack(adjoints)).reshape(len(first), len(delays), 4)
            for j, (d, x) in enumerate(zip(delays, designs)):
                norm = square
                if d:
                    tail = steady[:, -d:]
                    norm = square - np.einsum("ij,ij->i", tail, tail) + d * first**2
                sx, sy0, sy1, sd = dots[:, j].T
                linear = (x @ y)[None, :] + ((x @ decay) * first - sx)[:, None]
                residual = (
                    yy
                    + (norm + first**2 * decay_square - 2 * first * sd)[:, None]
                    + 2 * first[:, None] * y_decay
                    - 2 * np.column_stack((sy0, sy1))
                )
                yield (x @ x) / n, linear / n, residual / n


class PidBank:
    """Profile the affine velocity bias for each joint PID and timing configuration."""

    def __init__(
        self,
        records: list[Record],
        core: str,
        mode: str,
        gains: list[Gains] | None = None,
        startups=STARTUP,
        taus=TIME_CONSTANTS,
        delays=DELAY_FRAMES,
    ):
        self.core, self.mode = core, mode
        self.gains = gain_bank(core == "bounded_pid") if gains is None else gains
        self.timings = tuple(Timing(a, t, d) for a in startups for t in taus for d in delays)
        self.goals = operator_goals(records)
        shape = (len(records), len(self.timings))
        self.xx = np.empty((*shape, 1, 1))
        self.xy = np.empty((*shape, len(self.gains), 2))
        self.yy = np.empty_like(self.xy)
        for i, r in enumerate(records):
            u = pid_commands(r, r.goal if mode == "goal" else 0.35, self.gains)
            for j, (xx, xy, yy) in enumerate(pid_trial_moments(r, u, startups, taus, delays)):
                self.xx[i, j, 0, 0], self.xy[i, j], self.yy[i, j] = xx, xy, yy

    def fit(self, ids: np.ndarray) -> np.ndarray:
        weights = goal_weights(self.goals[ids])
        return weighted(self.xy, ids, weights) / weighted(self.xx, ids, weights)

    def mse(self, i: int, beta: np.ndarray) -> np.ndarray:
        return self.yy[i] + beta * (self.xx[i] * beta - 2 * self.xy[i])

    def config(self, t: int, p: int, s: int, beta: np.ndarray) -> dict:
        return dict(
            core=self.core,
            mode=self.mode,
            timing=asdict(self.timings[t]),
            gains=asdict(self.gains[p]),
            bias=float(beta[t, p, s]),
        )


def make_banks(records: list[Record]) -> Iterator[FeedbackBank | PidBank]:
    for mode in MODES:
        for core in ("pid", "bounded_pid", "feedback"):
            print(f"Computing {records[0].group} {core} ({mode})", flush=True)
            yield (FeedbackBank(records, mode) if core == "feedback" else PidBank(records, core, mode))


def inner_search(
    bank: FeedbackBank | PidBank, train: list[int] | np.ndarray, *, standard_error: bool
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Fit on other repetitions of this operator; validate one entire trial at a time."""
    ids = np.asarray(train)
    mean = 0.0
    variance = 0.0
    for goal in GOALS:
        members = ids[bank.goals[ids] == goal]
        if len(members) < 2:
            raise ValueError("Each training goal requires at least two repetitions for inner LOTO")
        group_sum = group_ss = 0.0
        for val in members:
            beta = bank.fit(ids[ids != val])
            errors = np.sqrt(np.maximum(0.0, bank.mse(val, beta)))
            group_sum = group_sum + errors
            if standard_error:
                group_ss = group_ss + errors**2
        n = len(members)
        mean = mean + group_sum / (len(GOALS) * n)
        if standard_error:
            variance += np.maximum(0.0, group_ss - group_sum**2 / n) / ((n - 1) * n * len(GOALS) ** 2)
    return mean, np.sqrt(variance) if standard_error else None, bank.fit(ids)


def best_index(loss: np.ndarray, timings, variant: str) -> tuple[int, int]:
    rows = np.flatnonzero([t.accepts(variant) for t in timings])
    t, p = np.unravel_index(np.argmin(loss[rows]), (len(rows), loss.shape[1]))
    return int(rows[t]), int(p)
