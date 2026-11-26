"""Batched stability gate and disjoint, fresh response windows."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class FeedbackConfig:
    stable_seconds: float = .5
    collect_seconds: float = .5
    answer_threshold: float = .002
    tracking_error: float = .005
    position_range: float = .005
    max_ball_speed: float = .02
    max_angle: float = math.radians(2)
    max_angular_speed: float = .1
    timeout_seconds: float = 10.

    def __post_init__(self):
        if any(not np.isfinite(v) or v <= 0 for v in vars(self).values()):
            raise ValueError("Feedback thresholds must be positive and finite")
        if self.stable_seconds + self.collect_seconds > self.timeout_seconds:
            raise ValueError("Feedback windows exceed visit deadline")


class FeedbackCollector:
    """Rows contain pb,vb,theta,omega,h; validity includes the action's solver status.

    Stable frames occupy a rolling window. The collection begins on the next
    physical transition. A bad collection is entirely discarded.
    """

    def __init__(self, num_envs: int, dt: float, cfg: FeedbackConfig):
        self.cfg, self.dt = cfg, float(dt)
        self.ns = max(1, int(math.ceil(cfg.stable_seconds / dt - 1e-10)))
        self.nc = max(1, int(math.ceil(cfg.collect_seconds / dt - 1e-10)))
        self.stable_p = np.full((num_envs, self.ns), np.nan)
        self.stable_n = np.zeros(num_envs, dtype=int)
        self.collecting = np.zeros(num_envs, dtype=bool)
        self.count = np.zeros(num_envs, dtype=int)
        self.sum_p = np.zeros(num_envs)
        self.sum_h = np.zeros(num_envs)
        self.min_p = np.full(num_envs, np.inf)
        self.max_p = np.full(num_envs, -np.inf)

    def reset(self, ids):
        self.stable_p[ids] = np.nan
        self.stable_n[ids] = self.count[ids] = 0
        self.collecting[ids] = False
        self.sum_p[ids] = self.sum_h[ids] = 0
        self.min_p[ids], self.max_p[ids] = np.inf, -np.inf

    def gate(self, samples, target, valid):
        c = self.cfg
        return (valid & np.isfinite(samples).all(axis=1)
                & (np.abs(samples[:, 0] - target) <= c.tracking_error)
                & (np.abs(samples[:, 1]) <= c.max_ball_speed)
                & (np.abs(samples[:, 2]) <= c.max_angle)
                & (np.abs(samples[:, 3]) <= c.max_angular_speed))

    def observe(self, samples: np.ndarray, target: np.ndarray, valid: np.ndarray,
                active: np.ndarray) -> dict:
        good = self.gate(samples, target, valid)
        was_collecting = self.collecting.copy()
        bad = active & ~good
        invalidated = bad & was_collecting
        self.reset(np.flatnonzero(bad))
        collect = active & good & was_collecting
        ids = np.flatnonzero(collect)
        self.count[ids] += 1
        self.sum_p[ids] += samples[ids, 0]
        self.sum_h[ids] += samples[ids, 4]
        self.min_p[ids] = np.minimum(self.min_p[ids], samples[ids, 0])
        self.max_p[ids] = np.maximum(self.max_p[ids], samples[ids, 0])
        range_bad = collect & (self.max_p - self.min_p > self.cfg.position_range)
        invalidated |= range_bad
        self.reset(np.flatnonzero(range_bad))
        waiting = active & good & ~was_collecting
        ids = np.flatnonzero(waiting)
        self.stable_p[ids, self.stable_n[ids] % self.ns] = samples[ids, 0]
        self.stable_n[ids] += 1
        ready = waiting & (self.stable_n >= self.ns)
        ids = np.flatnonzero(ready)
        ready[ids] &= np.ptp(self.stable_p[ids], axis=1) <= self.cfg.position_range
        self.collecting[ready] = True
        complete = active & self.collecting & (self.count == self.nc)
        mean_p = np.full(len(samples), np.nan)
        mean_h = np.full(len(samples), np.nan)
        mean_p[complete] = self.sum_p[complete] / self.nc
        mean_h[complete] = self.sum_h[complete] / self.nc
        answer = np.zeros(len(samples), dtype=int)
        answer[complete & (mean_h < -self.cfg.answer_threshold)] = 1
        answer[complete & (mean_h > self.cfg.answer_threshold)] = -1
        self.reset(np.flatnonzero(complete))
        return {"complete": complete, "stable_ready": ready, "invalidated": invalidated,
                "position": mean_p, "human_velocity": mean_h, "answer": answer}
