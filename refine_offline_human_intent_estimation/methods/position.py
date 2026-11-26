"""Causal position measurement baselines."""
from __future__ import annotations
import numpy as np
from ..data import ObservableStep
from .base import Estimator, RawEstimate, steps

class RollingMean:
    def __init__(self, size: int, batch_size: int):
        self.buffer = np.zeros((size, batch_size), dtype=np.float64)
        self.total = np.zeros(batch_size)
        self.count = np.zeros(batch_size, dtype=np.int64)
        self.cursor = np.zeros(batch_size, dtype=np.int64)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.buffer[:, ids] = 0
        self.total[ids] = 0
        self.count[ids] = 0
        self.cursor[ids] = 0

    def update(self, values: np.ndarray, active: np.ndarray) -> np.ndarray:
        ids = np.flatnonzero(active)
        self.total[ids] += values[ids]-self.buffer[self.cursor[ids], ids]
        self.buffer[self.cursor[ids], ids] = values[ids]
        self.count[ids] += 1
        self.cursor[ids] = (self.cursor[ids]+1) % len(self.buffer)
        return self.total / np.maximum(1, np.minimum(self.count, len(self.buffer)))


class CurrentPosition(Estimator):
    def reset(self, env_ids=None):
        pass

    def update(self, sample: ObservableStep) -> RawEstimate:
        return RawEstimate(sample.pb_after.copy(), np.zeros(len(sample.pb), dtype=np.uint8))


class WindowPosition(Estimator):
    def __init__(self, batch_size: int, dt: float, seconds: float):
        self.window = RollingMean(steps(seconds, dt), batch_size)

    def reset(self, env_ids=None):
        self.window.reset(env_ids)

    def update(self, sample: ObservableStep) -> RawEstimate:
        return RawEstimate(self.window.update(sample.pb_after, sample.active),
                           np.zeros(len(sample.pb), dtype=np.uint8))


