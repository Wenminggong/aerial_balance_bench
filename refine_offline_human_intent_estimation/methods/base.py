"""Vectorized causal estimators and a shared ridge-RLS solver."""
from __future__ import annotations

from dataclasses import dataclass
from abc import ABC, abstractmethod

import numpy as np

from ..data import ObservableStep

METHODS = ("current", "window", "static_rls", "increment_rls")
REASONS = {1: "insufficient_history_or_updates", 2: "small_denominator", 4: "nonfinite_ratio"}


def steps(seconds: float, dt: float) -> int:
    if not np.isfinite([seconds, dt]).all() or min(seconds, dt) <= 0:
        raise ValueError("Window and step duration must be positive and finite")
    return max(1, int(np.ceil(seconds / dt - 1e-9)))


@dataclass
class RawEstimate:
    value: np.ndarray
    reason: np.ndarray
    coefficients: np.ndarray | None = None
    denominator: np.ndarray | None = None
    residual: np.ndarray | None = None


class Estimator(ABC):
    @abstractmethod
    def reset(self, env_ids=None):
        pass

    @abstractmethod
    def update(self, sample: ObservableStep) -> RawEstimate:
        pass


