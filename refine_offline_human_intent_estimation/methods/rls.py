"""Shared vectorized features and ridge RLS."""
from __future__ import annotations
import numpy as np
from ..data import ObservableStep
from .base import Estimator, RawEstimate, steps

class Features:
    """A single feature implementation is shared by scale fitting and inference."""
    def __init__(self, name: str, batch_size: int, dt: float, reference: float,
                 increment_seconds: float = 0.1):
        if name not in ("static_rls", "increment_rls"):
            raise ValueError(name)
        self.name, self.dt, self.reference = name, dt, reference
        self.dimension = 3 if name == "static_rls" else 5
        self.q = steps(increment_seconds, dt)
        self.count = np.zeros(batch_size, dtype=np.int64)
        self.history = np.zeros((self.q + 2, batch_size, 3))  # x, theta, h
        self.sum_x = np.zeros(batch_size)
        self.cursor = np.zeros(batch_size, dtype=np.int64)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.count[ids] = 0
        self.cursor[ids] = 0
        self.history[:, ids] = 0
        self.sum_x[ids] = 0

    def update(self, sample: ObservableStep) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = sample.pb - self.reference
        if self.name == "static_rls":
            return np.column_stack((x, sample.vb, np.ones_like(x))), sample.human_velocity, sample.active
        ids = np.arange(len(x))
        old = self.history[(self.cursor - self.q) % len(self.history), ids]
        prev = self.history[(self.cursor - 1) % len(self.history), ids]
        old_prev = self.history[(self.cursor - self.q - 1) % len(self.history), ids]
        self.sum_x += np.where(sample.active, x - old[:, 0], 0)
        phi = np.column_stack((
            x - old[:, 0], self.dt * self.sum_x,
            ((x - prev[:, 0]) - (old[:, 0] - old_prev[:, 0])) / self.dt,
            -(sample.theta - old[:, 1]), np.full(len(x), self.q * self.dt),
        ))
        response = sample.human_velocity - old[:, 2]
        available = sample.active & (self.count >= self.q + 1)
        active_ids = ids[sample.active]
        self.history[self.cursor[active_ids], active_ids] = np.column_stack((x, sample.theta, sample.human_velocity))[active_ids]
        self.cursor[active_ids] = (self.cursor[active_ids] + 1) % len(self.history)
        self.count += sample.active
        return phi, response, available


class RidgeRLS:
    """Recursive solution of sum squared errors + alpha * ||beta||² (lambda=1)."""
    def __init__(self, batch_size: int, dimension: int, alpha: float):
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("Ridge alpha must be positive and finite")
        self.alpha, self.dimension = alpha, dimension
        self.beta = np.zeros((batch_size, dimension), dtype=np.float64)
        self.P = np.zeros((batch_size, dimension, dimension), dtype=np.float64)
        self.gram = np.zeros_like(self.P)
        self.count = np.zeros(batch_size, dtype=np.int64)
        self.reset()

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.beta[ids] = 0
        self.P[ids] = np.eye(self.dimension) / self.alpha
        self.gram[ids] = 0
        self.count[ids] = 0

    def update(self, phi: np.ndarray, y: np.ndarray, available: np.ndarray) -> np.ndarray:
        x = np.where(available[:, None], phi, 0)
        error = np.where(available, y - np.einsum("bi,bi->b", x, self.beta), 0)
        px = np.einsum("bij,bj->bi", self.P, x)
        denominator = 1 + np.einsum("bi,bi->b", x, px)
        if np.any(denominator <= 0) or not np.isfinite(denominator).all():
            raise FloatingPointError("RLS covariance lost positive definiteness")
        gain = px / denominator[:, None]
        self.beta += gain * error[:, None]
        self.P -= np.einsum("bi,bj->bij", gain, px)
        self.P = 0.5 * (self.P + self.P.transpose(0, 2, 1))
        self.gram += np.einsum("bi,bj->bij", x, x)
        self.count += available
        return np.where(available, error, np.nan)

    def identifiability(self) -> tuple[np.ndarray, np.ndarray]:
        eigenvalues = np.linalg.eigvalsh(self.gram)
        tolerance = np.finfo(float).eps * self.dimension * np.maximum(eigenvalues[:, -1], 0)
        rank = (eigenvalues > tolerance[:, None]).sum(axis=1)
        condition = np.full(len(rank), np.inf)
        full = rank == self.dimension
        condition[full] = eigenvalues[full, -1] / eigenvalues[full, 0]
        return rank, condition


class ModelEstimator(Estimator):
    def __init__(self, name: str, batch_size: int, dt: float, spec: dict,
                 reference: float = 0.35, denominator_tolerance: float = 1e-6):
        self.features = Features(name, batch_size, dt, reference, spec.get("increment_seconds", 0.1))
        self.rls = RidgeRLS(batch_size, self.features.dimension, spec["alpha"])
        self.sx = np.asarray(spec["feature_scale"], dtype=np.float64)
        self.sy = float(spec["response_scale"])
        if (self.sx.shape != (self.features.dimension,) or not np.isfinite(self.sx).all()
                or np.any(self.sx <= 0) or not np.isfinite(self.sy) or self.sy <= 0):
            raise ValueError("Invalid frozen normalization scales")
        self.reference, self.tolerance = reference, denominator_tolerance
        self.denominator_index = 0 if name == "static_rls" else 1

    def reset(self, env_ids=None):
        self.features.reset(env_ids)
        self.rls.reset(env_ids)

    def update(self, sample: ObservableStep) -> RawEstimate:
        phi, y, available = self.features.update(sample)
        residual = self.rls.update(phi / self.sx, y / self.sy, available) * self.sy
        coefficients = self.rls.beta * self.sy / self.sx
        denominator = self.rls.beta[:, self.denominator_index].copy()
        physical_denominator = coefficients[:, self.denominator_index]
        raw = np.full(len(y), np.nan)
        np.divide(coefficients[:, -1], physical_denominator, out=raw, where=physical_denominator != 0)
        raw = self.reference - raw
        reason = np.zeros(len(y), dtype=np.uint8)
        reason[self.rls.count < self.features.dimension] |= 1
        reason[np.abs(denominator) < self.tolerance] |= 2
        reason[~np.isfinite(raw)] |= 4
        return RawEstimate(raw, reason, coefficients.copy(), denominator, residual)


def protect(raw: RawEstimate, fallback: np.ndarray, bounds: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Only numerical invalidity triggers fallback; finite outliers are clipped."""
    value = np.where(raw.reason == 0, raw.value, fallback)
    if not np.isfinite(value).all():
        raise FloatingPointError("Nonfinite protected output")
    clipped = (value < bounds[0]) | (value > bounds[1])
    return np.clip(value, *bounds), clipped
