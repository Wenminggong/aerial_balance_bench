"""Causal, episode-local velocity authority schedules and frozen calibration."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

MODES = ("full", "constant", "time", "raw", "raw_time", "calibrated", "calibrated_time")
PRIOR_VARIANCE = .7**2 / 12


@dataclass
class VelocityWeightCfg:
    mode: str = "full"
    alpha_min: float = .3
    c_full: float = 1.0
    constant: float = .5
    ramp_seconds: float = 4.
    smoothing_seconds: float = .75
    calibration_file: str | None = None
    audit: bool = True

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"Unknown velocity weighting mode: {self.mode}")
        for key in ("alpha_min", "c_full", "constant", "ramp_seconds", "smoothing_seconds"):
            v = getattr(self, key)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
                raise ValueError(f"Invalid velocity_weighting.{key}")
        if not 0 <= self.alpha_min <= 1 or not 0 <= self.constant <= 1:
            raise ValueError("Velocity weights must lie in [0, 1]")
        if not 0 < self.c_full <= 1:
            raise ValueError("c_full must lie in (0, 1]")
        if self.mode not in ("raw", "raw_time") and self.c_full != 1:
            raise ValueError("c_full only applies to raw and raw_time")
        if min(self.ramp_seconds, self.smoothing_seconds) <= 0:
            raise ValueError("Weight time constants must be positive")
        if not isinstance(self.audit, bool):
            raise ValueError("audit must be boolean")
        if self.mode.startswith("calibrated") and not self.calibration_file:
            raise ValueError("Calibrated weighting requires calibration_file")


def raw_confidence(variance):
    variance = np.asarray(variance, dtype=np.float64)
    if not np.isfinite(variance).all() or np.any(variance < -1e-10):
        raise ValueError("Invalid goal posterior variance")
    return np.clip(1 - np.maximum(variance, 0) / PRIOR_VARIANCE, 0, 1)


class Calibration:
    def __init__(self, path: str | Path):
        path = Path(path)
        payload = path.read_bytes()
        data = json.loads(payload)
        self.estimator_spec = data.get("estimator_spec")
        self.sha256 = hashlib.sha256(payload).hexdigest()
        if data.get("schema_version") != 1 or data.get("feature") != "prior_variance_reduction":
            raise ValueError("Unsupported calibration schema/feature")
        if not np.isclose(data.get("prior_variance", -1), PRIOR_VARIANCE, rtol=0, atol=1e-14):
            raise ValueError("Calibration prior variance differs")
        if data.get("epsilon_m") != .02:
            raise ValueError("Calibration requires the frozen 2 cm tolerance")
        self.x, self.y = np.asarray(data["x"], float), np.asarray(data["y"], float)
        if (self.x.ndim != 1 or self.y.shape != self.x.shape or not len(self.x)
                or not np.isfinite(self.x).all() or not np.isfinite(self.y).all()
                or np.any(np.diff(self.x) <= 0) or np.any(np.diff(self.y) < 0)
                or np.any((self.x < 0) | (self.x > 1)) or np.any((self.y < 0) | (self.y > 1))):
            raise ValueError("Invalid monotone calibration knots")

    def __call__(self, score):
        return np.interp(score, self.x, self.y)


def fit_isotonic(x, y, weights):
    """Weighted PAVA, aggregating tied inputs before monotonic projection."""
    x, y, weights = (np.asarray(a, dtype=np.float64) for a in (x, y, weights))
    if (x.ndim != 1 or not len(x) or y.shape != x.shape or weights.shape != x.shape
            or not all(np.isfinite(a).all() for a in (x, y, weights))
            or np.any(weights <= 0) or np.any((y < 0) | (y > 1))):
        raise ValueError("Invalid calibration training samples")
    knots, inverse = np.unique(x, return_inverse=True)
    mass = np.bincount(inverse, weights=weights)
    positive = np.bincount(inverse, weights=weights*y)
    blocks = []
    for i, (w, s) in enumerate(zip(mass, positive)):
        blocks.append([i, i+1, w, s])
        while len(blocks) > 1 and blocks[-2][3]/blocks[-2][2] > blocks[-1][3]/blocks[-1][2]:
            b = blocks.pop()
            a = blocks[-1]
            a[1], a[2], a[3] = b[1], a[2]+b[2], a[3]+b[3]
    fitted = np.empty_like(knots)
    for lo, hi, w, s in blocks:
        fitted[lo:hi] = s/w
    # Keep the endpoints of constant blocks; interpolation stays identical.
    keep = np.ones(len(knots), dtype=bool)
    if len(knots) > 2:
        keep[1:-1] = (fitted[1:-1] != fitted[:-2]) | (fitted[1:-1] != fitted[2:])
    return knots[keep], fitted[keep]


class VelocityWeightScheduler:
    def __init__(self, cfg: VelocityWeightCfg, size: int, dt: float):
        self.cfg, self.size, self.dt = cfg, size, dt
        self.calibration = Calibration(cfg.calibration_file) if cfg.calibration_file else None
        self.variance = np.full(size, PRIOR_VARIANCE)
        self.quantiles = np.tile(.7*np.array([.025, .05, .25, .5, .75, .95, .975]), (size, 1))
        self.score = np.zeros(size)
        self.confidence = np.full(size, self.calibration(0.) if self.calibration else np.nan)
        self.estimate_time = np.zeros(size)
        self.alpha = np.full(size, cfg.alpha_min)
        self.target = self.alpha.copy()
        self.active_steps = np.zeros(size, dtype=np.int64)

    def reset(self, ids=None):
        ids = slice(None) if ids is None else ids
        self.variance[ids] = PRIOR_VARIANCE
        self.quantiles[ids] = .7*np.array([.025, .05, .25, .5, .75, .95, .975])
        self.score[ids], self.confidence[ids], self.estimate_time[ids] = 0., (self.calibration(0.) if self.calibration else np.nan), 0.
        self.alpha[ids] = self.target[ids] = self.cfg.alpha_min
        self.active_steps[ids] = 0

    def publish(self, diagnostics, time_s):
        if "goal_variance" in diagnostics:
            self.publish_goal_summary(diagnostics["goal_variance"], diagnostics["quantiles"], time_s)
            return
        if not np.isfinite(diagnostics["covariance"]).all():
            raise ValueError("Nonfinite posterior diagnostic")
        var = np.asarray(diagnostics["covariance"], dtype=np.float64)[:, 0, 0]
        self.publish_goal_summary(var, diagnostics["quantiles"], time_s)

    def publish_goal_summary(self, var, quantiles, time_s):
        var = np.asarray(var, dtype=np.float64)
        quantiles = np.asarray(quantiles, dtype=np.float64)
        if (var.shape != (self.size,) or quantiles.shape != (self.size, 7)
                or not np.isfinite(quantiles).all() or np.any(np.diff(quantiles, axis=1) < -1e-10) or not np.isfinite(time_s).all()):
            raise ValueError("Invalid posterior summary shape/values")
        self.publish_variance(var, time_s)
        self.quantiles[:] = quantiles

    def publish_variance(self, var, time_s):
        if np.shape(var) != (self.size,) or not np.isfinite(time_s).all():
            raise ValueError("Invalid variance summary or timestamp")
        self.score[:] = raw_confidence(var)
        self.variance[:] = np.maximum(var, 0)
        self.estimate_time[:] = time_s
        if self.calibration:
            self.confidence[:] = self.calibration(self.score)

    def select(self, active):
        active = np.asarray(active, dtype=bool)
        mode = self.cfg.mode
        if mode in ("full", "constant"):
            self.target[:] = 1. if mode == "full" else self.cfg.constant
            self.alpha[active] = self.target[active]
        else:
            ramp = -np.expm1(-self.active_steps*self.dt/self.cfg.ramp_seconds)
            confidence = self.confidence if mode.startswith("calibrated") else self.score
            if mode in ("raw", "raw_time") and self.cfg.c_full != 1:
                confidence = np.clip(confidence / self.cfg.c_full, 0., 1.)
            factor = ramp if mode == "time" else confidence * (ramp if mode.endswith("_time") else 1.)
            self.target[:] = self.cfg.alpha_min + (1-self.cfg.alpha_min)*factor
            advancing = active & (self.active_steps > 0)
            gain = -np.expm1(-self.dt/self.cfg.smoothing_seconds)
            self.alpha[advancing] += gain*(self.target[advancing]-self.alpha[advancing])
        self.active_steps[active] += 1
        return np.where(active, self.alpha, 1.).copy()

    def state(self):
        return {"weight": self.alpha.copy(), "target": self.target.copy(),
                "raw_confidence": self.score.copy(), "calibrated_confidence": self.confidence.copy(),
                "goal_variance": self.variance.copy(), "goal_std": np.sqrt(self.variance),
                "width90": self.quantiles[:, 5]-self.quantiles[:, 1],
                "quantiles": self.quantiles.copy(), "estimate_time_s": self.estimate_time.copy()}
