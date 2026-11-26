"""Zero-delay response model and training-only noise calibration."""
from __future__ import annotations

import numpy as np


def response_decay(dt: float, seconds: float) -> float:
    if not np.isfinite([dt, seconds]).all() or dt <= 0 or seconds < 0:
        raise ValueError("Require dt > 0 and response_seconds >= 0")
    return 0. if seconds == 0 else float(np.exp(-dt/seconds))


def statistics_series(values: np.ndarray, dt: float, seconds: float) -> np.ndarray:
    rho = response_decay(dt, seconds)
    x = (1-rho)*np.column_stack((values[1:, 0]-.35, values[1:, 1], np.ones(len(values)-1)))
    y = values[1:, 4]-rho*values[:-1, 4]
    series = np.zeros((len(values), 14))
    series[1:, :9] = np.cumsum((x[:, :, None]*x[:, None, :]).reshape(-1, 9), axis=0)
    series[1:, 9:12] = np.cumsum(x*y[:, None], axis=0)
    series[1:, 12] = np.cumsum(y*y)
    series[1:, 13] = np.arange(1, len(values))
    return series


def fit_gains(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """RMS-scaled least squares with kp >= 0 and signed kv, no free intercept."""
    if len(y) < 4 or x.shape != (len(y), 2) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Insufficient or invalid noise calibration samples")
    scale = np.maximum(np.sqrt(np.mean(x*x, axis=0)), 1e-12)
    z = x/scale
    unconstrained = np.linalg.lstsq(z, y, rcond=None)[0]
    boundary = np.array([0., np.linalg.lstsq(z[:, 1:], y, rcond=None)[0][0]])
    candidates = [boundary]
    if unconstrained[0] >= -1e-12:
        unconstrained[0] = max(0., unconstrained[0])
        candidates.insert(0, unconstrained)
    return min(candidates, key=lambda b: float(np.sum((y-z@b)**2)))/scale


def calibrate_noise(datasets: dict, seconds: float, floor: float = 1e-4) -> float:
    group_variances = []
    for episodes in datasets.values():
        variances = []
        for e in episodes:
            rho = response_decay(e.dt, seconds)
            p, v, _, _, h = e.values.T
            x = (1-rho)*np.column_stack((p[1:]-e.goal, v[1:]))
            y = h[1:]-rho*h[:-1]
            gains = fit_gains(x, y)
            variances.append(float(np.sum((y-x@gains)**2)/(len(y)-2)))
        if not variances:
            raise ValueError("Empty noise calibration group")
        group_variances.append(np.mean(variances))
    return max(float(np.sqrt(np.mean(group_variances))), floor)
