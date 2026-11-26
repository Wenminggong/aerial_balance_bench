"""Continuous marginal modes of an already constructed goal posterior."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.optimize import minimize_scalar

from .continuous import ContinuousPosterior


@dataclass(frozen=True)
class ModeResult:
    goal: float
    log_height: float
    flat: bool
    tied_maxima: int
    candidate_peaks: int


def maximize_log_density(log_density: Callable, lower: float, upper: float,
                         extra_points: np.ndarray | None = None, *,
                         probes: int = 257, tolerance: float = 1e-10) -> ModeResult:
    """Bracket all sampled peaks, refine continuously, and compare with endpoints.

    The caller supplies adaptive quadrature nodes to resolve narrow posterior peaks.
    Probes locate brackets; they are not discrete target hypotheses. Flat densities
    use the physical midpoint. Numerically tied maxima (log tolerance 1e-12) use
    the peak nearest that midpoint, then the lower peak; no previous output is used.
    """
    if not lower < upper or probes < 3 or tolerance <= 0:
        raise ValueError("Invalid mode search bounds or resolution")
    points = np.linspace(lower, upper, probes)
    if extra_points is not None:
        points = np.unique(np.r_[points, np.clip(extra_points, lower, upper)])
    values = np.asarray(log_density(points), dtype=float)
    if values.shape != points.shape or not np.isfinite(values).all():
        raise FloatingPointError("Invalid marginal log density")
    midpoint = (lower+upper)/2
    if np.ptp(values) <= 1e-12:
        return ModeResult(midpoint, float(log_density(np.array([midpoint]))[0]), True, 0, 0)
    peaks = np.flatnonzero((values[1:-1] >= values[:-2]) & (values[1:-1] >= values[2:])
                          & ((values[1:-1] > values[:-2]) | (values[1:-1] > values[2:])))+1
    candidates = [(lower, values[0]), (upper, values[-1])]
    for i in peaks:
        optimum = minimize_scalar(lambda g: -float(log_density(np.array([g]))[0]),
                                  bounds=(points[i-1], points[i+1]), method="bounded",
                                  options={"xatol": tolerance, "maxiter": 200})
        if not optimum.success:
            raise FloatingPointError("Marginal mode optimization did not converge")
        # Keep the sampled maximum if roundoff makes the optimized value worse.
        candidates.append((float(optimum.x), float(-optimum.fun)) if -optimum.fun >= values[i]
                          else (float(points[i]), float(values[i])))
    best = max(height for _, height in candidates)
    tied = [(g, h) for g, h in candidates if best-h <= 1e-12]
    goal, height = min(tied, key=lambda item: (abs(item[0]-midpoint), item[0]))
    return ModeResult(float(goal), float(height), False, len(tied), len(peaks))


def marginal_mode(posterior: ContinuousPosterior) -> ModeResult:
    """Maximize the gain-integrated goal density, including gain truncation."""
    return maximize_log_density(lambda g: posterior._conditional(g)[0],
                                posterior.spec.lower, posterior.spec.upper,
                                np.r_[posterior.nodes.ravel(), posterior.panels.ravel()])
