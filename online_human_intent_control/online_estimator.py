"""Synchronous adaptation of the frozen blind change filter to online environment batches."""
from __future__ import annotations

import numpy as np

try:
    from ..refine_offline_human_intent_estimation.registry import create as create_original
    from ..refine_offline_human_intent_estimation.methods.estimators import Estimate
except ImportError:
    from refine_offline_human_intent_estimation.registry import create as create_original
    from refine_offline_human_intent_estimation.methods.estimators import Estimate

PROBABILITIES = np.array([.025, .05, .25, .5, .75, .95, .975])
BRANCH_FIELDS = ("log_predict_stay", "log_predict_jump", "jump_probability", "between_variance")


def create(method, size, dt, spec):
    if method == "bayes_changepoint":
        return OnlineChangepoint(size, dt, spec)
    return create_original(method, size, dt, spec)


class OnlineChangepoint:
    def __init__(self, size, dt, spec):
        from .intent_change_replay.estimators import CDF_GRID, Changepoint
        if spec["grid"][0] != len(CDF_GRID):
            raise ValueError("Online quantiles require the frozen native goal grid")
        self.grid = CDF_GRID
        self.filters = [Changepoint(dt, spec, spec["holding_seconds"], spec["grid"]) for _ in range(size)]
        self.quantiles = np.empty((size, len(PROBABILITIES)))
        self.variance = np.empty(size)
        self.branches = np.empty((size, len(BRANCH_FIELDS)))
        self.reset()

    def reset(self, env_ids=None):
        ids = np.arange(len(self.filters)) if env_ids is None else np.asarray(env_ids, dtype=int)
        for i in ids:
            self.filters[i].reset()
        self.quantiles[ids] = .7 * PROBABILITIES
        self.variance[ids] = .7**2 / 12
        self.branches[ids] = (np.nan, np.nan, 0., 0.)

    def update(self, sample):
        for i in np.flatnonzero(sample.active):
            result = self.filters[i].update(float(sample.pb[i]), float(sample.vb[i]), float(sample.human_velocity[i]))
            self.quantiles[i] = np.interp(PROBABILITIES, result.cdf, self.grid)
            self.variance[i] = result.variance
            self.branches[i] = result.branches
        median = self.quantiles[:, 3].copy()
        diagnostics = {name: self.branches[:, j].copy() for j, name in enumerate(BRANCH_FIELDS)}
        diagnostics.update(goal_variance=self.variance.copy(), quantiles=self.quantiles.copy())
        return Estimate(median, median.copy(), diagnostics)
