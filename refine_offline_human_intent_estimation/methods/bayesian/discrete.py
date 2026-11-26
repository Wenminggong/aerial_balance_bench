"""Finite goal hypotheses with analytically marginalized continuous gains."""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from .conditional import ConditionalPosterior, PosteriorSpec, SufficientStatistics, PROBABILITIES


class DiscretePosterior(ConditionalPosterior):
    def __init__(self, stats: SufficientStatistics, spec: PosteriorSpec,
                 spacing: float, *, moments: bool = True):
        count = (spec.upper-spec.lower)/spacing if spacing > 0 else np.nan
        if not np.isfinite(count) or not np.isclose(count, round(count), atol=1e-10):
            raise ValueError("Spacing must divide the physical interval exactly")
        self.stats = SufficientStatistics.unpack(stats.pack())
        self.spec, self.evaluations = spec, 0
        self.goals = np.linspace(spec.lower, spec.upper, round(count)+1)
        self._prepare()
        values = self._conditional(self.goals, moments)
        normalizer = logsumexp(values[0])
        self.probability = np.exp(values[0]-normalizer)
        self.cumulative = np.cumsum(self.probability)
        self.cumulative[-1] = 1.
        self.log_evidence = self.common_log_evidence+normalizer-np.log(len(self.goals))
        if moments:
            self.mean = self.probability@values[1]
            second = self.probability@values[2]
            self.covariance = np.array([[second[0], second[1], second[2]],
                                        [second[1], second[3], second[4]],
                                        [second[2], second[4], second[5]]])-np.outer(self.mean, self.mean)

    def quantiles(self, probabilities=PROBABILITIES) -> np.ndarray:
        q = np.asarray(probabilities)
        if not np.isfinite(q).all() or np.any((q < 0) | (q > 1)):
            raise ValueError("Probabilities must be in [0,1]")
        return self.goals[np.searchsorted(self.cumulative, q, side="left")]

    def crps(self, truth: float) -> float:
        # E|X-y| - E|X-X'|/2, computed in linear rather than quadratic space.
        weighted_prefix = np.cumsum(self.probability*self.goals)
        half_pair_distance = np.sum(self.probability*(
            self.goals*(self.cumulative-self.probability)-
            (weighted_prefix-self.probability*self.goals)))
        return float(self.probability@np.abs(self.goals-truth)-half_pair_distance)

    def cdf(self, goal: float) -> float:
        index = np.searchsorted(self.goals, goal, side="right")-1
        return 0. if index < 0 else float(self.cumulative[min(index, len(self.goals)-1)])
