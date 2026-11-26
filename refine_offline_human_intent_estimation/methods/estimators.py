"""Uniform published-output adapters; observations never contain target labels."""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from .position import CurrentPosition, WindowPosition
from .rls import ModelEstimator, protect
from .stabilization import OutputGuard, GuardConfig
from .bayesian.conditional import PosteriorSpec, SufficientStatistics
from .bayesian.continuous import ContinuousPosterior
from .bayesian.discrete import DiscretePosterior
from .bayesian.model import response_decay
from .bayesian.point_estimates import marginal_mode


@dataclass
class Estimate:
    estimate: np.ndarray
    raw: np.ndarray
    diagnostics: dict = field(default_factory=dict)


class PositionEstimator:
    def __init__(self, size, dt, spec, *, current=False):
        self.model = CurrentPosition() if current else WindowPosition(size, dt, spec['seconds'])

    def reset(self, env_ids=None):
        self.model.reset(env_ids)

    def update(self, observation):
        raw = self.model.update(observation)
        return Estimate(np.clip(raw.value, 0, .7), raw.value, {'reason': raw.reason})


class RLSEstimator:
    def __init__(self, size, dt, spec, *, name):
        self.model = ModelEstimator(name, size, dt, spec)
        self.window = WindowPosition(size, dt, spec['fallback_seconds'])
        cfg = GuardConfig.from_dict(spec['output_guard'])
        self.guard = OutputGuard(size, dt, [0, .7], cfg) if cfg.enabled else None

    def reset(self, env_ids=None):
        self.model.reset(env_ids)
        self.window.reset(env_ids)
        if self.guard:
            self.guard.reset(env_ids)

    def update(self, observation):
        raw = self.model.update(observation)
        fallback = self.window.update(observation).value
        diag = {'reason': raw.reason, 'coefficients': raw.coefficients,
                'denominator': raw.denominator, 'residual': raw.residual}
        if self.guard:
            guarded = self.guard.update(raw, fallback, observation.active)
            value = guarded.pop('estimate')
            diag.update({'guard_'+k: v for k, v in guarded.items()})
        else:
            value, diag['clipped'] = protect(raw, fallback, [0, .7])
        return Estimate(value, raw.value, diag)


def posterior(stats, spec, *, moments=True, previous=None):
    parameters = PosteriorSpec(**spec['posterior'])
    if spec['representation'] == 'continuous':
        return ContinuousPosterior(stats, parameters, previous, moments=moments)
    return DiscretePosterior(stats, parameters, spec['spacing'], moments=moments)


def point_value(post, rule):
    if rule == 'median':
        return float(post.quantiles(np.array([.5]))[0])
    if rule == 'mean':
        return float(post.mean[0])
    if rule == 'mode':
        if isinstance(post, DiscretePosterior):
            return float(post.goals[np.argmax(post.probability)])
        return marginal_mode(post).goal
    raise ValueError(f'Unknown point estimate: {rule}')


class BayesianEstimator:
    def __init__(self, size, dt, spec):
        if spec.get('delay_seconds', 0) != 0:
            raise ValueError('Only zero added delay is supported')
        self.size, self.spec = size, spec
        self.rho = response_decay(dt, spec['response_seconds'])
        self.stats = [None]*size
        self.posteriors = [None]*size
        self.previous = np.zeros(size)
        self.initialized = np.zeros(size, bool)
        self.quantiles = np.zeros((size, 7))
        self.reset()

    def reset(self, env_ids=None):
        ids = range(self.size) if env_ids is None else env_ids
        for i in ids:
            self.stats[i] = SufficientStatistics()
            self.posteriors[i] = posterior(self.stats[i], self.spec)
            self.quantiles[i] = self.posteriors[i].quantiles()
            self.previous[i], self.initialized[i] = 0., False

    def update(self, observation):
        for i in np.flatnonzero(observation.active):
            p, v, h = observation.pb[i], observation.vb[i], observation.human_velocity[i]
            if not np.isfinite([p, v, h]).all():
                raise ValueError('Nonfinite active observation')
            if self.initialized[i]:
                self.stats[i].update((1-self.rho)*np.array([p-.35, v, 1]), h-self.rho*self.previous[i])
                self.posteriors[i] = posterior(self.stats[i], self.spec, previous=self.quantiles[i])
                self.quantiles[i] = self.posteriors[i].quantiles()
            self.previous[i], self.initialized[i] = h, True
        rule = self.spec.get('point_estimate', 'median')
        value = self.quantiles[:, 3].copy() if rule == 'median' else np.array([
            point_value(p, rule) for p in self.posteriors])
        return Estimate(value, value.copy(), self.get_posterior_summary())

    def get_posterior_summary(self):
        result = {'quantiles': self.quantiles.copy(),
                  'statistics': np.array([s.pack() for s in self.stats]),
                  'mean': np.array([p.mean for p in self.posteriors]),
                  'covariance': np.array([p.covariance for p in self.posteriors])}
        if self.spec['representation'] != 'continuous':
            result['probability'] = np.array([p.probability for p in self.posteriors])
        return result
