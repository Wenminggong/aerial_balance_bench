"""Method identities, output ablations, and estimator factories."""
from __future__ import annotations

from copy import deepcopy
from .methods.estimators import PositionEstimator, RLSEstimator, BayesianEstimator

POSITION = ('current_position', 'window_average')
RLS = ('static_rls', 'increment_rls')
BAYES = ('bayes_continuous', 'bayes_discrete_5cm', 'bayes_discrete_2p5cm')
METHODS = POSITION+RLS+BAYES
ABLATIONS = ('raw', 'gate_hold', 'no_smoothing', 'no_rate_limit')


def variants(method):
    return ('instantaneous', 'response') if method in BAYES else ('full',)


def bayes_spec(method, variant, cfg, sigma, prior=1., noise=1.):
    return {'representation': 'continuous' if method == BAYES[0] else 'discrete',
            'spacing': .05 if method == BAYES[1] else .025,
            'delay_seconds': 0., 'response_seconds': 0. if variant == 'instantaneous' else cfg['response_seconds'],
            'point_estimate': cfg['point_estimate'],
            'posterior': {'sigma': sigma*noise, 'prior_kp_scale': cfg['prior_kp_scale']*prior,
                          'prior_kv_scale': cfg['prior_kv_scale']*prior, **cfg['quadrature']}}


def ablation(spec, name):
    result = deepcopy(spec)
    guard = result['output_guard']
    if name == 'raw':
        guard['enabled'] = False
    elif name == 'gate_hold':
        guard.update(smoothing_seconds=0., max_rate=None)
    elif name == 'no_smoothing':
        guard['smoothing_seconds'] = 0.
    elif name == 'no_rate_limit':
        guard['max_rate'] = None
    elif name != 'full':
        raise ValueError(name)
    return result


def create(method, size, dt, spec):
    if method in POSITION:
        return PositionEstimator(size, dt, spec, current=method == POSITION[0])
    if method in RLS:
        return RLSEstimator(size, dt, spec, name=method)
    if method in BAYES:
        return BayesianEstimator(size, dt, spec)
    raise ValueError(method)
