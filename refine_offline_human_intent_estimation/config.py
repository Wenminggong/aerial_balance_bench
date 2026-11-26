"""Strict experiment configuration independent of Isaac Sim."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
DEFAULT = {
    'seed': 2026, 'inner_seed': 2028, 'bootstrap_seed': 2027, 'bootstrap_samples': 2000,
    'workers': 16, 'sample_rate_hz': 60., 'max_gap_seconds': .1,
    'max_timestamp_deviation_seconds': .005, 'window_seconds': [.25, .5, 1., 2., 3., 5.],
    'ridge_alphas': [.001, .01, .1, 1., 10., 100.], 'increment_seconds': [.1, .2, .5],
    'smoothing_seconds': [.1, .2, .4], 'max_rates': [.1, .2, .4],
    'output_guard': {'enabled': True, 'denominator_enter': .04, 'denominator_exit': .02,
                     'confirmation_seconds': .1, 'warmup_seconds': .25,
                     'smoothing_seconds': .4, 'max_rate': .4},
    'delay_seconds': 0., 'response_seconds': .3, 'point_estimate': 'median',
    'prior_kp_scale': .3, 'prior_kv_scale': 1., 'prior_multipliers': [1., .5, 2.],
    'noise_multipliers': [2., 1., 4.], 'noise_floor': .0001,
    'quadrature': {'relative_tolerance': 1e-8, 'absolute_tolerance': 1e-10,
                   'quantile_tolerance': 1e-7, 'initial_panels': 16, 'max_panels': 256},
    'smoke_seconds': 1., 'smoke_simulation_trials': 4,
}


def load_config(suite, path=None):
    if suite not in ('simulation_02', 'real'):
        raise ValueError(suite)
    cfg = deepcopy(DEFAULT)
    cfg['suite'] = suite
    cfg['datasets'] = ({g: f'logs/human_behavior/{g}_cooperative_human_random_target_02'
                        for g in ('weak', 'middle', 'strong')} if suite == 'simulation_02' else
                       {g: f'logs/real_world/acados_nmpc_cpp/human_collaboration/{g}'
                        for g in ('zero_action', 'zero_action_mj')})
    if path:
        override = yaml.safe_load(Path(path).read_text())
        if not isinstance(override, dict) or set(override)-set(cfg):
            raise ValueError('Unknown experiment configuration fields')
        for k, v in override.items():
            if isinstance(cfg[k], dict):
                if not isinstance(v, dict) or set(v)-set(cfg[k]):
                    raise ValueError(f'Unknown configuration fields in {k}')
                cfg[k].update(v)
            else:
                cfg[k] = v
    if cfg['suite'] != suite or cfg['delay_seconds'] != 0:
        raise ValueError('Suite mismatch or nonzero added delay')
    if cfg['point_estimate'] not in ('median', 'mean', 'mode'):
        raise ValueError('Invalid point estimator')
    for key in ('window_seconds','ridge_alphas','increment_seconds','smoothing_seconds',
                'max_rates','prior_multipliers','noise_multipliers'):
        a = np.asarray(cfg[key], dtype=float)
        if a.ndim != 1 or not len(a) or not np.isfinite(a).all() or np.any(a <= 0):
            raise ValueError(f'Invalid candidate list: {key}')
    for key in ('workers','bootstrap_samples','smoke_simulation_trials'):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f'Invalid {key}')
    for key in ('response_seconds','noise_floor','prior_kp_scale','prior_kv_scale','sample_rate_hz','smoke_seconds'):
        if not np.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f'Invalid {key}')
    from .methods.stabilization import GuardConfig
    from .methods.bayesian.conditional import PosteriorSpec
    GuardConfig.from_dict(cfg['output_guard'])
    PosteriorSpec(sigma=cfg['noise_floor'], **cfg['quadrature'])
    return cfg
