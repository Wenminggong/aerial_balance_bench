"""Shared replay and label-free feature scale estimation."""
from __future__ import annotations

import numpy as np
from ..data import make_batch
from ..methods.rls import Features
from ..registry import create


def fit_scales(datasets, name, seconds=.1):
    sum_x, sum_y, count = None, 0., 0
    for episodes in datasets.values():
        batch = make_batch(episodes)
        features = Features(name, len(episodes), batch.dt, .35, seconds)
        for k in range(len(batch.values)):
            x, y, active = features.update(batch.step(k))
            if sum_x is None:
                sum_x = np.zeros(features.dimension)
            sum_x += np.sum(x[active]**2, axis=0)
            sum_y += float(np.sum(y[active]**2))
            count += int(active.sum())
    if not count:
        raise ValueError('No complete training features')
    return {'feature_scale': np.maximum(np.sqrt(sum_x/count), 1e-8).tolist(),
            'response_scale': max(float(np.sqrt(sum_y/count)), 1e-8)}


def replay(episodes, method, spec, *, diagnostics=True):
    batch = make_batch(episodes)
    estimator = create(method, len(episodes), batch.dt, spec)
    saved = {}
    for k in range(len(batch.values)):
        result = estimator.update(batch.step(k))
        values = {'estimate': result.estimate, 'raw': result.raw}
        if diagnostics:
            values.update(result.diagnostics)
            if hasattr(estimator, 'posteriors'):
                # Labels score the already updated posterior; never enter update().
                values['crps'] = np.array([p.crps(e.goal) for p, e in zip(estimator.posteriors, episodes)])
        for key, value in values.items():
            saved.setdefault(key, []).append(value.copy())
    return {**{k: np.asarray(v) for k, v in saved.items()}, 'active': batch.active}


def episode_errors(episodes, estimate):
    return [float(np.mean(np.abs(estimate[:len(e.values), i]-e.goal))) for i, e in enumerate(episodes)]
