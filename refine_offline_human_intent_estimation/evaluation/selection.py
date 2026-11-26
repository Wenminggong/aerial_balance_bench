"""Inner whole-episode validation, full-duration MAE, training-only scales."""
from __future__ import annotations

from itertools import product
import numpy as np

from ..data import make_batch
from ..data.datasets import inner_folds, subset
from ..registry import RLS, BAYES, bayes_spec, variants
from ..methods.rls import ModelEstimator
from ..methods.position import WindowPosition
from ..methods.base import RawEstimate
from ..methods.stabilization import OutputGuard, GuardConfig
from ..methods.estimators import posterior, point_value
from ..methods.bayesian.conditional import SufficientStatistics
from ..methods.bayesian.model import calibrate_noise, statistics_series
from .replay import fit_scales, replay, episode_errors


def best_row(rows, tolerance=1e-12):
    best = rows[0]
    for row in rows[1:]:
        if row['full_mae'] < best['full_mae']-tolerance:
            best = row
    return best


def raw_series(episodes, name, spec):
    batch = make_batch(episodes)
    model = ModelEstimator(name, len(episodes), batch.dt, spec)
    window = WindowPosition(len(episodes), batch.dt, spec['fallback_seconds'])
    raw, reason, denominator, fallback = [], [], [], []
    for k in range(len(batch.values)):
        obs = batch.step(k)
        r = model.update(obs)
        raw.append(r.value); reason.append(r.reason); denominator.append(r.denominator)
        fallback.append(window.update(obs).value)
    return batch, np.asarray(raw), np.asarray(reason), np.asarray(denominator), np.asarray(fallback)


def guarded_scores(series, guards):
    """Evaluate all output guards in one batched pass over a shared raw RLS fit."""
    batch, raw, reason, denominator, fallback = series
    n, g = len(batch.episodes), len(guards)
    guard = OutputGuard(n*g, batch.dt, [0, .7], GuardConfig.from_dict(guards[0]))
    guard.gain = np.tile([-np.expm1(-batch.dt/c['smoothing_seconds']) if c['smoothing_seconds'] else 1.
                          for c in guards], n)
    # The common gate configuration is shared; only filter gain/rate vary.
    from dataclasses import replace
    rate = np.tile([c['max_rate'] for c in guards], n)
    guard.config = replace(guard.config, max_rate=1.)
    # Store vector rates separately, keeping the validated public config scalar.
    guard.rate_override = rate
    totals = np.zeros((n, g))
    truth = np.array([e.goal for e in batch.episodes])[:, None]
    for k in range(len(raw)):
        r = RawEstimate(np.repeat(raw[k], g), np.repeat(reason[k], g),
                        denominator=np.repeat(denominator[k], g))
        value = guard.update(r, np.repeat(fallback[k], g), np.repeat(batch.active[k], g))['estimate'].reshape(n, g)
        totals += np.where(batch.active[k, :, None], np.abs(value-truth), 0.)
    return (totals/batch.active.sum(axis=0)[:, None]).tolist()


def select_positions_rls(datasets, cfg, methods):
    folds = inner_folds(datasets, cfg)
    scores, selected = [], {'current_position/full': {}}
    window_rows = []
    for seconds in cfg['window_seconds']:
        groups = {g: [] for g in datasets}
        for fold in folds:
            for g, es in subset(datasets, fold, 'test').items():
                values = replay(es, 'window_average', {'seconds': seconds}, diagnostics=False)['estimate']
                groups[g].extend(episode_errors(es, values))
        window_rows.append({'method': 'window_average', 'variant': 'full', 'seconds': seconds,
                            'full_mae': float(np.mean([np.mean(v) for v in groups.values()]))})
    winner = best_row(window_rows)
    window = winner['seconds']
    selected['window_average/full'] = {'seconds': window}
    scores.extend(window_rows)
    print(f"Window selected: {window}s, validation MAE={winner['full_mae']:.6f}", flush=True)
    guards = [{**cfg['output_guard'], 'smoothing_seconds': t, 'max_rate': r}
              for t, r in product(cfg['smoothing_seconds'], cfg['max_rates'])]
    for method in (m for m in methods if m in RLS):
        candidates = []
        for seconds in (cfg['increment_seconds'] if method == 'increment_rls' else [.1]):
            folds_with_scales = [(subset(datasets, f, 'test'), fit_scales(subset(datasets, f, 'train'), method, seconds))
                                 for f in folds]
            for alpha in cfg['ridge_alphas']:
                groups = {g: [] for g in datasets}
                for validation, scales in folds_with_scales:
                    spec = {'alpha': alpha, 'increment_seconds': seconds, 'fallback_seconds': window, **scales}
                    for g, es in validation.items():
                        groups[g].extend(guarded_scores(raw_series(es, method, spec), guards))
                values = np.mean([np.mean(v, axis=0) for v in groups.values()], axis=0)
                for guard, value in zip(guards, values):
                    candidates.append({'method': method, 'variant': 'full', 'alpha': alpha,
                        'increment_seconds': seconds, 'fallback_seconds': window, 'output_guard': guard,
                        'full_mae': float(value)})
            print(f'{method}: completed cumulative span {seconds}s', flush=True)
        winner = best_row(candidates)
        selected[method+'/full'] = {k: v for k, v in winner.items() if k not in ('method','variant','full_mae')}
        selected[method+'/full'].update(fit_scales(datasets, method, winner['increment_seconds']))
        scores.extend(candidates)
        print(f"{method}: validation MAE={winner['full_mae']:.6f}", flush=True)
    return selected, scores


def candidate_score(task):
    group, eid, series, truth, spec, candidate = task
    total = 0.
    rule = spec['point_estimate']
    for packed in series:
        post = posterior(SufficientStatistics.unpack(packed), spec, moments=rule == 'mean')
        total += abs(point_value(post, rule)-truth)
    return group, eid, candidate, total/len(series)


def select_bayesian(datasets, cfg, methods, executor, *, existing=None, checkpoint=None):
    folds = inner_folds(datasets, cfg)
    selected, scores = dict(existing or {}), []
    pairs = list(product(cfg['prior_multipliers'], cfg['noise_multipliers']))
    for variant in ('instantaneous', 'response'):
        seconds = 0. if variant == 'instantaneous' else cfg['response_seconds']
        series = {(g,e.env_id):statistics_series(e.values,e.dt,seconds)
                  for g,es in datasets.items() for e in es}
        noises = [calibrate_noise(subset(datasets, f, 'train'), seconds, cfg['noise_floor']) for f in folds]
        final_noise = calibrate_noise(datasets, seconds, cfg['noise_floor'])
        for method in (m for m in methods if m in BAYES):
            if method+'/'+variant in selected:
                continue
            tasks = []
            for fold, noise in zip(folds, noises):
                for index, (p, n) in enumerate(pairs):
                    spec = bayes_spec(method, variant, cfg, noise, p, n)
                    for g, es in subset(datasets, fold, 'test').items():
                        tasks.extend((g, e.env_id, series[g,e.env_id], e.goal, spec, index) for e in es)
            print(f'{method}/{variant}: {len(tasks)} validation episode/candidates', flush=True)
            groups = {(i, g): [] for i in range(len(pairs)) for g in datasets}
            iterator = map(candidate_score, tasks) if executor is None else executor.map(candidate_score, tasks, chunksize=1)
            for i, (g, eid, candidate, value) in enumerate(iterator, 1):
                groups[candidate, g].append(value)
                if i % max(1, len(tasks)//20) == 0:
                    print(f'{method}/{variant}: validation {i}/{len(tasks)}', flush=True)
            rows = [{'method': method, 'variant': variant, 'prior_multiplier': p, 'noise_multiplier': n,
                     'full_mae': float(np.mean([np.mean(groups[i, g]) for g in datasets]))}
                    for i, (p, n) in enumerate(pairs)]
            winner = best_row(rows, tolerance=1e-6)
            selected[method+'/'+variant] = bayes_spec(method, variant, cfg, final_noise,
                winner['prior_multiplier'], winner['noise_multiplier'])
            scores.extend(rows)
            print(f"{method}/{variant}: selected MAE={winner['full_mae']:.6f}, sigma_base={final_noise:.6f}", flush=True)
            if checkpoint:
                checkpoint(selected, rows)
    return selected, scores
