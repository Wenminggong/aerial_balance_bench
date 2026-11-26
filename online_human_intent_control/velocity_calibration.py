"""Reconstruct historical posteriors and fit an episode-separated calibration."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np

from .config import digest, read_yaml
from .reporting import write_csv, save_yaml
from .velocity_weighting import PRIOR_VARIANCE, raw_confidence, fit_isotonic

GROUPS = ("weak", "middle", "strong")


def split_env_ids(size):
    ids = np.random.default_rng(20261119).permutation(size)
    return np.sort(ids[:int(.7*size)]), np.sort(ids[int(.7*size):])


def fit_training_rows(rows):
    fit = [r for r in rows if r['split'] == 'train']
    return fit_isotonic([r['raw_confidence'] for r in fit], [r['label'] for r in fit], [r['weight'] for r in fit])


def reliability(probability, labels, weights=None):
    probability, labels = np.asarray(probability), np.asarray(labels)
    weights = np.ones_like(probability) if weights is None else np.asarray(weights)
    weights = weights/weights.sum()
    bins = np.minimum((probability*10).astype(int), 9)
    rows, ece = [], 0.
    for b in range(10):
        mask = bins == b
        mass = float(weights[mask].sum())
        predicted = float(np.average(probability[mask], weights=weights[mask])) if mass else np.nan
        observed = float(np.average(labels[mask], weights=weights[mask])) if mass else np.nan
        if mass:
            ece += mass*abs(predicted-observed)
        rows.append(dict(bin=b, count=int(mask.sum()), mass=mass, predicted=predicted, observed=observed))
    return {"brier": float(np.sum(weights*(probability-labels)**2)), "ece10": float(ece)}, rows


def prepare_calibration(source: Path, output: Path):
    """Only historical Bayesian-follow labels enter fitting; source archives are read-only."""
    try:
        from ..refine_offline_human_intent_estimation.methods.estimators import posterior
        from ..refine_offline_human_intent_estimation.methods.bayesian.conditional import SufficientStatistics
    except ImportError:
        from refine_offline_human_intent_estimation.methods.estimators import posterior
        from refine_offline_human_intent_estimation.methods.bayesian.conditional import SufficientStatistics
    output = Path(output)
    calibration_dir, diagnostics_dir = output/'calibration', output/'diagnostics'
    calibration_dir.mkdir(exist_ok=False)
    diagnostics_dir.mkdir(exist_ok=False)
    started, manifest, rows, summaries = time.perf_counter(), {}, [], []
    split = common_spec = None
    for group in GROUPS:
        run = source/'runs'/f'bayes_continuous__follow__{group}'
        for name in ('rollout.npz', 'frozen_estimator.yaml', 'resolved_config.yaml'):
            path = run/name
            manifest[str(path.resolve())] = digest(path)
        frozen = read_yaml(run/'frozen_estimator.yaml')
        spec = frozen['spec']
        if common_spec is None:
            common_spec = spec
        elif spec != common_spec:
            raise ValueError('Historical groups must use the same estimator spec')
        cfg = read_yaml(run/'resolved_config.yaml')
        if cfg['experiment']['seed'] != 2026 or cfg['experiment']['estimator']['method'] != 'bayes_continuous' or cfg['control']['strategy'] != 'follow':
            raise ValueError('Calibration must use the historical seed-2026 Bayesian follow cohort')
        dt = cfg['step_dt']
        rho = float(np.exp(-dt/spec['response_seconds']))
        with np.load(run/'rollout.npz', allow_pickle=False) as a:
            obs, h = a['observations'].astype(float), a['step_human_vel_z'].astype(float)
            goals, estimates = a['step_pg'].astype(float), a['estimate']
            valid = a['sample_valid'] & (a['episode_id'] == 0)
        n = obs.shape[1]
        if split is None:
            train, holdout = split_env_ids(n)
            split = np.isin(np.arange(n), train)
            save_yaml({'seed': 20261119, 'train_env_ids': train.tolist(), 'holdout_env_ids': holdout.tolist(),
                       'same_split_across_human_groups': True}, calibration_dir/'split.yaml')
        elif len(split) != n:
            raise ValueError('Historical group sizes differ')
        packed = np.zeros((n, 14))
        selected = {0, *(int(round(t/dt))-1 for t in np.arange(.5, 30.0001, .5))}
        group_rows = []
        for step in range(len(obs)):
            if step:
                x = (1-rho)*np.column_stack((obs[step,:,0]-.35, obs[step,:,1], np.ones(n)))
                y = h[step]-rho*h[step-1]
                active = valid[step] & valid[step-1]
                packed[active,:9] += (x[active,:,None]*x[active,None,:]).reshape(-1,9)
                packed[active,9:12] += x[active]*y[active,None]
                packed[active,12] += y[active]**2
                packed[active,13] += 1
            if step not in selected:
                continue
            snapshot = []
            for i in np.flatnonzero(valid[step]):
                post = posterior(SufficientStatistics.unpack(packed[i]), spec)
                q = post.quantiles()
                error = float(abs(q[3]-estimates[step,i]))
                if error > 1e-7:
                    raise ValueError(f'Historical reconstruction mismatch: {group}/{step}/{i}: {error}')
                variance = float(post.covariance[0,0])
                row = dict(group=group, env_id=int(i), time_s=float((step+1)*dt),
                    split='train' if split[i] else 'holdout', estimate=float(q[3]), goal=float(goals[step,i]),
                    absolute_error=float(abs(q[3]-goals[step,i])), goal_variance=variance,
                    width90=float(q[5]-q[1]), coverage90=bool(q[1] <= goals[step,i] <= q[5]),
                    raw_confidence=float(raw_confidence(variance)),
                    label=int(abs(q[3]-goals[step,i]) <= .02), replay_difference=error)
                group_rows.append(row)
                snapshot.append(row)
            if snapshot:
                summaries.append(dict(group=group,time_s=(step+1)*dt,n=len(snapshot),
                    intent_mae_m=float(np.mean([r['absolute_error'] for r in snapshot])),
                    width90_m=float(np.mean([r['width90'] for r in snapshot])),
                    std_m=float(np.mean([np.sqrt(max(r['goal_variance'],0)) for r in snapshot])),
                    coverage90=float(np.mean([r['coverage90'] for r in snapshot]))))
            if (step+1) % 300 == 0:
                print(f'[calibration] {group} {dt*(step+1):g}s reconstructed',flush=True)
        counts = np.bincount([r['env_id'] for r in group_rows], minlength=n)
        for r in group_rows:
            r['weight'] = 1/(3*n*counts[r['env_id']])
        rows.extend(group_rows)
    x, y = fit_training_rows(rows)
    model = dict(schema_version=1, feature='prior_variance_reduction', prior_variance=PRIOR_VARIANCE,
                 epsilon_m=.02, x=x.tolist(), y=y.tolist(), estimator_spec=common_spec,
                 sources=manifest, split_sha256=digest(calibration_dir/'split.yaml'),
                 interpolation='linear with endpoint extrapolation', training_seed=20261119,
                 historical_seed=2026, replay_atol_m=1e-7,
                 weighting='equal human groups, equal episodes, equal snapshots within episode')
    metrics, bin_rows = [], []
    for group in (*GROUPS, 'all'):
        for subset in ('train', 'holdout'):
            rr = [r for r in rows if r['split'] == subset and (group == 'all' or r['group'] == group)]
            score = np.array([r['raw_confidence'] for r in rr])
            labels, weights = np.array([r['label'] for r in rr]), np.array([r['weight'] for r in rr])
            for kind, prediction in [('raw_score_not_probability',score),('calibrated',np.interp(score,x,y))]:
                stats, bins = reliability(prediction,labels,weights)
                metrics.append(dict(group=group,split=subset,kind=kind,n=len(rr),**stats))
                bin_rows.extend(dict(group=group,split=subset,kind=kind,**r) for r in bins)
    for path, expected in manifest.items():
        if digest(Path(path)) != expected:
            raise RuntimeError(f'Calibration input changed: {path}')
    write_csv(rows, diagnostics_dir/'historical_snapshots.csv')
    write_csv(summaries, diagnostics_dir/'historical_summary.csv')
    write_csv(metrics, calibration_dir/'metrics.csv')
    write_csv(bin_rows, calibration_dir/'reliability.csv')
    save_yaml(dict(source_manifest=manifest, snapshot_rows=len(rows),
                   max_replay_difference_m=max(r['replay_difference'] for r in rows),
                   elapsed_s=time.perf_counter()-started), diagnostics_dir/'reconstruction.yaml')
    _calibration_plots(summaries, bin_rows, diagnostics_dir, calibration_dir)
    # Publish the model last; its presence is the calibration completion marker.
    (calibration_dir/'model.json').write_text(json.dumps(model,indent=2),encoding='utf-8')
    print(f'[calibration] frozen {calibration_dir / "model.json"}',flush=True)


def _calibration_plots(summaries, bin_rows, diagnostics_dir, calibration_dir):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(1,3,figsize=(12,3.6),sharey=True,constrained_layout=True)
    for ax, group in zip(axes,GROUPS):
        rr = [r for r in summaries if r['group'] == group]
        ax.plot([r['time_s'] for r in rr],[100*r['intent_mae_m'] for r in rr],label='Intent MAE')
        ax.plot([r['time_s'] for r in rr],[100*r['std_m'] for r in rr],label='Posterior SD')
        ax.set(title=group,xlabel='Time (s)',ylabel='cm'); ax.grid(alpha=.2)
    axes[0].legend()
    for ext in ('png','pdf'): fig.savefig(diagnostics_dir/f'uncertainty.{ext}',dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5,4),constrained_layout=True)
    ax.plot([0,1],[0,1],'k--',alpha=.5)
    for group in GROUPS:
        rr = [r for r in bin_rows if r['group']==group and r['split']=='holdout'
              and r['kind']=='calibrated' and r['count']]
        ax.plot([r['predicted'] for r in rr],[r['observed'] for r in rr],'o-',label=group)
    ax.set(xlabel='Calibrated probability',ylabel='Observed fraction within 2 cm',xlim=(0,1),ylim=(0,1))
    ax.legend(); ax.grid(alpha=.2)
    for ext in ('png','pdf'): fig.savefig(calibration_dir/f'reliability.{ext}',dpi=180)
    plt.close(fig)
