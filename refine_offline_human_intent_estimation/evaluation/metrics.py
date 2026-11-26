"""Episode-weighted window metrics and paired trajectory bootstrap."""
from __future__ import annotations

import numpy as np

WINDOWS = ('first_5s', 'last_5s', 'full')


def trial_metrics(data, group):
    times, estimate = data['sample_time_s'], data['estimate']
    if len(times) != len(estimate) or not len(times) or not np.isfinite(estimate).all():
        raise ValueError('Missing/nonfinite published predictions')
    error = np.abs(estimate-float(data['goal']))
    covered = times[-1] >= 5.-1e-9
    masks = {'first_5s': (times <= 5.+1e-9) & covered,
             'last_5s': (times > times[-1]-5.+1e-9) & covered,
             'full': np.ones(len(times), bool)}
    rows = []
    for window, mask in masks.items():
        row = {'group': group, 'method': str(data['method']), 'variant': str(data['variant']),
               'env_id': int(data['env_id']), 'episode_id': int(data['episode_id']),
               'fold': int(data['fold']), 'goal_m': float(data['goal']), 'window': window,
               'samples': int(mask.sum()), 'duration_s': float(times[-1]),
               'mae_m': float(error[mask].mean()) if mask.any() else np.nan,
               'rmse_m': float(np.sqrt(np.mean(error[mask]**2))) if mask.any() else np.nan}
        if 'crps' in data:
            row['crps_m'] = float(data['crps'][mask].mean()) if mask.any() else np.nan
            for level, lo, hi in ((50,2,4),(90,1,5),(95,0,6)):
                q = data['quantiles']
                inside = (q[:,lo] <= float(data['goal'])) & (float(data['goal']) <= q[:,hi])
                row[f'coverage_{level}'] = float(inside[mask].mean()) if mask.any() else np.nan
                row[f'width_{level}_m'] = float((q[:,hi]-q[:,lo])[mask].mean()) if mask.any() else np.nan
        for key in ('accepted','holding','rate_limited'):
            if 'guard_'+key in data:
                row[key+'_rate'] = float(data['guard_'+key][mask].mean()) if mask.any() else np.nan
        rows.append(row)
    return rows


def draws(ids, cfg, group):
    # Simulation groups share environment IDs and therefore identical draws.
    import hashlib
    offset = 0 if cfg['suite'] == 'simulation_02' else int(hashlib.sha256(group.encode()).hexdigest()[:8],16)
    return np.random.default_rng(cfg['bootstrap_seed']+offset).integers(
        len(ids), size=(cfg['bootstrap_samples'], len(ids)))


def summaries(rows, cfg):
    output, distributions = [], {}
    keys = sorted({(r['method'],r['variant'],r['window']) for r in rows})
    fields = ['mae_m','rmse_m','crps_m','coverage_50','coverage_90','coverage_95',
              'width_50_m','width_90_m','width_95_m','accepted_rate','holding_rate','rate_limited_rate']
    for method, variant, window in keys:
        grouped = {}
        for group in cfg['datasets']:
            selected = sorted([r for r in rows if (r['method'],r['variant'],r['window'],r['group']) ==
                               (method,variant,window,group)], key=lambda r:r['env_id'])
            if not selected:
                continue
            ids = [r['env_id'] for r in selected]
            indices = draws(ids,cfg,group)
            for metric in fields:
                if metric not in selected[0]:
                    continue
                values = np.array([r[metric] for r in selected])
                finite = np.isfinite(values)
                sample = values[indices]
                counts = np.isfinite(sample).sum(axis=1)
                boot = np.divide(np.nansum(sample,axis=1), counts,
                                 out=np.full(len(counts),np.nan),where=counts>0)
                mu = float(values[finite].mean()) if finite.any() else np.nan
                ci = np.quantile(boot[np.isfinite(boot)],[.025,.975]) if finite.any() else [np.nan,np.nan]
                output.append({'group':group,'method':method,'variant':variant,'window':window,
                    'metric':metric,'mean':mu,'std':float(np.std(values[finite],ddof=1)) if finite.sum()>1 else np.nan,
                    'ci_low':float(ci[0]),'ci_high':float(ci[1]),'n_episodes':len(values),'n_valid':int(finite.sum())})
                grouped.setdefault(metric,[]).append((mu,boot,int(finite.sum()),len(values)))
                distributions[group,method,variant,window,metric] = boot
        for metric, items in grouped.items():
            means = np.array([item[0] for item in items])
            boots = np.array([item[1] for item in items]).mean(axis=0)
            ci = np.quantile(boots,[.025,.975]) if np.isfinite(boots).all() else [np.nan,np.nan]
            output.append({'group':'macro','method':method,'variant':variant,'window':window,'metric':metric,
                'mean':float(means.mean()),'std':np.nan,'ci_low':float(ci[0]),'ci_high':float(ci[1]),
                'n_episodes':sum(i[3] for i in items),'n_valid':sum(i[2] for i in items)})
    return output, distributions
