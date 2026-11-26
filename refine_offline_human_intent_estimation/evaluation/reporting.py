"""Rebuild compact tables and figures solely from prediction archives."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import yaml

from .artifacts import read_prediction, write_csv, setup_plotting
from .metrics import trial_metrics, summaries, draws, WINDOWS
from ..registry import ABLATIONS


def summarize(directory, *, plots=True):
    directory = Path(directory)
    cfg = yaml.safe_load((directory/'resolved_config.yaml').read_text())
    manifest = json.loads((directory/'manifest.json').read_text())
    rows, archives = [], {}
    for path in sorted((directory/'methods').glob('*/*/*/predictions/*.npz')):
        group = path.parents[1].name
        data = read_prediction(path)
        rows.extend(trial_metrics(data,group))
        key = group,str(data['method']),str(data['variant'])
        archives.setdefault(key,[]).append((int(data['env_id']),data['sample_time_s'],data['estimate'],float(data['goal'])))
    if not rows:
        raise ValueError('No predictions to summarize')
    summary, boots = summaries(rows,cfg)
    comparison = directory/'comparison'
    primary = [r for r in summary if r['variant'] not in ABLATIONS]
    write_csv(comparison/'metrics.csv',primary)
    write_csv(comparison/'ablations.csv',[r for r in summary if r['variant'] in ABLATIONS])
    write_csv(comparison/'episode_metrics.csv',rows)
    for key in archives:
        group,method,variant=key
        target=directory/'methods'/method/variant/group
        write_csv(target/'episode_metrics.csv',[r for r in rows if (r['group'],r['method'],r['variant']) == key])
        write_csv(target/'summary.csv',[r for r in summary if (r['group'],r['method'],r['variant']) == key])
    curves, curve_arrays = [], {}
    keys = sorted(k for k in archives if k[2] not in ABLATIONS)
    for group,method,variant in keys:
        trials = sorted(archives[group,method,variant])
        start=max(t[1][0] for t in trials); end=min(t[1][-1] for t in trials)
        dt=1/cfg['sample_rate_hz']
        times=np.arange(np.ceil(start/dt-1e-9),np.floor(end/dt+1e-9)+1)*dt
        errors=[]
        for _,t,value,goal in trials:
            indices=np.searchsorted(t,times+1e-12,side='right')-1
            if np.any(indices<0):
                raise ValueError('Curve grid precedes available output')
            errors.append(np.abs(value[indices]-goal))
        errors=np.array(errors)
        indices=draws([t[0] for t in trials],cfg,group)
        weights=np.array([np.bincount(i,minlength=len(trials)) for i in indices],dtype=float)/len(trials)
        boot=weights@errors
        lo,hi=np.quantile(boot,[.025,.975],axis=0)
        mean=errors.mean(axis=0)
        curve_arrays[group,method,variant]=(times,mean,lo,hi)
        curves.extend({'group':group,'method':method,'variant':variant,'time_s':float(t),'mean_ae_m':float(m),
                       'ci_low_m':float(a),'ci_high_m':float(b),'n_episodes':len(trials)}
                      for t,m,a,b in zip(times,mean,lo,hi))
    write_csv(comparison/'error_curves.csv',curves)
    differences=[]
    for group,method,variant in keys:
        key=(group,method,variant,'full','mae_m')
        baseline=(group,'current_position','full','full','mae_m')
        if key in boots and baseline in boots and key != baseline:
            delta=boots[key]-boots[baseline]
            a,b=np.quantile(delta,[.025,.975])
            point=next(r['mean'] for r in primary if (r['group'],r['method'],r['variant'],r['window'],r['metric']) == key)
            base=next(r['mean'] for r in primary if (r['group'],r['method'],r['variant'],r['window'],r['metric']) == baseline)
            differences.append({'group':group,'method':method,'variant':variant,'reference':'current_position',
                                'full_mae_difference_m':point-base,'ci_low_m':float(a),'ci_high_m':float(b)})
    write_csv(comparison/'paired_differences.csv',differences)
    if plots:
        cache=setup_plotting()
        try:
            import matplotlib.pyplot as plt
            groups=list(cfg['datasets']); identities=sorted({(k[1],k[2]) for k in keys})
            colors={k:plt.get_cmap('tab10')(i%10) for i,k in enumerate(identities)}
            figures=comparison/'figures'; figures.mkdir(exist_ok=True)
            fig,axes=plt.subplots(len(groups),1,figsize=(12,4*len(groups)),squeeze=False)
            for ax,group in zip(axes[:,0],groups):
                for method,variant in identities:
                    if (group,method,variant) not in curve_arrays: continue
                    t,m,a,b=curve_arrays[group,method,variant]
                    label=method+(' / '+variant if variant!='full' else '')
                    ax.plot(t,m*100,label=label,color=colors[method,variant],lw=1.4)
                    ax.fill_between(t,a*100,b*100,color=colors[method,variant],alpha=.09)
                ax.set(title=group,xlabel='Time (s)',ylabel='Mean absolute error (cm)'); ax.grid(alpha=.2)
            axes[0,0].legend(fontsize=8,ncol=2); fig.tight_layout(); fig.savefig(figures/'mean_error.png',dpi=160); plt.close(fig)
            fig,axes=plt.subplots(len(groups),3,figsize=(19,5*len(groups)),squeeze=False)
            for i,group in enumerate(groups):
                for j,window in enumerate(WINDOWS):
                    ax=axes[i,j]
                    for position,(method,variant) in enumerate(identities,1):
                        values=np.array([r['mae_m']*100 for r in rows if (r['group'],r['method'],r['variant'],r['window']) == (group,method,variant,window)])
                        values=values[np.isfinite(values)]
                        if not len(values): continue
                        ax.boxplot([values],positions=[position],widths=.6,showfliers=False)
                        r=next(r for r in primary if (r['group'],r['method'],r['variant'],r['window'],r['metric']) == (group,method,variant,window,'mae_m'))
                        ax.errorbar(position,r['mean']*100,yerr=np.array([[max(0,r['mean']-r['ci_low'])],[max(0,r['ci_high']-r['mean'])]])*100,fmt='o',color=colors[method,variant],capsize=3)
                        if cfg['suite']=='real':
                            ax.scatter(position+np.linspace(-.17,.17,len(values)),values,s=12,color=colors[method,variant],alpha=.65)
                    ax.set_xticks(range(1,len(identities)+1),[m.replace('bayes_','')+('/'+v if v!='full' else '') for m,v in identities],rotation=70,ha='right',fontsize=7)
                    ax.set(title=f'{group}: {window}',ylabel='Episode MAE (cm)'); ax.grid(axis='y',alpha=.2)
            fig.tight_layout(); fig.savefig(figures/'episode_error.png',dpi=160); plt.close(fig)
        finally:
            cache.cleanup()
    lines=[f"# {cfg['suite']} — unified offline intent estimation",'',
           f"Status: {manifest['status']}; smoke: {manifest['smoke']}. Selection: full-duration validation MAE.",
           'All Bayesian methods use zero added delay. Main point estimate: '+cfg['point_estimate']+'.',
           ('Each real trial has one outer held-out prediction. Final all-data configurations are stored separately.'
            if cfg['suite']=='real' else 'Each group uses 200 calibration episodes and 800 held-out episodes in the formal run.'),
           'Intervals: 2,000 paired whole-episode bootstrap draws by default, conditional on selected configurations. Existing data were used in earlier development; this is an exploratory re-evaluation.', '']
    for group in [*cfg['datasets'],'macro']:
        lines += [f'## {group}', '', '| Method | First 5 s MAE / RMSE (cm) | Last 5 s MAE / RMSE (cm) | Full MAE / cm (95% CI) | Full RMSE / cm | Valid N: first / last / full |', '|---|---:|---:|---:|---:|---:|']
        for method,variant in sorted({(r['method'],r['variant']) for r in primary}):
            found={(r['window'],r['metric']):r for r in primary if (r['group'],r['method'],r['variant'])==(group,method,variant)}
            if ('full','mae_m') not in found: continue
            r=found['full','mae_m']
            early=found['first_5s','mae_m']['mean']*100; late=found['last_5s','mae_m']['mean']*100
            early_rmse=found['first_5s','rmse_m']['mean']*100; late_rmse=found['last_5s','rmse_m']['mean']*100
            counts=' / '.join(str(found[w,'mae_m']['n_valid']) for w in WINDOWS)
            lines.append(f"| {method}/{variant} | {early:.3f} / {early_rmse:.3f} | {late:.3f} / {late_rmse:.3f} | {100*r['mean']:.3f} [{100*r['ci_low']:.3f}, {100*r['ci_high']:.3f}] | {100*found['full','rmse_m']['mean']:.3f} | {counts} |")
        lines.append('')
    lines += ['## Figures and raw results','','![Mean error](figures/mean_error.png)','','![Episode distribution](figures/episode_error.png)','',
              'Full window MAE/RMSE and probability metrics: `metrics.csv`; individual episodes: `episode_metrics.csv`; guard ablations: `ablations.csv`; curve samples: `error_curves.csv`. Raw numeric predictions and sufficient statistics are stored by method, variant, group and episode.']
    (comparison/'report.md').write_text('\n'.join(lines)+'\n')
    return rows,summary
