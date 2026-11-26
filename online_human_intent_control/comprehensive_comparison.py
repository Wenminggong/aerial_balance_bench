"""Compare online control, historical hover/offline data and known-goal NMPC."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from .reporting import save_yaml, write_csv

GROUPS = ('weak', 'middle', 'strong')
ONLINE = ('average_wait', 'average_follow', 'bayes_wait', 'bayes_follow')
IDENTITIES = {'average_wait': ('window_average', 'wait_then_hold'),
              'average_follow': ('window_average', 'follow'),
              'bayes_wait': ('bayes_continuous', 'wait_then_hold'),
              'bayes_follow': ('bayes_continuous', 'follow')}
BALL_METHODS = (*ONLINE, 'hover_02', 'known_goal')
INTENT_METHODS = (*ONLINE, 'offline_average', 'offline_bayes')
RAW_METHOD = 'bayes_follow_raw'
LABELS = {'average_wait': 'Average / wait 15 s', 'average_follow': 'Average / follow',
          'bayes_wait': 'Bayesian / wait 15 s', 'bayes_follow': 'Bayesian / follow',
          'hover_02': 'Hover 02 (20 s)', 'known_goal': 'Known goal / NMPC',
          'offline_average': 'Offline average (20 s)', 'offline_bayes': 'Offline Bayesian (20 s)'}
COLORS = dict(zip((*ONLINE, 'hover_02', 'known_goal', 'offline_average', 'offline_bayes'),
                 ('#2171b5', '#6baed6', '#d94801', '#fd8d3c', '#555555', '#6a51a3', '#555555', '#6a51a3')))
LABELS[RAW_METHOD] = 'Bayesian / raw'
COLORS[RAW_METHOD] = '#238b45'
WINDOWS = ('first_5s', 'entire', 'last_5s')


def method_sets(rows):
    extra = (RAW_METHOD,) if any(r['method'] == RAW_METHOD for r in rows) else ()
    return (('ball', (*ONLINE, *extra, 'hover_02', 'known_goal')),
            ('intent', (*ONLINE, *extra, 'offline_average', 'offline_bayes')))


def raw_weighting_metadata(suite: Path):
    manifest = yaml.safe_load((suite/'protocol/manifest.yaml').read_text())
    w = manifest['identity']['template']['velocity_weighting']
    minimum = float(w['alpha_min'])
    if not np.isfinite(minimum) or not 0 <= minimum <= 1:
        raise ValueError('Invalid raw alpha_min in frozen protocol')
    if (w['mode'], w['c_full'], w['smoothing_seconds']) != ('raw', .6, .75):
        raise ValueError('Expected raw threshold 0.6 and smoothing 0.75 s')
    return dict(mode='raw', alpha_min=minimum, c_full=.6, smoothing_seconds=.75,
                seed=2026, episodes_per_group=500,
                score='prior variance contraction, not a calibrated correctness probability',
                target=f'{minimum:g} + {1-minimum:g} * clip(c_raw / 0.6, 0, 1)')


def comparison_labels(raw_weighting=None):
    labels = dict(LABELS)
    if raw_weighting is not None:
        labels[RAW_METHOD] = (f"Bayesian / raw (min={raw_weighting['alpha_min']:g}, "
                              f"threshold={raw_weighting['c_full']:g})")
    return labels


def load_raw_group(suite: Path, group: str):
    manifest = yaml.safe_load((suite/'protocol/manifest.yaml').read_text())
    attempt = manifest['scenarios'][f'runs/raw__{group}']['attempts'][-1]
    if attempt['status'] != 'complete':
        raise ValueError(f'Incomplete raw evaluation: {group}')
    directory = suite/attempt['directory']
    cfg = yaml.safe_load((directory/'resolved_config.yaml').read_text())['experiment']
    w = cfg['velocity_weighting']
    frozen = raw_weighting_metadata(suite)
    if (w['mode'] != 'raw' or w['alpha_min'] != frozen['alpha_min'] or w['c_full'] != .6
            or w['smoothing_seconds'] != .75 or cfg['seed'] != 2026
            or cfg['runner']['target_episodes'] != 500 or not cfg['runner']['first_episode_only']):
        raise ValueError('Raw comprehensive entry requires the frozen 500-episode protocol')
    audit = yaml.safe_load((directory/'archive_audit.yaml').read_text())
    if audit['status'] != 'passed':
        raise ValueError(f'Raw archive audit failed: {group}')
    loaded = load_online(directory)
    if loaded[3]['formal_episodes'] != 500:
        raise ValueError(f'Raw cohort must contain 500 first episodes: {group}')
    return loaded


def window_masks(times: np.ndarray, horizon: float) -> dict[str, np.ndarray]:
    """End-of-step samples: (0,5], (0,T], and (T-5,T], all in seconds."""
    times = np.asarray(times, dtype=np.float64)
    valid = (times > 0) & (times <= horizon + 1e-9)
    return {'first_5s': valid & (times <= 5 + 1e-9), 'entire': valid,
            'last_5s': valid & (times > horizon - 5 + 1e-9)}


def read_csv(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def load_online(directory: Path, *, include_intent=True):
    status = yaml.safe_load((directory/'run_status.yaml').read_text())
    if status['status'] != 'complete':
        raise ValueError(f'Incomplete simulation: {directory}')
    cfg = yaml.safe_load((directory/'resolved_config.yaml').read_text())
    dt = float(cfg['step_dt'])
    horizon = float(cfg['environment']['env']['episode_length_s'])
    rows = read_csv(directory/'episodes.csv')
    initial = [r for r in rows if r['evaluation_cohort']=='True']
    full = [r for r in initial if r['end_status']=='timeout' and float(r['duration_s'])>=horizon-dt*1.1]
    ids = [int(r['env_id']) for r in full]
    assert all(int(r['episode_id'])==0 for r in full)
    with np.load(directory/'rollout.npz',allow_pickle=False) as d:
        count = round(horizon/dt)
        assert d['step_pb'].shape[0] >= count
        assert np.all(d['episode_id'][:count,ids]==0)
        goal=d['step_pg'][:count,ids].astype(np.float64)
        ball=d['step_pb'][:count,ids].astype(np.float64)-goal
        result={'ball':ball}
        if include_intent:
            result['intent']=d['estimate'][:count,ids]-goal
        for error in result.values():
            if not np.isfinite(error).all():
                raise ValueError(f'Nonfinite comparison sample in {directory}')
    return np.arange(1,count+1)*dt,result,[(e,0) for e in ids],{
        'source':str(directory),'horizon_s':horizon,'formal_episodes':len(initial),
        'full_horizon_episodes':len(full),'excluded_early_or_incomplete':len(initial)-len(full),
        'sample_rate_hz':1/dt,'selection':'complete initial episodes only'}


def load_hover(directory: Path):
    meta=yaml.safe_load((directory/'resolved_run.yaml').read_text())
    dt=float(meta['step_dt']); horizon=20.
    with np.load(directory/'rollout.npz',allow_pickle=False) as d:
        n=round(horizon/dt)
        ep=d['episode_id'][:n]
        complete=(ep==0).all(axis=0) & ~d['terminated'][:n].any(axis=0) & d['truncated'][n-1]
        ids=np.flatnonzero(complete)
        error=d['step_pb'][:n,ids].astype(np.float64)-d['step_pg'][:n,ids].astype(np.float64)
        assert np.isfinite(error).all()
        formal=ep.shape[1]
    return np.arange(1,n+1)*dt,{'ball':error},[(int(e),0) for e in ids],{
        'source':str(directory),'horizon_s':horizon,'formal_episodes':formal,
        'full_horizon_episodes':len(ids),'excluded_early_or_incomplete':formal-len(ids),
        'sample_rate_hz':1/dt,'selection':'all complete historical initial episodes'}


def load_offline(root: Path, group: str, method: str, variant: str):
    directory=root/'methods'/method/variant/group
    manifest=json.loads((root/'manifest.json').read_text())
    expected=set(manifest['identity']['folds'][0]['groups'][group]['test'])
    errors,ids=[],[]
    times=None
    for path in sorted((directory/'predictions').glob('*.npz')):
        with np.load(path,allow_pickle=False) as d:
            env=int(d['env_id']); episode=int(d['episode_id'])
            assert int(d['fold'])==0 and env in expected and episode==0
            t=d['sample_time_s'].astype(np.float64)
            if times is None:
                times=t
            np.testing.assert_allclose(t,times,rtol=0,atol=1e-9)
            assert np.isclose(t[-1],20.)
            error=d['estimate']-float(d['goal'])
            if not np.isfinite(error).all():
                raise ValueError(f'Nonfinite offline prediction: {path}')
            errors.append(error);ids.append((env,episode))
    assert len(ids)==len(expected) and {e for e,_ in ids}==expected
    return times,{'intent':np.stack(errors,axis=1)},ids,{
        'source':str(directory),'horizon_s':20.,'formal_episodes':len(expected),
        'full_horizon_episodes':len(ids),'excluded_early_or_incomplete':0,
        'sample_rate_hz':60.,'selection':'original fold-0 held-out test predictions; no refit'}


def summarize_arrays(times, errors, ids, *, horizon):
    """Each column is one episode; boxplot samples are episode MAEs, never frames."""
    if not len(ids) or errors.shape!=(len(times),len(ids)) or not np.isfinite(errors).all():
        raise ValueError('Invalid error matrix')
    absolute=np.abs(errors)
    windows=window_masks(times,horizon)
    episode=[]
    for window,mask in windows.items():
        if not mask.any():
            raise ValueError(f'Empty window: {window}')
        mae=absolute[mask].mean(axis=0)
        rmse=np.sqrt(np.square(errors[mask]).mean(axis=0))
        episode.extend({'env_id':env,'episode_id':ep,'window':window,'samples':int(mask.sum()),
                        'mae_m':float(mae[j]),'rmse_m':float(rmse[j])} for j,(env,ep) in enumerate(ids))
    mean=absolute.mean(axis=1)
    sem=absolute.std(axis=1,ddof=1)/np.sqrt(len(ids)) if len(ids)>1 else np.zeros(len(times))
    curve=[{'time_s':float(t),'mae_m':float(m),'sem_m':float(s),'episodes':len(ids)} for t,m,s in zip(times,mean,sem)]
    return episode,curve


def create_comparison(online: Path, hover: Path, offline: Path, known: Path, output: Path,
                      raw_velocity: Path | None = None):
    # Rebuilding an existing comparison retains its explicitly added raw source.
    protocol_path = output/'comparison_protocol.yaml'
    if raw_velocity is None and protocol_path.exists():
        previous = yaml.safe_load(protocol_path.read_text())
        if previous.get('raw_velocity_suite'):
            raw_velocity = Path(previous['raw_velocity_suite'])
    output.mkdir(parents=True,exist_ok=True)
    episodes,curves,provenance=[],[],[]
    def add(method,group,loaded):
        times,values,ids,source=loaded
        for metric,error in values.items():
            identity={'metric':metric,'method':method,'human_group':group,'horizon_s':source['horizon_s']}
            e,c=summarize_arrays(times,error,ids,horizon=source['horizon_s'])
            episodes.extend({**identity,**r} for r in e)
            curves.extend({**identity,**r} for r in c)
            provenance.append({**identity,**source})
    for group in GROUPS:
        for name,(method,strategy) in IDENTITIES.items():
            add(name,group,load_online(online/'runs'/f'{method}__{strategy}__{group}'))
        if raw_velocity is not None:
            add(RAW_METHOD, group, load_raw_group(raw_velocity, group))
        add('hover_02',group,load_hover(hover/f'{group}_cooperative_human_random_target_02'))
        add('known_goal',group,load_online(known/'runs'/f'known_goal__{group}',include_intent=False))
        add('offline_average',group,load_offline(offline,group,'window_average','full'))
        add('offline_bayes',group,load_offline(offline,group,'bayes_continuous','response'))
    write_csv(episodes,output/'episode_window_metrics.csv')
    write_csv(curves,output/'error_curves.csv')
    write_csv(provenance,output/'source_cohorts.csv')
    stats=[]
    for p in provenance:
        for window in WINDOWS:
            selected=[r for r in episodes if (r['metric'],r['method'],r['human_group'],r['window'])==
                      (p['metric'],p['method'],p['human_group'],window)]
            values=np.asarray([r['mae_m'] for r in selected])
            q=np.percentile(values,[0,25,50,75,100])
            stats.append({**{k:p[k] for k in ('metric','method','human_group','horizon_s')},'window':window,
                          'episodes':len(values),'mean_mae_m':float(values.mean()),
                          **dict(zip(('min_m','q1_m','median_m','q3_m','max_m'),map(float,q)))})
    write_csv(stats,output/'summary.csv')
    protocol={'online_suite':str(online),'hover_root':str(hover),'offline_run':str(offline),'known_goal_suite':str(known),
        'units':'CSV: meters and seconds; figures: centimeters',
        'cohort':'Full-duration first episodes only; excluded counts in source_cohorts.csv. No original data removed.',
        'windows':{'first_5s':'0 < t <= 5 s','entire':'0 < t <= T','last_5s':'T-5 < t <= T'},
        'horizons':'T=20 s for historical hover and offline estimation; T=30 s for online and known-goal control. No extension or time rescaling.',
        'last_window_samples':300,'first_window_samples':300,
        'prior_online_report_difference':'Prior report included t=25 exactly (301 tail samples). This comparison consistently uses 300 samples, matching offline metrics.',
        'boxplot':'One MAE per episode; box=25th–75th percentile, center=median, whiskers=1.5 IQR, all outliers shown.',
        'boxplot_axis':'Logarithmic y axis in cm; no values clipped or replaced by epsilon.',
        'curve_band':'Mean absolute error across episodes, shaded mean +/- 1.96 SEM.',
        'intent':'Published estimator outputs, including continued diagnostic estimation after a control target is frozen. Known goal is not plotted as zero intent error.',
        'historical_comparability':'Historical 02 logs retain their original physical observations and human model. They were not rerun with the new velocity cap or coordinate implementation. These are contextual comparisons, not matched causal ablations.',
        'pairing':'Same seed does not establish paired samples; historical sizes differ and autoresets consume randomness.',
        'offline_selection':'Original 800 held-out episodes per human group; no retraining or new hyperparameter selection.',
        'figures':['error_trajectories.png','performance_boxplots.png'],
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if raw_velocity is not None:
        protocol['raw_velocity_suite'] = str(raw_velocity.resolve())
        protocol['raw_velocity_weighting'] = raw_weighting_metadata(raw_velocity)
    save_yaml(protocol,output/'comparison_protocol.yaml')
    plot_comparison(episodes,curves,output,protocol.get('raw_velocity_weighting'))
    write_report(stats,provenance,output,protocol.get('raw_velocity_weighting'))
    print(f'Wrote two comparison figures and {len(episodes)} episode-window metrics to {output}',flush=True)
    return stats


def plot_comparison(episodes,curves,output,raw_weighting=None):
    labels = comparison_labels(raw_weighting)
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'savefig.facecolor':'white'})
    def cohort_size(methods):
        counts={r['episodes'] for r in curves if r['method'] in methods}
        return str(min(counts)) if len(counts)==1 else f'{min(counts)}–{max(counts)}'
    sample_note=(f"Episodes/group: online {cohort_size(ONLINE)}, known goal {cohort_size(('known_goal',))}, "
                 f"hover {cohort_size(('hover_02',))}, offline {cohort_size(('offline_average','offline_bayes'))}. "
                 'Historical settings differ; comparisons are not strictly paired.')
    if any(r['method'] == RAW_METHOD for r in curves):
        sample_note = f'Raw {cohort_size((RAW_METHOD,))}; ' + sample_note
    # A separate legend directly above each row makes the two reference sets explicit.
    def canvas():
        fig=plt.figure(figsize=(16.8,10.2))
        grid=fig.add_gridspec(4,3,height_ratios=[.22,1,.22,1],hspace=.34,wspace=.20)
        legends=[fig.add_subplot(grid[0,:]),fig.add_subplot(grid[2,:])]
        axes=np.array([[fig.add_subplot(grid[1,c]) for c in range(3)],
                       [fig.add_subplot(grid[3,c]) for c in range(3)]])
        for ax in legends: ax.axis('off')
        fig.subplots_adjust(left=.065,right=.99,bottom=.095,top=.975)
        return fig,axes,legends
    fig,axes,legends=canvas()
    for row,(metric,methods) in enumerate(method_sets(curves)):
        handles=[Line2D([0],[0],color=COLORS[m],lw=2,ls='--' if m.startswith(('offline','hover')) else '-',label=labels[m]) for m in methods]
        legends[row].legend(handles=handles,loc='center',ncol=4 if len(methods)>6 else 3,frameon=False,
                            title=('Ball MAE' if row==0 else 'Intent MAE')+' — methods',columnspacing=2.7)
        for col,group in enumerate(GROUPS):
            ax=axes[row,col]
            for method in methods:
                selected=[r for r in curves if (r['metric'],r['method'],r['human_group'])==(metric,method,group)]
                t=np.asarray([r['time_s'] for r in selected]); mean=100*np.asarray([r['mae_m'] for r in selected])
                sem=196*np.asarray([r['sem_m'] for r in selected])
                style='--' if method.startswith(('offline','hover')) else '-'
                ax.plot(t,mean,color=COLORS[method],lw=1.65,ls=style)
                ax.fill_between(t,np.maximum(0,mean-sem),mean+sem,color=COLORS[method],alpha=.09,lw=0)
            ax.set_title(f'Cooperative human: {group}')
            ax.axvline(15,color='#777777',ls=':',lw=1)
            ax.axvline(20,color='#aaaaaa',ls=':',lw=.8)
            ax.set_xlim(0,30);ax.set_ylim(bottom=0);ax.grid(alpha=.18)
            ax.set_xlabel('Episode time (s)')
            if col==0: ax.set_ylabel(('Ball MAE' if metric=='ball' else 'Intent MAE')+' (cm)')
        limit=max(ax.get_ylim()[1] for ax in axes[row])
        for ax in axes[row]: ax.set_ylim(0,limit)
    fig.text(.5,.043,'Complete initial episodes only; shading: mean +/- 1.96 SEM. Historical curves end at 20 s, current runs at 30 s. Dotted lines: 15 s and 20 s.',ha='center',fontsize=9)
    fig.text(.5,.02,sample_note,ha='center',fontsize=8.5)
    fig.savefig(output/'error_trajectories.png',dpi=200)
    fig.savefig(output/'error_trajectories.pdf')
    plt.close(fig)
    fig,axes,legends=canvas()
    for row,(metric,methods) in enumerate(method_sets(episodes)):
        legends[row].legend(handles=[Patch(facecolor=COLORS[m],label=labels[m],alpha=.8) for m in methods],
                            loc='center',ncol=4 if len(methods)>6 else 3,frameon=False,title=('Ball MAE' if row==0 else 'Intent MAE')+' — methods',columnspacing=2.7)
        for col,window in enumerate(WINDOWS):
            ax=axes[row,col]
            for group_index,group in enumerate(GROUPS):
                for j,method in enumerate(methods):
                    values=[100*r['mae_m'] for r in episodes if
                            (r['metric'],r['method'],r['human_group'],r['window'])==(metric,method,group,window)]
                    if not values or min(values)<=0:
                        raise ValueError('Log boxplots require positive per-episode MAEs; do not silently replace zeros')
                    spacing=.78/len(methods)
                    x=group_index+(j-(len(methods)-1)/2)*spacing
                    ax.boxplot([values],positions=[x],widths=spacing*.85,patch_artist=True,manage_ticks=False,
                        whis=1.5,showfliers=True,
                        boxprops={'facecolor':COLORS[method],'edgecolor':COLORS[method],'alpha':.8,'linewidth':.8},
                        medianprops={'color':'black','linewidth':1.1},
                        whiskerprops={'color':COLORS[method],'linewidth':.8},capprops={'color':COLORS[method],'linewidth':.8},
                        flierprops={'marker':'.','markersize':2,'markerfacecolor':COLORS[method],
                                    'markeredgecolor':'none','alpha':.3})
            ax.set_title({'first_5s':'First 5 s','entire':'Entire episode','last_5s':'Last 5 s'}[window])
            ax.set_xticks(range(3),GROUPS);ax.set_xlim(-.55,2.55);ax.set_yscale('log')
            ax.set_xlabel('Cooperative human');ax.grid(axis='y',alpha=.18)
            if col==0: ax.set_ylabel(('Ball MAE' if metric=='ball' else 'Intent MAE')+' (cm, log scale)')
        lower=min(ax.get_ylim()[0] for ax in axes[row]);upper=max(ax.get_ylim()[1] for ax in axes[row])
        for ax in axes[row]: ax.set_ylim(lower,upper)
    fig.text(.5,.043,'First: (0,5] s; entire: (0,T] s; last: (T-5,T] s. T=20 s historical, 30 s current. Boxes: median and IQR; whiskers: 1.5 IQR. All outliers shown.',ha='center',fontsize=9)
    fig.text(.5,.02,sample_note,ha='center',fontsize=8.5)
    fig.savefig(output/'performance_boxplots.png',dpi=200)
    fig.savefig(output/'performance_boxplots.pdf')
    plt.close(fig)


def write_report(stats,provenance,output,raw_weighting=None):
    labels = comparison_labels(raw_weighting)
    lines=['# 综合结果比较：两张图', '', '## 图表与统计口径', '',
        '`error_trajectories`：两行依次为 Ball MAE、Intent MAE，三列分别为 weak、middle、strong。', '',
        '`performance_boxplots`：两行依次为 Ball MAE、Intent MAE，三列分别为 first 5 s、entire、last 5 s，每列按三档人模型分组。', '',
        '两行使用独立图例。已知真实目标参照仅出现在 Ball MAE，不伪造为零意图误差。',
        '', '箱线图每个样本是一回合的窗口 MAE；展示中位数、四分位区间、1.5 IQR 须和全部离群点。', '',
        r'单位：图为 cm，CSV 为 m。轨迹阴影为均值 $\pm 1.96\,\mathrm{SEM}$；箱线图纵轴为对数尺度，不截断或替换任何误差值。',
        '', '## 时间窗口与数据来源', '', '时间以秒计，统一窗口为：', '', '$$',
        r'\begin{aligned}',
        r'W_{\mathrm{first}} &= (0,5], \\',
        r'W_{\mathrm{entire}} &= (0,T], \\',
        r'W_{\mathrm{last}} &= (T-5,T].',
        r'\end{aligned}', '$$', '',
        r'历史悬停与离线估计 $T=20\,\mathrm{s}$，在线与已知目标 $T=30\,\mathrm{s}$，不补齐、不拉伸。', '',
        r'首尾窗口均为 300 个控制周期；原在线汇总的尾窗含 $t=25\,\mathrm{s}$ 共 301 帧，此处统一为 300 帧，因此数值可能有微小差别。', '',
        '仅比较完整首回合，早停数量另列；没有删除任何原始回合或历史数据。', '',
        '离线估计仅用原正式结果的 800 个测试回合；历史球误差用每档全部 1000 个悬停回合，不混入离线训练的估计结果。', '',
        '历史 02 保留当时归档观测及人模型，未按新增限速和当前坐标实现重跑，因此属于背景参照，不是完全同条件的消融或严格配对实验。', '',
        '冻结策略的 Intent MAE 使用持续更新的估计值，不是冻结后的控制参考误差。', '']
    if any(r['method'] == RAW_METHOD for r in stats):
        if raw_weighting is None:
            raise ValueError('Raw report requires its frozen weighting parameters')
        minimum = raw_weighting['alpha_min']
        lines.extend(['## 新增 raw 动态速度权重', '',
            '每档评估 500 个首回合，seed=2026，沿用原在线比较的冻结物理配置、估计器和 follow 激活时序。', '',
            r'$c_{\rm raw}=\operatorname{clip}(1-s_k^2/s_0^2,0,1)$，$s_0^2=0.7^2/12$。', '',
            f'设置 alpha_min={minimum:g}、c_full=0.6，目标权重为 `{raw_weighting["target"]}`；'
            f'首次激活权重为 {minimum:g}，平滑时间常数为 0.75 s。', '',
            'raw 分数表示方差收缩，不是校准后的正确概率；无额外时间递增项，也未使用历史校准映射。', '',
            '仅对下一条候选绝对速度命令加权，保留加速度限制和延迟队列历史。旧方法直接复用原归档，没有重跑。', '',
            '该条目仅使用当前冻结参数的 500 回合归档，不合并其他参数或之前 100 回合实验的样本。', ''])
    for metric,methods in method_sets(stats):
        lines.extend(['## '+metric.title()+' MAE：均值 / 中位数（cm）', ''])
        for group in GROUPS:
            lines.extend(['### '+group, '',
                          '| 方法 | 回合数 | First 5 s | Entire | Last 5 s |',
                          '| --- | ---: | ---: | ---: | ---: |'])
            for method in methods:
                selected=[r for r in stats if (r['metric'],r['method'],r['human_group'])==(metric,method,group)]
                by_window={r['window']:r for r in selected}
                text=' | '.join(f"{100*by_window[w]['mean_mae_m']:.3f} / {100*by_window[w]['median_m']:.3f}" for w in WINDOWS)
                n=by_window['entire']['episodes']
                lines.append(f'| {labels[method]} | {n} | {text} |')
            lines.append('')
    lines.extend(['## 图表', '',
        '![Ball MAE 与 Intent MAE 轨迹](error_trajectories.png)', '',
        '[轨迹图 PDF](error_trajectories.pdf)', '',
        '![各时间窗口性能箱线图](performance_boxplots.png)', '',
        '[箱线图 PDF](performance_boxplots.pdf)', '', '## 数据文件', '',
        '- [逐组样本数、排除数量和来源](source_cohorts.csv)',
        '- [逐回合窗口指标](episode_window_metrics.csv)',
        '- [轨迹数值](error_curves.csv)',
        '- [汇总指标](summary.csv)'])
    (output/'report_zh.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
