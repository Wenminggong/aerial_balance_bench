"""Rebuild the matched follow comparison from first-episode physical transitions."""
from __future__ import annotations

from itertools import product
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import read_yaml
from .reactive_suite import GROUPS, METHODS, WEIGHTS
from .reporting import save_yaml
from .velocity_audit import file_digest, window_reference

WINDOWS = {'first_5s': (0,300), 'entire': (0,1800), 'last_5s': (1500,1800)}
KEYS = ['controller','estimator','weight','group']
METRICS = ('ball_mae_cm','intent_mae_cm')


def masked_mean(values, mask, axis):
    count = mask.sum(axis=axis)
    total = np.where(mask, values, 0.).sum(axis=axis, dtype=np.float64)
    return np.divide(total, count, out=np.full(count.shape,np.nan), where=count>0)


def summarize_cell(directory, identity):
    cfg = read_yaml(directory/'resolved_config.yaml')
    benchmark = read_yaml(directory/'benchmark_metrics.yaml')
    with np.load(directory/'rollout.npz',allow_pickle=False) as data:
        ids = data['episode_id']
        valid = (ids==0) & data['sample_valid']
        ticks = np.arange(1, len(valid)+1)[:,None]
        lengths = valid.sum(axis=0)
        done = data['terminated'] | data['truncated']
        if (len(lengths)!=500 or np.any(lengths==0) or not np.array_equal(valid,ticks<=lengths)
                or not np.array_equal(done & valid,ticks==lengths)):
            raise ValueError(f'Invalid terminal transitions in {directory}')
        env = np.arange(len(lengths))
        last = (lengths-1,env)
        full = (lengths==1800) & ~data['terminated'][last]
        goal, pb, estimate = data['step_pg'],data['step_pb'],data['estimate']
        ball = np.abs(pb-goal)
        intent = np.abs(estimate-goal)
        if not (np.isfinite(ball[valid]).all() and np.isfinite(intent[valid]).all()):
            raise ValueError(f'Nonfinite first episode in {directory}')
        zone = cfg['environment']['unified_tracking_evaluator']['target_zone']
        # Reconstruct the native event: the final in-zone streak began before the horizon.
        last_outside = np.max(np.where(valid & (ball>zone),ticks,0),axis=0)
        success = (last_outside < lengths) & ((last_outside+1) < 1800)
        if not np.isclose(success.mean(),benchmark['constant_success_rate'],atol=1e-6,rtol=0):
            raise ValueError(f'Success reconstruction differs from native evaluator: {directory}')
        active = valid & data['policy_control_active'].astype(bool)
        held_weight = (data['velocity_weight_weight'] if 'velocity_weight_weight' in data
                       else np.ones_like(pb))
        target = (data['policy_velocity_weight_target'] if 'policy_velocity_weight_target' in data
                  else np.ones_like(pb))
        previous_estimate = np.vstack([np.full(pb.shape[1],np.nan),estimate[:-1]])
        fallback = data['acados_nmpc_fallback'].astype(bool)
        applied = active & ~fallback
        high = applied & (held_weight>=.9)
        aligned_error_cm = np.abs(previous_estimate-goal)*100
        sat = active & (target>=1-1e-12)
        first_high = np.argmax(high,axis=0)
        variance = None
        if 'policy_velocity_weight_window_variance' in data:
            variance = data['policy_velocity_weight_window_variance']
        elif 'policy_velocity_weight_goal_variance' in data:
            variance = data['policy_velocity_weight_goal_variance']
        elif identity['estimator']=='window_average':
            _,_,post_var=window_reference(pb,ids,300)
            variance=np.vstack([np.full(pb.shape[1],np.nan),post_var[:-1]])
        terminated = data['terminated'][last]
        reasons = np.full(len(lengths),'timeout',dtype=object)
        flags = {name:data['step_termination_'+name][last] for name in ('theta','ball','task')}
        for i in np.flatnonzero(terminated):
            reasons[i]='+'.join(k for k,flag in flags.items() if flag[i]) or 'terminated'
        episodes = pd.DataFrame(dict(**identity,env_id=env,samples=lengths,full_30s=full,
            terminal_reason=reasons,native_success=success,ball_prefix_cm=masked_mean(100*ball,valid,0),
            intent_prefix_cm=masked_mean(100*intent,valid,0), active_steps=active.sum(axis=0),
            fallback_steps=(active & fallback).sum(axis=0),
            target_saturated_fraction=masked_mean(sat,active,0),
            first_actual_09_s=np.where(high.any(axis=0),first_high*cfg['step_dt'],np.nan),
            never_actual_09=~high.any(axis=0),
            high_weight_intent_mae_cm=masked_mean(aligned_error_cm,high,0),
            high_weight_steps=high.sum(axis=0), final_weight=held_weight[last]))
        for name, field in (('human','step_human_vel_z'),('submitted','step_command_z'),
                            ('executed','step_executed_command_z')):
            episodes[name+'_rms_m_s']=np.sqrt(masked_mean(data[field].astype(float)**2,valid,0))
        frames=[]
        for window,(start,stop) in WINDOWS.items():
            observed = valid & (ticks>start) & (ticks<=stop)
            frame = episodes[['env_id','full_30s',*KEYS]].copy()
            frame['window']=window
            frame['samples']=observed.sum(axis=0)
            frame['ball_mae_cm']=masked_mean(100*ball,observed,0)
            frame['intent_mae_cm']=masked_mean(100*intent,observed,0)
            frames.append(frame)
        curve=pd.DataFrame(dict(**identity,time_s=ticks[:,0]*cfg['step_dt'],n_valid=valid.sum(axis=1),
            n_complete=(valid & full).sum(axis=1),
            ball_mae_cm=masked_mean(100*ball,valid & full,1),
            intent_mae_cm=masked_mean(100*intent,valid & full,1), n_active=active.sum(axis=1), n_applied=applied.sum(axis=1),
            decision_time_s=(ticks[:,0]-1)*cfg['step_dt'],actual_weight=masked_mean(held_weight,applied,1),
            target_weight=masked_mean(target,active,1),
            variance_m2=masked_mean(variance,active,1) if variance is not None else np.nan,
            target_saturated_fraction=masked_mean(sat,active,1)))
    return episodes,pd.concat(frames),curve


def summaries(episodes, windows):
    rows=[]
    for keys, fr in windows.groupby(KEYS+['window']):
        for cohort, mask in [('complete',fr.full_30s),('valid_prefix',fr.samples>0)]:
            selected=fr.loc[mask & (fr.samples>0)]
            for metric in METRICS:
                values=selected[metric]
                rows.append(dict(zip(KEYS+['window'],keys),cohort=cohort,metric=metric,
                    episodes=len(selected),samples=int(selected.samples.sum()),mean=values.mean(),
                    median=values.median(),q25=values.quantile(.25),q75=values.quantile(.75),p90=values.quantile(.9)))
    diagnostics=episodes.groupby(KEYS).agg(
        first_episodes=('env_id','count'),full_30s=('full_30s','sum'),success_rate=('native_success','mean'),
        human_rms_m_s=('human_rms_m_s','mean'),submitted_rms_m_s=('submitted_rms_m_s','mean'),
        executed_rms_m_s=('executed_rms_m_s','mean'),fallback_steps=('fallback_steps','sum'),
        active_steps=('active_steps','sum'),target_saturated_fraction=('target_saturated_fraction','mean'),
        mean_first_actual_09_s_if_reached=('first_actual_09_s','mean'),never_actual_09=('never_actual_09','mean'),
        high_weight_intent_mae_cm=('high_weight_intent_mae_cm','mean'),high_weight_steps=('high_weight_steps','sum'),
        final_weight=('final_weight','mean')).reset_index()
    diagnostics['early']=diagnostics.first_episodes-diagnostics.full_30s
    diagnostics['fallback_fraction']=diagnostics.fallback_steps/diagnostics.active_steps
    return pd.DataFrame(rows),diagnostics


def contrasts(episodes,windows):
    """Resample whole episodes independently in each of the two or four cells."""
    rng=np.random.default_rng(20261201)
    samples={}
    for keys,frame in windows.loc[windows.full_30s].groupby(KEYS+['window']):
        for metric in METRICS:
            samples[(*keys,metric)]=frame[metric].to_numpy()
    for keys,frame in episodes.groupby(KEYS):
        samples[(*keys,'entire','success_pp')]=frame.native_success.to_numpy(dtype=float)*100
    boot={}
    for key,x in samples.items():
        boot[key]=x[rng.integers(len(x),size=(2000,len(x)))].mean(axis=1)
    rows=[]
    def add(name,g,e,level,terms):
        for window,metric in [*product(WINDOWS,METRICS),('entire','success_pp')]:
            cell_keys=[(c,e,w,g,window,metric) for _,c,w in terms]
            row=dict(contrast=name,group=g,estimator=e,level=level,window=window,metric=metric,
                     cell_counts='/'.join(str(len(samples.get(k,[]))) for k in cell_keys))
            if all(k in boot for k in cell_keys):
                diff=sum(s*samples[k].mean() for (s,_,_),k in zip(terms,cell_keys))
                replicates=sum(s*boot[k] for (s,_,_),k in zip(terms,cell_keys))
                lo,hi=np.quantile(replicates,[.025,.975])
            else:
                diff=lo=hi=np.nan
            rows.append(dict(**row,difference=diff,ci_low=lo,ci_high=hi))
    for g,e in product(GROUPS,METHODS):
        for w in WEIGHTS:
            add('reactive_minus_measured',g,e,w,[(1,'reactive',w),(-1,'measured',w)])
        for c in ('reactive','measured'):
            add('raw_minus_full',g,e,c,[(1,c,'raw'),(-1,c,'full')])
        add('difference_in_differences',g,e,'(raw-full) reactive minus measured',
            [(1,'reactive','raw'),(-1,'reactive','full'),(-1,'measured','raw'),(1,'measured','full')])
    return pd.DataFrame(rows)


def figures(out, curves, contrasts_table):
    colors={'reactive':'#b54624','measured':'#21618c'}
    for metrics, filename, weight_only in [
        ([('ball_mae_cm','Ball MAE (cm)'),('intent_mae_cm','Goal estimate MAE (cm)')],'errors',False),
        ([('actual_weight','Applied schedule'),('variance_m2','Variance used (m²)')],'uncertainty',True)]:
        fig,axes=plt.subplots(4,3,figsize=(13,11),sharex=True,sharey='row',squeeze=False,layout='constrained')
        for row,(est,(metric,unit)) in enumerate(product(METHODS,metrics)):
            for col,g in enumerate(GROUPS):
                ax=axes[row,col]
                series=curves[(curves.estimator==est)&(curves.group==g)]
                for (ctrl,w),frame in series.groupby(['controller','weight']):
                    if weight_only and w!='raw':
                        continue
                    t=frame.decision_time_s if weight_only else frame.time_s
                    ax.plot(t,frame[metric],color=colors[ctrl],ls='-' if w=='raw' else '--',
                            label=f'{ctrl} / {w}',lw=1.6)
                ax.grid(alpha=.2)
                if row==0: ax.set_title(g)
                if col==0: ax.set_ylabel(('5 s average' if est==METHODS[0] else 'Bayesian')+'\n'+unit)
                if row==3: ax.set_xlabel('Time (s)')
                if metric=='actual_weight': ax.set_ylim(.26,1.03)
                if row==0 and col==2: ax.legend(fontsize=8)
        for ext in ('png','pdf'):
            fig.savefig(out/f'{filename}.{ext}',dpi=155)
        plt.close(fig)
    # Primary contrasts with all bootstrap intervals for each window.
    primary=contrasts_table[contrasts_table.contrast=='reactive_minus_measured']
    fig,axes=plt.subplots(2,3,figsize=(13,7),layout='constrained',sharey=True)
    for row,metric in enumerate(METRICS):
        for col,window in enumerate(WINDOWS):
            ax=axes[row,col]
            labels=[]
            for y,(g,est,w) in enumerate(product(GROUPS,METHODS,WEIGHTS)):
                data=primary[(primary.group==g)&(primary.estimator==est)&(primary.level==w)&
                             (primary.window==window)&(primary.metric==metric)].iloc[0]
                c=colors['reactive'] if est==METHODS[0] else colors['measured']
                labels.append(f'{g} / {"avg" if est==METHODS[0] else "Bayes"} / {w}')
                ax.plot([data.ci_low,data.ci_high],[y,y],color=c)
                ax.plot(data.difference,y,'o',color=c,ms=4)
            ax.axvline(0,ls=':',color='black')
            ax.set_yticks(range(len(labels)),labels,fontsize=8)
            ax.set_title(window)
            ax.set_xlabel(('Ball' if row==0 else 'Intent')+' MAE difference (cm)')
    fig.suptitle('Reactive minus measured, independent episode bootstrap (95%)')
    for ext in ('png','pdf'): fig.savefig(out/f'controller_contrasts.{ext}',dpi=155)
    plt.close(fig)


def markdown(out, diag, diffs):
    lines=['# Reactive NMPC 与测量人速度的 NMPC', '',
        '四种估计与权重组合均按 follow 更新目标。每个控制器、组合及行为档有 500 个首回合。'
        '本轮新跑 15 组，另 9 组读取既有 measured 归档。seed 为 2026，每回合上限 30 s。','',
        '表中差值为 reactive 减 measured。误差使用完整首回合的全程 MAE，负值表示 reactive 的误差更低。'
        '成功率采用原生 evaluator，以全部首回合为分母，差值单位为百分点。括号为 2,000 次独立整回合 bootstrap 的描述性 95% 区间。','',
        '|人模型|估计|权重|完整回合 R / M|球误差差值（cm）|估计误差差值（cm）|成功率差值（百分点）|',
        '|---|---|---|---:|---:|---:|---:|']
    def label(e):
        return '5 s 窗口' if e==METHODS[0] else '贝叶斯'
    def formatted(row):
        return f'{row.difference:+.2f} [{row.ci_low:+.2f}, {row.ci_high:+.2f}]'
    primary=diffs[(diffs.contrast=='reactive_minus_measured')&(diffs.window=='entire')]
    for g,e,w in product(GROUPS,METHODS,WEIGHTS):
        select=primary[(primary.group==g)&(primary.estimator==e)&(primary.level==w)].set_index('metric')
        n=diag[(diag.group==g)&(diag.estimator==e)&(diag.weight==w)].set_index('controller').full_30s
        cells=[formatted(select.loc[k]) for k in (*METRICS,'success_pp')]
        lines.append(f'|{g}|{label(e)}|{w}|{n.reactive} / {n.measured}|'+ '|'.join(cells)+'|')
    for metric,title in zip(METRICS,('球误差','估计误差')):
        groups=[]
        for est in METHODS:
            fr=primary[(primary.metric==metric)&(primary.estimator==est)]
            groups.append(f"{label(est)}的 6 个行为档与权重组合中，{int((fr.ci_high<0).sum())} 个的差值区间低于零，"
                          f"{int((fr.ci_low>0).sum())} 个高于零")
        lines+=['',f'就全程{title}而言，'+ '。'.join(groups)+'。']
    lines+=['', '## 调度效果与控制器的关系','',
        '差中差为 reactive 的（raw − full）减 measured 的（raw − full）。负数表示降权在 reactive 下带来的误差变化更有利。','',
        '|人模型|估计|球 MAE 差中差（cm）|估计 MAE 差中差（cm）|','|---|---|---:|---:|']
    for g,e in product(GROUPS,METHODS):
        fr=diffs[(diffs.group==g)&(diffs.estimator==e)&(diffs.contrast=='difference_in_differences')&
                 (diffs.window=='entire')].set_index('metric')
        lines.append(f'|{g}|{label(e)}|'+ '|'.join(formatted(fr.loc[k]) for k in METRICS)+'|')
    lines+=['','下表按控制器给出 raw 相对 full 的全程变化，单位分别为 cm 和百分点。','',
        '|人模型|估计|控制器|球 MAE 差值|估计 MAE 差值|成功率差值|',
        '|---|---|---|---:|---:|---:|']
    for g,e,ctrl in product(GROUPS,METHODS,('reactive','measured')):
        fr=diffs[(diffs.group==g)&(diffs.estimator==e)&(diffs.level==ctrl)&
                 (diffs.contrast=='raw_minus_full')&(diffs.window=='entire')].set_index('metric')
        cells=[formatted(fr.loc[k]) for k in (*METRICS,'success_pp')]
        lines.append(f'|{g}|{label(e)}|{ctrl}|'+ '|'.join(cells)+'|')
    lines+=['','## 各组合的控制与估计结果','',
            '|人模型|控制器|估计|权重|球全程 MAE（cm）|估计全程 MAE（cm）|成功率|早停|求解回退步数|',
            '|---|---|---|---|---:|---:|---:|---:|---:|']
    window_stats=pd.read_csv(out/'windows.csv')
    whole=window_stats[(window_stats.cohort=='complete')&(window_stats.window=='entire')].set_index(KEYS+['metric'])
    for r in diag.itertuples():
        k=(r.controller,r.estimator,r.weight,r.group)
        a,b=[whole.loc[(*k,m),'mean'] for m in METRICS]
        lines.append(f'|{r.group}|{r.controller}|{label(r.estimator)}|{r.weight}|{a:.3f}|{b:.3f}|'
                     f'{r.success_rate:.1%}|{r.early}|{r.fallback_steps}|')
    lines+=['','## 协作轨迹中的人端与无人机速度','',
        '以下按每个首回合的有效前缀计算速度 RMS，再取组均值。表中为 reactive 减 measured，单位 cm/s。'
        '人端 RMS 衡量实际动作幅度。无人机提交与执行 RMS 分别反映控制请求和低层执行。','',
        '|人模型|估计|权重|人端速度差|无人机提交速度差|无人机执行速度差|',
        '|---|---|---|---:|---:|---:|']
    for g,e,w in product(GROUPS,METHODS,WEIGHTS):
        pair=diag[(diag.group==g)&(diag.estimator==e)&(diag.weight==w)].set_index('controller')
        changes=[100*(pair.loc['reactive',field]-pair.loc['measured',field])
                 for field in ('human_rms_m_s','submitted_rms_m_s','executed_rms_m_s')]
        lines.append(f'|{g}|{label(e)}|{w}|'+ '|'.join(f'{v:+.2f}' for v in changes)+'|')
    lines+=['','## 不确定性与实际权重','',
        '窗口经验方差和贝叶斯目标后验方差均以 m² 计。窗口统计描述观测球位置的波动。'
        '目标权重在标准差不超过 12.78 cm 时饱和。实际权重从 0.3 开始，按 0.75 s 时间常数平滑。'
        '下表在各回合有效 follow 步上统计饱和比例，再取回合均值。高权重估计误差用动作前的已发布估计计算，限实际应用权重且求解成功的步。','',
        '|人模型|控制器|估计|目标饱和步占比|首次实际权重 ≥0.9（s，仅达到者）|未达到比例|高权重时估计 MAE（cm）|',
        '|---|---|---|---:|---:|---:|---:|']
    for r in diag[diag.weight=='raw'].itertuples():
        lines.append(f'|{r.group}|{r.controller}|{label(r.estimator)}|{r.target_saturated_fraction:.2%}|'
                     f'{r.mean_first_actual_09_s_if_reached:.2f}|{r.never_actual_09:.1%}|{r.high_weight_intent_mae_cm:.3f}|')
    window_raw=diag[(diag.estimator=='window_average')&(diag.weight=='raw')]
    if (window_raw.target_saturated_fraction==1).all():
        lines+=['','两种控制器、三档行为的所有窗口 raw 组在每个有效 follow 步都请求权重 1。'
                f'实际权重从 0.3 平滑上升，各组首次达到 0.9 的回合均值为 {window_raw.mean_first_actual_09_s_if_reached.mean():.2f} s。'
                f'高权重步的组均估计误差为 {window_raw.high_weight_intent_mae_cm.min():.2f}–'
                f'{window_raw.high_weight_intent_mae_cm.max():.2f} cm。'
                '本次窗口统计主要体现球位置的局部稳定性，raw 与 full 的权重差异集中在启动过程。']
    lines+=['','[完整回合误差轨迹](errors.png) · [权重与输入方差](uncertainty.png) · [三个窗口的控制器差值](controller_contrasts.png)','',
        '首 5 秒、全程、末 5 秒分别按 (0,5]、(0,30]、(25,30] 取样。'
        '窗口表同时给出完整首回合与所有有效前缀的均值、中位数、四分位数、P90 和样本数。'
        '误差轨迹取完整首回合，权重和方差轨迹取所有仍有效的首回合 follow 步。单 seed，区间未做多重比较校正。','',
        '[三窗口误差分布](windows.csv) · [独立整回合差值区间](contrasts.csv) · '
        '[人端与无人机速度 RMS、成功率和回退](diagnostics.csv) · [终止原因](terminations.csv) · [数据来源](sources.csv)','']
    (out/'report_zh.md').write_text('\n'.join(lines),encoding='utf-8')


def generate(output):
    manifest=read_yaml(output/'protocol/manifest.yaml')
    if manifest['status']!='simulations_complete':
        raise ValueError('Comparison requires all 15 audited formal groups')
    episode_frames,window_frames,curve_frames,sources=[],[],[],[]
    for key,row in manifest['identity']['cells'].items():
        record=row if row['historical'] else manifest['attempts'][key][-1]
        directory=output/record['directory']
        if not row['historical'] and (record['status']!='complete' or read_yaml(directory/'archive_audit.yaml')['status']!='passed'):
            raise ValueError(f'Incomplete archive: {directory}')
        if file_digest(directory/'rollout.npz')!=record['archive_sha256']:
            raise ValueError(f'Archive checksum mismatch: {directory}')
        identity={name:row[name] for name in KEYS}
        data=summarize_cell(directory,identity)
        for target,frame in zip((episode_frames,window_frames,curve_frames),data):
            target.append(frame)
        sources.append(dict(**identity,historical=row['historical'],directory=str(directory),
                            rollout_sha256=record['archive_sha256']))
    episodes,windows,curves=map(pd.concat,(episode_frames,window_frames,curve_frames))
    stats,diag=summaries(episodes,windows)
    differences=contrasts(episodes,windows)
    out=output/'comparison'
    out.mkdir(exist_ok=True)
    for fname,df in [('episodes',episodes),('episode_windows',windows),('curves',curves),('sources',pd.DataFrame(sources)),
                     ('windows',stats),('diagnostics',diag),('contrasts',differences),
                     ('terminations',episodes.groupby(KEYS+['terminal_reason']).size().reset_index(name='count'))]:
        df.to_csv(out/(fname+'.csv'),index=False)
    figures(out,curves,differences)
    markdown(out,diag,differences)
    shutil.copy2(Path(__file__),out/'reactive_report.py')
    save_yaml(dict(status='complete',new_episodes=7500,historical_episodes=4500,
                   bootstrap=dict(seed=20261201,replicates=2000,unit='independent whole episodes'),
                   first_episodes=len(episodes),full_30s=int(episodes.full_30s.sum()),
                   report_source_sha256=file_digest(Path(__file__)),
                   artifacts={p.name:file_digest(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!='validation.yaml'}),
              out/'validation.yaml')
    print(f'Wrote {len(diag)} cells and {len(episodes)} first episodes to {out}',flush=True)
