"""Rebuild exploratory comparisons from frozen first-episode trajectories."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import digest, read_yaml
from .reporting import save_yaml, write_csv
from .velocity_calibration import GROUPS, reliability
from .velocity_weighting import MODES, Calibration

WINDOWS = {'early': (0.,5.), 'whole': (0.,30.), 'late': (25.,30.)}
ERROR_METRICS = ('ball_mae_m','ball_rmse_m','intent_mae_m','intent_rmse_m')
CONTROL_METRICS = ('submitted_speed_rms','executed_speed_rms','action_rms','command_total_variation',
                   'ball_speed_rms','weight_mean','solver_failure_rate','acceleration_limit_rate',
                   'velocity_limit_rate','weight_application_rate')


def bootstrap(values, rng, replicates=2000):
    """Resample whole episodes independently; never resample individual timesteps."""
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return dict(n=0,mean=np.nan,median=np.nan,p10=np.nan,p90=np.nan,ci_low=np.nan,ci_high=np.nan)
    means = values[rng.integers(0,len(values),size=(replicates,len(values)))].mean(axis=1)
    return dict(n=len(values),mean=float(values.mean()),median=float(np.median(values)),
                p10=float(np.quantile(values,.1)),p90=float(np.quantile(values,.9)),
                ci_low=float(np.quantile(means,.025)),ci_high=float(np.quantile(means,.975)))


def episode_rows(data, resolved, mode, group):
    dt = resolved['step_dt']
    n = data['episode_id'].shape[1]
    windows, episodes = [], []
    for i in range(n):
        valid = (data['episode_id'][:,i] == 0) & data['sample_valid'][:,i]
        indices = np.flatnonzero(valid)
        if not len(indices):
            continue
        # Integer step coordinates avoid float32 boundary errors at 5/25/30 s.
        t = np.arange(1,len(indices)+1)*dt
        def v(key):
            return np.asarray(data[key][valid,i],float).reshape(-1)
        terminated, truncated = bool(v('terminated').any()),bool(v('truncated').any())
        complete = len(indices) == round(30/dt) and truncated and not terminated
        active = v('policy_control_active').astype(bool)
        weights = v('velocity_weight_weight')
        reaches = np.flatnonzero(active & (weights >= .9))
        activation = np.flatnonzero(active)
        first = activation[0] if len(activation) else 0
        episode = dict(mode=mode,group=group,env_id=i,steps=len(indices),duration_s=float(t[-1]),
            full_horizon=complete,terminated=terminated,truncated=truncated,
            early_stop=t[-1] < 30-dt/2,
            reason_theta=bool(v('step_termination_theta').any()),
            reason_ball=bool(v('step_termination_ball').any()),reason_task=bool(v('step_termination_task').any()),
            time_to_09_s=float((reaches[0]-first)*dt) if len(reaches) else np.nan,
            did_not_reach_09=not len(reaches),final_weight=float(weights[-1]))
        episodes.append(episode)
        ball, intent = v('step_pb')-v('step_pg'),v('estimate')-v('step_pg')
        command, executed, action = v('step_command_z'),v('step_executed_command_z'),v('actions')
        change = np.diff(np.r_[0.,command])
        max_delta = resolved['environment']['velocity_interface']['max_acc']*dt
        for name,(lo,hi) in WINDOWS.items():
            select = (t>lo+1e-9) & (t<=hi+1e-9)
            count = int(select.sum())
            row = dict(mode=mode,group=group,env_id=i,window=name,full_horizon=complete,samples=count)
            for label, error in [('ball',ball),('intent',intent)]:
                x = error[select]
                row.update({label+'_mae_m':float(np.mean(abs(x))) if count else np.nan,
                            label+'_rmse_m':float(np.sqrt(np.mean(x*x))) if count else np.nan,
                            label+'_signed_mean_m':float(np.mean(x)) if count else np.nan,
                            label+'_absolute_median_m':float(np.median(abs(x))) if count else np.nan})
            def mean(x): return float(np.mean(x[select])) if count else np.nan
            def rms(x): return float(np.sqrt(mean(x*x)))
            row.update(submitted_speed_rms=rms(command),executed_speed_rms=rms(executed),
                action_rms=rms(action),command_total_variation=float(abs(change[select]).sum()) if count else np.nan,
                ball_speed_rms=rms(v('step_vb')),weight_mean=mean(weights),
                solver_failure_rate=(float(v('acados_nmpc_fallback')[select & active].mean())
                                     if np.any(select & active) else np.nan),
                acceleration_limit_rate=mean(abs(action) >= max_delta-1e-7),
                velocity_limit_rate=mean(v('velocity_weight_velocity_limited')),
                weight_application_rate=mean(v('velocity_weight_applied')))
            windows.append(row)
    return episodes, windows


def trajectory_rows(data, resolved, mode, group, episodes):
    dt = resolved['step_dt']
    valid = data['sample_valid'] & (data['episode_id']==0)
    complete = np.array([r['full_horizon'] for r in episodes])
    ball = abs(data['step_pb']-data['step_pg'])
    intent = abs(data['estimate']-data['step_pg'])
    result = []
    # 0.1 s time bins, preserving all transitions in each bin.
    stride = round(.1/dt)
    for start in range(0,len(valid),stride):
        end = min(start+stride,len(valid))
        row = dict(mode=mode,group=group,time_s=end*dt)
        for cohort, mask in [('all_prefix',valid[start:end]),('complete',valid[start:end]&complete[None,:])]:
            row['samples_'+cohort] = int(mask.sum())
            for key,values in [('ball_mae_m',ball),('intent_mae_m',intent),
                ('weight',data['velocity_weight_weight']),
                ('raw_confidence',data['policy_velocity_weight_raw_confidence']),
                ('calibrated_confidence',data['policy_velocity_weight_calibrated_confidence']),
                ('goal_std_m',data['policy_velocity_weight_goal_std']),
                ('width90_m',data['policy_velocity_weight_width90'])]:
                x = values[start:end][mask]
                row[key+'_'+cohort] = float(np.mean(x)) if len(x) else np.nan
        result.append(row)
    return result


def compare_velocity_suite(output: Path):
    output = Path(output)
    manifest = read_yaml(output/'protocol/manifest.yaml')
    calibration = Calibration(output/'calibration/model.json')
    if calibration.sha256 != manifest['calibration_sha256']:
        raise ValueError('Frozen calibration digest differs')
    destination = output/'comparison'
    destination.mkdir(exist_ok=True)
    episodes, windows, curves, statuses, reliability_rows, calibration_metrics = [],[],[],[],[],[]
    archives = {}
    for mode in MODES:
        for group in GROUPS:
            key = f'runs/{mode}__{group}'
            attempts = manifest['scenarios'].get(key,{}).get('attempts',[])
            status = dict(mode=mode,group=group,status='missing',attempts=len(attempts),episodes=0,
                          full_horizon=0,early_stop=0,native_success_rate=np.nan,solver_failure_rate=np.nan,
                          directory='',archive_sha256='',audit_steps=0)
            if not attempts:
                statuses.append(status)
                continue
            directory = output/attempts[-1]['directory']
            status['directory'] = str(directory.relative_to(output))
            run_status = read_yaml(directory/'run_status.yaml') if (directory/'run_status.yaml').exists() else {}
            status['status'] = run_status.get('status','missing_status')
            if not (directory/'rollout.npz').exists():
                statuses.append(status)
                continue
            resolved = read_yaml(directory/'resolved_config.yaml')
            with np.load(directory/'rollout.npz',allow_pickle=False) as archive:
                data = {k:archive[k] for k in archive.files}
            ep, ww = episode_rows(data,resolved,mode,group)
            status.update(episodes=len(ep),full_horizon=sum(r['full_horizon'] for r in ep),
                          early_stop=sum(r['early_stop'] for r in ep))
            status['archive_sha256'] = digest(directory/'rollout.npz')
            archives[status['directory']] = status['archive_sha256']
            benchmark = read_yaml(directory/'benchmark_metrics.yaml')
            status['native_success_rate'] = benchmark.get('constant_success_rate',np.nan)
            audit = read_yaml(directory/'command_audit.yaml')
            status['audit_steps'] = audit['steps']
            if not audit['history_preserved'] or max(audit['max_command_error'],audit['max_delay_error']) > 1e-6:
                raise ValueError(f'Command audit failed for {key}')
            if status['status'] == 'complete' and (len(ep)!=100 or run_status.get('completed_episodes')!=100):
                raise ValueError(f'Complete group has incorrect cohort size: {key}')
            if status['status'] != 'complete':
                statuses.append(status)
                continue  # Failed attempts are disclosed, never presented as valid performance data.
            status['solver_failure_rate'] = float(np.mean([r['solver_failure_rate'] for r in ww if r['window']=='whole']))
            statuses.append(status)
            episodes.extend(ep); windows.extend(ww)
            curves.extend(trajectory_rows(data,resolved,mode,group,ep))
            mask = data['sample_valid'] & (data['episode_id']==0) & data['policy_control_active'].astype(bool)
            # Equal episode weight despite early termination. No refitting occurs here.
            mass = np.broadcast_to(1/np.maximum(mask.sum(axis=0),1),mask.shape)[mask]
            labels = (abs(data['policy_estimate']-data['step_pg'])<=.02)[mask]
            score = data['policy_velocity_weight_raw_confidence'][mask]
            for kind,prob in [('raw_score_not_probability',score),('calibrated',calibration(score))]:
                metrics,bins = reliability(prob,labels,mass)
                calibration_metrics.append(dict(mode=mode,group=group,kind=kind,samples=len(score),**metrics))
                reliability_rows.extend(dict(mode=mode,group=group,kind=kind,**r) for r in bins)
    write_csv(statuses,destination/'run_status.csv')
    write_csv(episodes,destination/'episodes.csv')
    write_csv(windows,destination/'episode_windows.csv')
    write_csv(curves,destination/'trajectories.csv')
    write_csv(calibration_metrics,destination/'calibration_metrics.csv')
    write_csv(reliability_rows,destination/'reliability.csv')
    rng = np.random.default_rng(20261119)
    summaries, differences, episode_summaries = [],[],[]
    metrics = (*ERROR_METRICS, 'ball_signed_mean_m','intent_signed_mean_m',
               'ball_absolute_median_m','intent_absolute_median_m',*CONTROL_METRICS)
    for group in GROUPS:
        for mode in MODES:
            erows = [r for r in episodes if r['mode']==mode and r['group']==group]
            for metric in ('early_stop','terminated','did_not_reach_09','time_to_09_s','final_weight'):
                episode_summaries.append(dict(mode=mode,group=group,metric=metric,
                    **bootstrap([r[metric] for r in erows],rng)))
            for window in WINDOWS:
                for cohort in ('complete','all_prefix'):
                    selected = [r for r in windows if r['group']==group and r['mode']==mode
                        and r['window']==window and (cohort=='all_prefix' or r['full_horizon'])]
                    for metric in metrics:
                        values = [r[metric] for r in selected]
                        summaries.append(dict(mode=mode,group=group,window=window,cohort=cohort,metric=metric,
                            samples=sum(r['samples'] for r in selected),**bootstrap(values,rng)))
                        if mode=='full' or metric not in ERROR_METRICS:
                            continue
                        reference = [r[metric] for r in windows if r['mode']=='full' and r['group']==group
                            and r['window']==window and (cohort=='all_prefix' or r['full_horizon'])]
                        a,b = np.asarray(values),np.asarray(reference)
                        a,b = a[np.isfinite(a)],b[np.isfinite(b)]
                        delta = (a[rng.integers(0,len(a),(2000,len(a)))].mean(axis=1)
                                 - b[rng.integers(0,len(b),(2000,len(b)))].mean(axis=1)) if len(a) and len(b) else np.array([np.nan])
                        differences.append(dict(mode=mode,group=group,window=window,cohort=cohort,metric=metric,
                            n=len(a),reference_n=len(b),delta_mean=float(a.mean()-b.mean()) if len(a) and len(b) else np.nan,
                            relative_change_pct=float(100*(a.mean()/b.mean()-1)) if len(a) and len(b) and b.mean()!=0 else np.nan,
                            ci_low=float(np.quantile(delta,.025)),ci_high=float(np.quantile(delta,.975))))
    write_csv(summaries,destination/'summary.csv')
    write_csv(differences,destination/'relative_to_full.csv')
    write_csv(episode_summaries,destination/'episode_summary.csv')
    save_yaml(dict(archive_sha256=archives,calibration_sha256=calibration.sha256,
                   analysis_source_sha256=digest(Path(__file__)),bootstrap_replicates=2000,bootstrap_seed=20261119,
                   complete_groups=sum(s['status']=='complete' for s in statuses),
                   note='Whole episodes resampled independently; same seed is not treated as paired.'),destination/'provenance.yaml')
    if episodes:
        _plots(destination,curves,windows,summaries,statuses,reliability_rows)
    _report(destination,statuses,summaries,differences,episode_summaries,calibration_metrics,output)
    print(f'[velocity-comparison] {sum(s["status"]=="complete" for s in statuses)}/21 complete groups: {destination / "report_zh.md"}',flush=True)


def _plots(destination,curves,windows,summaries,statuses,reliability_rows):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    colors = dict(zip(MODES,plt.get_cmap('tab10').colors))
    def finish(fig,name):
        for ext in ('png','pdf'): fig.savefig(destination/f'{name}.{ext}',dpi=180)
        plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(15,7),constrained_layout=True)
    for col,group in enumerate(GROUPS):
        for mode in MODES:
            rr=[r for r in curves if r['group']==group and r['mode']==mode]
            for row,metric in enumerate(('ball_mae_m','intent_mae_m')):
                ax=axes[row,col]
                ax.plot([r['time_s'] for r in rr],[100*r[metric+'_complete'] for r in rr],label=mode,color=colors[mode])
                ax.set(title=group,xlabel='Time (s)',ylabel=f'{metric[:-2]} (cm), full horizon'); ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8); finish(fig,'error_trajectories')
    fig,axes=plt.subplots(3,3,figsize=(16,10),constrained_layout=True)
    for row,group in enumerate(GROUPS):
        for col,window in enumerate(WINDOWS):
            values=[[100*r['ball_mae_m'] for r in windows if r['mode']==mode and r['group']==group
                     and r['window']==window and r['full_horizon']] for mode in MODES]
            ax=axes[row,col]; ax.boxplot(values,labels=MODES,showfliers=True)
            ax.tick_params(axis='x',rotation=45); ax.set(title=f'{group}: {window}',ylabel='Episode ball MAE (cm)')
            ax.grid(axis='y',alpha=.2)
    finish(fig,'window_boxplots')
    fig,axes=plt.subplots(3,3,figsize=(15,10),constrained_layout=True)
    for col,group in enumerate(GROUPS):
        for mode in MODES:
            rr=[r for r in curves if r['group']==group and r['mode']==mode]
            for row,metric in enumerate(('weight','raw_confidence','goal_std_m')):
                ax=axes[row,col]; ax.plot([r['time_s'] for r in rr],[r[metric+'_all_prefix'] for r in rr],label=mode,color=colors[mode])
                ax.set(title=group,xlabel='Time (s)',ylabel=metric+' (valid prefixes)'); ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8); finish(fig,'weight_uncertainty')
    fig,axes=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
    for ax,group in zip(axes,GROUPS):
        ax.plot([0,1],[0,1],'k--',alpha=.4)
        for mode in MODES:
            rr=[r for r in reliability_rows if r['group']==group and r['mode']==mode and r['kind']=='calibrated' and r['count']]
            ax.plot([r['predicted'] for r in rr],[r['observed'] for r in rr],'o-',label=mode,color=colors[mode])
        ax.set(title=group,xlabel='Frozen calibrated confidence',ylabel='Fraction within 2 cm',xlim=(0,1),ylim=(0,1)); ax.grid(alpha=.2)
    axes[0].legend(fontsize=8); finish(fig,'reliability')
    fig,axes=plt.subplots(3,4,figsize=(19,10),constrained_layout=True)
    for row,group in enumerate(GROUPS):
        rr=[next(r for r in statuses if r['mode']==m and r['group']==group) for m in MODES]
        ax=axes[row,0]; xx=np.arange(len(MODES))
        ax.bar(xx-.18,[r['early_stop']/max(r['episodes'],1) for r in rr],width=.36,label='early stop')
        ax.bar(xx+.18,[r['native_success_rate'] for r in rr],width=.36,label='native success')
        ax.set_xticks(xx,MODES); ax.set(title=group,ylabel='Rate'); ax.legend(fontsize=8)
        for col,metric in enumerate(('submitted_speed_rms','action_rms','ball_speed_rms'),1):
            vals=[next(r['mean'] for r in summaries if r['group']==group and r['mode']==mode
                and r['metric']==metric and r['window']=='whole' and r['cohort']=='all_prefix') for mode in MODES]
            axes[row,col].bar(MODES,vals,color=[colors[m] for m in MODES])
            axes[row,col].set(title=group,ylabel=metric)
        for ax in axes[row]: ax.tick_params(axis='x',rotation=45); ax.grid(axis='y',alpha=.2)
    finish(fig,'termination_control')


def _report(destination,statuses,summaries,differences,episode_summaries,calibration_metrics,output):
    def value(group,mode,window,metric='ball_mae_m',cohort='complete'):
        return next(r['mean'] for r in summaries if (r['group'],r['mode'],r['window'],r['metric'],r['cohort'])==(group,mode,window,metric,cohort))
    def delta(group,mode,window):
        a,b=value(group,mode,window),value(group,'full',window)
        return 100*(a/b-1) if b else np.nan
    complete=sum(s['status']=='complete' for s in statuses)
    lines=['# 垂直速度权重调度：100 回合探索性比较','',
        f'完成 {complete}/21 个比较组。每组目标为 100 个首回合，seed=2027；smoke 使用独立 seed=202699，不计入性能比较。',
        '只比较连续贝叶斯 + follow 的七种速度权重方案。校准只读取历史 seed=2026 归档；本次数据未参与拟合。',
        '', '## 统计口径','',
        '窗口严格采用 (0,5]、(0,30]、(25,30] 秒。主表只纳入完整 30 秒且非异常终止的首回合；同时输出所有首回合有效前缀的同口径指标和样本数。',
        '所有均值、分位数和 bootstrap 均以整回合为单位；每组独立重采样 2,000 次形成描述性 95% 区间。相同 seed 不构成严格配对，区间不支持跨 seed 稳健性或多重比较显著性结论。',
        'intent 指标采用物理转移后发布的后验中位数；校准评估采用动作前的估计与置信度。原始评分表示方差收缩程度，不是正确概率。',
        '', '## 完成状态与主误差','',
        '| human | 方案 | 状态 | 完整/首回合 | 早停 | 原生成功率 | 球 MAE 0–5 / 0–30 / 25–30 s (cm) |',
        '|---|---|---|---:|---:|---:|---:|']
    for s in statuses:
        g,m=s['group'],s['mode']
        errors=' / '.join(f'{100*value(g,m,w):.3f}' for w in WINDOWS)
        lines.append(f'| {g} | {m} | {s["status"]} | {s["full_horizon"]}/{s["episodes"]} | {s["early_stop"]} | {100*s["native_success_rate"]:.1f}% | {errors} |')
    lines += ['', '提前终止及失败必须与误差一起判断；幸存回合误差降低本身不足以说明方案更好。失败组不进入性能汇总，其 attempt 和原始现场保留。',
              '', '## 六个关注问题','', '以下百分比为完整回合的均值相对变化；负值表示误差降低。详细区间与有效样本数见 relative_to_full.csv 和 summary.csv。','']
    for g in GROUPS:
        lines += [f'### {g}','',
            f'1. 固定降权 constant 相对 full：早期球 MAE {delta(g,"constant","early"):+.1f}%，全程 {delta(g,"constant","whole"):+.1f}%，末段 {delta(g,"constant","late"):+.1f}%。早期球速度 RMS 为 {value(g,"constant","early","ball_speed_rms"):.4f}，full 为 {value(g,"full","early","ball_speed_rms"):.4f} m/s；该量仅作为运动/振荡的辅助指标。',
            '2. 动态调度与固定降权的全程球 MAE（cm）：'+', '.join(f'{m}={100*value(g,m,"whole"):.3f}' for m in MODES if m!='full')+'。应结合早停、尾部回合及区间判断，不能只按最小均值选赢家。',
            f'3. 不确定性相对纯时间调度：time / raw_time 全程球 MAE = {100*value(g,"time","whole"):.3f} / {100*value(g,"raw_time","whole"):.3f} cm；raw / raw_time = {100*value(g,"raw","whole"):.3f} / {100*value(g,"raw_time","whole"):.3f} cm。',
            f'4. 校准的对应比较：raw / calibrated = {100*value(g,"raw","whole"):.3f} / {100*value(g,"calibrated","whole"):.3f} cm；raw_time / calibrated_time = {100*value(g,"raw_time","whole"):.3f} / {100*value(g,"calibrated_time","whole"):.3f} cm。校准可靠性改善不必然转化为控制性能改善。',
            f'5. 介入不足检查：raw 相对 full 的末段球 MAE {delta(g,"raw","late"):+.1f}%，constant 为 {delta(g,"constant","late"):+.1f}%；结合权重轨迹及未达到 0.9 的比例检查是否长期降权。',
            '6. 均值、中位数、10/90 分位与 bootstrap 区间均已导出；箱线图保留离群点。只有三档同向且早停不增的变化才可描述为本轮较一致的趋势，仍不推广到其他 seed。','']
    lines += ['## 权重与校准适用性','',
              '| human | 方案 | 最终权重均值 | 未达到 0.9 | 达到 0.9 的时间均值 (s，仅达到者) | 新轨迹 Brier / ECE10 |',
              '|---|---|---:|---:|---:|---:|']
    for g in GROUPS:
        for m in MODES:
            def es(metric): return next(r['mean'] for r in episode_summaries if r['group']==g and r['mode']==m and r['metric']==metric)
            cm=next((r for r in calibration_metrics if r['group']==g and r['mode']==m and r['kind']=='calibrated'),{})
            lines.append(f'| {g} | {m} | {es("final_weight"):.3f} | {100*es("did_not_reach_09"):.1f}% | {es("time_to_09_s"):.2f} | {cm.get("brier",np.nan):.3f} / {cm.get("ece10",np.nan):.3f} |')
    historical=output/'calibration/metrics.csv'
    lines += ['', f'历史留出基准见 `{historical.relative_to(output)}`；新轨迹可靠性使用各回合等权。本次仅诊断控制分布变化，不重新拟合校准器，也不重跑选择参数。',
              '', '## 文件与复现','',
              '`episodes.csv` / `episode_windows.csv` 保存逐回合指标，`summary.csv` 保存均值、中位数、分位数、95% 区间及样本数；`relative_to_full.csv` 保存独立 bootstrap 的误差差值与区间。',
              '`run_status.csv` 明确每个组的状态、回合数和归档哈希。`trajectories.csv` 与 `reliability.csv` 对应误差、权重、不确定性与可靠性图。所有图同时提供 PNG/PDF。',
              '`protocol/` 保存参数和源码快照，`calibration/model.json` 保存冻结节点与来源，`runs/` 保存逐步原始轨迹。用 `scripts/velocity_weighting_suite.py --stage analyze --output <本目录>` 可重建分析。',
              '', '结论范围：100 回合、单 seed 的探索性趋势。本轮不包含新的 500 回合实验。']
    (destination/'report_zh.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
