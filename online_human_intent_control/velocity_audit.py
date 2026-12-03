"""Independent NumPy audit of saved commands, queue history and causal summaries.

Supports frozen legacy and threshold-based schedules without calling the policy.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import yaml




def file_digest(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def close(a, b, name, atol=1e-6):
    if not np.allclose(a, b, atol=atol, rtol=0):
        raise AssertionError(f'{name}: {np.max(np.abs(a-b))}')


def window_reference(positions, episodes, width):
    """Independent prefix-sum replay, restarting at each environment's episode boundary."""
    p = np.asarray(positions, dtype=np.float64)
    index = np.arange(len(p))[:, None]
    new_episode = np.ones_like(episodes, dtype=bool)
    new_episode[1:] = episodes[1:] != episodes[:-1]
    start = np.maximum.accumulate(np.where(new_episode, index, 0), axis=0)
    start = np.maximum(start, index + 1 - width)
    count = index + 1 - start
    def rolling(values):
        prefix = np.vstack((np.zeros(p.shape[1]), np.cumsum(values, axis=0)))
        return (prefix[1:] - np.take_along_axis(prefix, start, axis=0)) / count
    mean = rolling(p)
    return count, mean, np.maximum(rolling(p*p) - mean**2, 0)


def audit_velocity_archive(directory: Path):
    with np.load(directory/'rollout.npz',allow_pickle=False) as archive:
        a={k:archive[k] for k in archive.files}
    cfg=yaml.safe_load((directory/'resolved_config.yaml').read_text())
    wc=cfg['experiment']['velocity_weighting']
    mode=wc['mode']
    dt=cfg['step_dt']; maximum=cfg['environment']['velocity_interface']['max_velocity']
    limit=cfg['environment']['velocity_interface']['max_acc']*dt
    episode=a['episode_id']; same=episode[1:]==episode[:-1]
    command=a['step_command_z']; action=a['actions'][...,0]
    previous=np.zeros_like(command)
    previous[1:]=np.where(same,command[:-1],0)
    nominal=previous+a['velocity_weight_nominal_increment']
    close(nominal,a['velocity_weight_nominal_command'],'nominal absolute velocity')
    weight=a['velocity_weight_weight']
    active=a['policy_control_active'].astype(bool)
    applied=a['velocity_weight_applied'].astype(bool)
    expected_applied=active & ~a['acados_nmpc_fallback'].astype(bool)
    assert np.array_equal(applied,expected_applied)
    requested=np.where(applied,weight*nominal,nominal)
    close(requested,a['velocity_weight_requested_command'],'requested velocity')
    delta=np.clip(requested-previous,-limit,limit)
    delta=np.where(applied & (weight!=1),delta,a['velocity_weight_nominal_increment'])
    close(delta,action,'submitted increment')
    expected=previous+action
    if maximum>0: expected=np.clip(expected,-maximum,maximum)
    close(expected,command,'environment accumulated command')
    close(command,a['velocity_weight_submitted_command'],'logged final command')
    close(command,a['policy_predictor_command_z'],'predictor command')
    before=a['policy_velocity_weight_queue_before']
    after=a['policy_velocity_weight_queue_after']
    assert np.array_equal(before[:,:,1:],after[:,:,:-1]), 'history entry changed'
    if before.shape[2]:
        assert np.array_equal(after[:,:,-1,0],a['policy_predictor_command_z'])
        close(before[:,:,0,0],a['step_delayed_command_z'],'FIFO execution')
        assert np.array_equal(after[:-1][same],before[1:][same]), 'cross-step history changed'
    else:
        close(command,a['step_delayed_command_z'],'zero-delay execution')
    close(a['policy_estimate'][1:][same],a['estimate'][:-1][same],'estimate lag')
    if cfg['experiment']['estimator']['method'] == 'window_average':
        width = int(np.ceil(cfg['estimator_spec']['seconds']/dt - 1e-9))
        counts, mean, empirical = window_reference(a['step_pb'], episode, width)
        np.testing.assert_array_equal(counts, a['window_count'])
        close(mean, a['window_mean'], 'window mean', 1e-11)
        close(np.clip(mean,0,.7), a['estimate'], 'window published estimate', 1e-11)
        close(empirical, a['window_variance'], 'window population variance', 1e-11)
        close(a['window_std']**2, empirical, 'window standard deviation', 1e-11)
        variance = a['policy_velocity_weight_window_variance']
        close(variance[1:][same], empirical[:-1][same], 'window variance lag', 1e-11)
    else:
        variance = a['policy_velocity_weight_goal_variance']
        if cfg['experiment']['estimator']['method'] == 'bayes_changepoint':
            covariance = a['posterior_goal_variance'][:-1]
            first = np.vstack((np.ones((1, command.shape[1]), dtype=bool), ~same))
            for name in ('posterior_log_predict_stay', 'posterior_log_predict_jump'):
                if not (np.isnan(a[name][first]).all() and np.isfinite(a[name][~first]).all()):
                    raise ValueError(f'Invalid predictive evidence: {name}')
            q, between = a['posterior_jump_probability'], a['posterior_between_variance']
            if not (np.isfinite(a['posterior_goal_variance']).all() and ((q >= 0) & (q <= 1)).all()
                    and ((between >= 0) & (between <= a['posterior_goal_variance'] + 1e-12)).all()):
                raise ValueError('Invalid changepoint mixture summary')
            close(a['estimate'], a['posterior_quantiles'][..., 3], 'published median', 1e-12)
        else:
            covariance = a['posterior_covariance'][:-1,:,0,0]
        close(variance[1:][same],np.maximum(covariance,0)[same],'posterior variance lag',1e-12)
        close(a['policy_velocity_weight_quantiles'][1:][same],a['posterior_quantiles'][:-1][same],'quantile lag',1e-12)
    if 'acados_nmpc_human_velocity_z_used' in a:
        measured = cfg['policy']['human_motion']['enabled']
        expected_human = a['current_human_velocity'] if measured else np.zeros_like(command)
        for field in ('acados_nmpc_human_velocity_z_used','policy_predictor_human_velocity_z_used'):
            np.testing.assert_array_equal(a[field], expected_human.reshape(command.shape))
        meta = yaml.safe_load((directory/'resolved_run.yaml').read_text())
        assert meta['parameter_dimension'] == (6 if measured else 5)
        assert ('human_vel_z' in meta['parameter_fields']) == measured
    close(a['policy_velocity_weight_estimate_time_s'][1:][same],a['estimate_time_s'][:-1][same],'timestamp lag',1e-12)
    raw=np.clip(1-variance/(.7**2/12),0,1)
    close(raw,a['policy_velocity_weight_raw_confidence'],'raw score',1e-12)
    calibrated = np.full_like(raw, np.nan)
    if wc.get('calibration_file'):
        model=json.loads(Path(wc['calibration_file']).read_text())
        calibrated=np.interp(raw,model['x'],model['y'])
        close(calibrated,a['policy_velocity_weight_calibrated_confidence'],'frozen calibration',1e-12)
    previous_weight=np.full(command.shape[1],wc['alpha_min'])
    ticks=np.zeros(command.shape[1],dtype=int)
    gain=-np.expm1(-dt/wc['smoothing_seconds'])
    for k in range(len(command)):
        reset=np.ones(command.shape[1],bool) if k==0 else ~same[k-1]
        previous_weight[reset]=wc['alpha_min']; ticks[reset]=0
        if mode in ('full','constant'):
            w=np.full(command.shape[1],1. if mode=='full' else wc['constant'])
        else:
            ramp=-np.expm1(-ticks*dt/wc['ramp_seconds'])
            confidence=calibrated[k] if mode.startswith('calibrated') else raw[k]
            if mode in ('raw','raw_time'):
                confidence=np.clip(confidence/wc.get('c_full',1.),0,1)
            factor=ramp if mode=='time' else confidence*(ramp if mode.endswith('_time') else 1.)
            target=wc['alpha_min']+(1-wc['alpha_min'])*factor
            close(target,a['policy_velocity_weight_target'][k],'target weight',1e-12)
            w=np.where(ticks==0,wc['alpha_min'],previous_weight+gain*(target-previous_weight))
        expected=np.where(active[k],w,1.)
        close(expected,weight[k],'schedule')
        previous_weight=np.where(active[k],w,previous_weight)
        ticks+=active[k]
    first=a['sample_valid'] & (episode==0)
    n=command.shape[1]
    assert np.all(np.sum(first & (a['terminated']|a['truncated']),axis=0)==1)
    return {'status':'passed','mode':mode,'first_episodes':n,'saved_transitions':int(command.size),
            'first_episode_transitions':int(first.sum()),'audited_steps':len(command),
            'command_atol':1e-6,'history_bitwise_equal':True,'causal_alignment':True,
            'archive_sha256':file_digest(directory/'rollout.npz')}
