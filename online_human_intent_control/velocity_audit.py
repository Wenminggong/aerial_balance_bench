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
    covariance=a['posterior_covariance'][:-1,:,0,0]
    close(a['policy_velocity_weight_goal_variance'][1:][same],np.maximum(covariance,0)[same],'posterior variance lag',1e-12)
    close(a['policy_velocity_weight_quantiles'][1:][same],a['posterior_quantiles'][:-1][same],'quantile lag',1e-12)
    close(a['policy_velocity_weight_estimate_time_s'][1:][same],a['estimate_time_s'][:-1][same],'timestamp lag',1e-12)
    variance=a['policy_velocity_weight_goal_variance']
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
