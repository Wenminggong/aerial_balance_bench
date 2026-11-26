from __future__ import annotations

import copy
import json

import numpy as np
import pytest
import torch

from online_human_intent_control.config import load_experiment, read_yaml
from online_human_intent_control.velocity_calibration import split_env_ids, fit_training_rows, reliability
from online_human_intent_control.velocity_comparison import bootstrap, episode_rows
from online_human_intent_control.reporting import save_yaml
from online_human_intent_control.velocity_suite import DEFAULT_TEMPLATE, scenario_config, validate_protocol
from online_human_intent_control.velocity_weighting import VelocityWeightCfg, VelocityWeightScheduler, MODES
from test_acados_nmpc_policy import fake_controller, observation
from test_online_human_intent_policy import make_online
from test_velocity_weighting import model_file, policy


def test_calibration_holdout_labels_cannot_change_fit():
    train,holdout=split_env_ids(500)
    assert len(train)==350 and len(holdout)==150
    assert set(train).isdisjoint(holdout)
    assert set(train)|set(holdout)==set(range(500))
    rows=[dict(split='train',raw_confidence=.2,label=0,weight=1),
          dict(split='train',raw_confidence=.8,label=1,weight=1),
          dict(split='holdout',raw_confidence=.2,label=1,weight=999)]
    first=fit_training_rows(rows)
    rows[-1].update(label=0,raw_confidence=.9)
    second=fit_training_rows(rows)
    for a,b in zip(first,second): np.testing.assert_array_equal(a,b)
    stats,bins=reliability([.2,.8],[0,1],[1,1])
    assert stats['brier']==pytest.approx(.04)
    assert stats['ece10']==pytest.approx(.2)
    assert sum(r['count'] for r in bins)==2


def test_protocol_matrix_is_separate_and_fixed(tmp_path):
    template=validate_protocol(DEFAULT_TEMPLATE,tmp_path)
    for stage,expected_count,seed in [('smoke',2,202699),('runs',100,2027)]:
        for mode in MODES:
            cfg=scenario_config(template,tmp_path,mode,'weak',stage)
            assert cfg['env_overrides']['env']['num_envs']==expected_count
            assert cfg['runner']['target_episodes']==expected_count
            assert cfg['seed']==seed
            assert cfg['estimator']['method']=='bayes_continuous'
            assert cfg['control']['strategy']=='follow'
    assert read_yaml(DEFAULT_TEMPLATE)==template  # No accidental mutation by overrides.
    assert 'velocity_weighting' not in load_experiment()['experiment']


def test_smoke_stage_launches_only_weak_but_keeps_all_seven_modes(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from online_human_intent_control import velocity_suite as suite
    (tmp_path/'calibration').mkdir(); (tmp_path/'protocol').mkdir(); (tmp_path/'console').mkdir()
    model=model_file(tmp_path/'calibration')
    payload=json.loads(model.read_text())
    payload['estimator_spec']=load_experiment(DEFAULT_TEMPLATE)['estimator_spec']
    model.write_text(json.dumps(payload))
    launched=[]
    def simulate(args,**kwargs):
        cfg=read_yaml(__import__('pathlib').Path(args[args.index('--config')+1]))
        launched.append((cfg['velocity_weighting']['mode'],cfg['human_group'],cfg['runner']['target_episodes']))
        directory=__import__('pathlib').Path(cfg['logging']['root_dir'])/cfg['logging']['run_name']
        directory.mkdir(parents=True)
        save_yaml({'status':'complete','completed_episodes':2},directory/'run_status.yaml')
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(suite.subprocess,'run',simulate)
    monkeypatch.setattr(suite,'source_manifest',lambda:{})
    manifest={'identity':{'source_sha256':{}},'scenarios':{}}
    suite.run_stage('smoke',DEFAULT_TEMPLATE,read_yaml(DEFAULT_TEMPLATE),tmp_path,manifest,False)
    assert launched==[(mode,'weak',2) for mode in MODES]


def test_missing_and_mismatched_calibration_rejected(tmp_path):
    override={'estimator':{'method':'bayes_continuous'},'control':{'strategy':'follow'},
              'velocity_weighting':{'mode':'calibrated','calibration_file':str(tmp_path/'missing')}}
    with pytest.raises(FileNotFoundError): load_experiment(overrides=override)
    path=model_file(tmp_path)
    override['velocity_weighting']['calibration_file']=str(path)
    with pytest.raises(ValueError,match='estimator spec'): load_experiment(overrides=override)


def test_weighted_unknown_goal_isolation_and_single_commit(monkeypatch):
    a,b=make_online(method='bayes_continuous'),make_online(method='bayes_continuous')
    counts=[0,0]
    for i,p in enumerate((a,b)):
        p.weight_scheduler=VelocityWeightScheduler(VelocityWeightCfg(mode='raw_time'),2,1/60)
        original=p.nmpc.state_predictor.update_after_action
        def wrapper(action,idx=i,update=original):
            counts[idx]+=1
            return update(action)
        monkeypatch.setattr(p.nmpc.state_predictor,'update_after_action',wrapper)
    raw=observation(2,6)
    poisoned=raw.clone(); poisoned[:,b.adapter.positions+b.adapter.velocities]=float('nan')
    for _ in range(8):
        first=a.act(raw,{'human_motion':{'velocity_z':torch.zeros(2)}})
        second=b.act(poisoned,{'human_motion':{'velocity_z':torch.zeros(2)},'hidden_goal':99})
        assert torch.equal(first,second)
        for p in (a,b): p.observe_transition(torch.tensor([.2,.4]),torch.tensor([.03,-.01]))
    assert counts==[8,8]


@pytest.mark.parametrize('delay',[0,4])
def test_runtime_audit_matches_independent_fifo_including_partial_reset(delay):
    p=make_online(method='bayes_continuous')
    p.nmpc=policy(delay)
    p.weight_scheduler=VelocityWeightScheduler(VelocityWeightCfg(mode='time'),2,1/60)
    p.audit_enabled=True
    commands=torch.zeros(2)
    queue=[torch.zeros(2) for _ in range(delay)]
    for k in range(10):
        action=p.act(observation(2,6),{'human_motion':{'velocity_z':torch.zeros(2)}})
        commands+=action[:,0]
        delayed=queue.pop(0) if delay else commands.clone()
        if delay: queue.append(commands.clone())
        snapshot={key:torch.zeros(2) for key in ('pb','vb','theta','omega','drz','vrz','human_vel_z')}
        snapshot.update(command_z=commands.clone(),delayed_command_z=delayed,executed_command_z=delayed.clone())
        p.audit_transition(snapshot)
        p.observe_transition(torch.tensor([.2,.4]),torch.tensor([.03,-.01]))
        if k==4:
            p.reset([0]); commands[0]=0
            for entry in queue: entry[0]=0
    assert p.audit_summary['steps']==10
    assert p.audit_summary['max_command_error']==0
    assert p.audit_summary['max_delay_error']==0
    snapshot['command_z'][0]+=1e-4
    with pytest.raises(RuntimeError,match='command_z mismatch'): p.audit_transition(snapshot)


def synthetic_archive():
    shape=(1800,2)
    names=('sample_valid','episode_id','terminated','truncated','policy_control_active','velocity_weight_weight',
           'step_termination_theta','step_termination_ball','step_termination_task','step_pg','step_pb','estimate',
           'step_command_z','step_executed_command_z','actions','step_vb','acados_nmpc_fallback',
           'velocity_weight_velocity_limited','velocity_weight_applied')
    a={name:np.zeros(shape) for name in names}
    a['sample_valid']=np.ones(shape,dtype=bool)
    a['policy_control_active'][:]=1
    a['velocity_weight_weight'][:]=1
    a['velocity_weight_applied'][:]=1
    a['step_pb'][:,0]=.02
    a['step_pb'][:,1]=.2
    a['sample_valid'][120:,1]=False
    a['episode_id'][120:,1]=1
    a['terminated'][119,1]=1
    a['step_termination_ball'][119,1]=1
    a['truncated'][-1,0]=1
    return a


def test_windows_exclude_autoreset_and_preserve_early_stops():
    cfg=load_experiment(DEFAULT_TEMPLATE)
    episodes,windows=episode_rows(synthetic_archive(),cfg,'full','weak')
    assert [r['full_horizon'] for r in episodes]==[True,False]
    assert episodes[1]['early_stop'] and episodes[1]['reason_ball']
    complete=[r for r in windows if r['full_horizon']]
    assert [r['samples'] for r in complete]==[300,1800,300]
    assert all(r['ball_mae_m']==pytest.approx(.02) for r in complete)
    early=[r for r in windows if not r['full_horizon']]
    assert [r['samples'] for r in early]==[120,120,0]
    assert np.isnan(early[-1]['ball_mae_m'])
    stats=bootstrap([.02,.2],np.random.default_rng(1))
    assert stats['n']==2 and stats['mean']==pytest.approx(.11)
    assert stats['ci_low']==pytest.approx(.02) and stats['ci_high']==pytest.approx(.2)


def test_report_rebuild_discloses_missing_groups_and_keeps_prefix_statistics(tmp_path):
    from online_human_intent_control.velocity_comparison import compare_velocity_suite
    from online_human_intent_control.velocity_weighting import Calibration
    import csv
    (tmp_path/'calibration').mkdir(); (tmp_path/'protocol').mkdir()
    model=model_file(tmp_path/'calibration')
    directory=tmp_path/'runs/full__weak/attempt_001'; directory.mkdir(parents=True)
    data={k:np.tile(v,(1,50)) for k,v in synthetic_archive().items()}
    for key in ('policy_estimate','policy_velocity_weight_raw_confidence','policy_velocity_weight_calibrated_confidence',
                'policy_velocity_weight_goal_std','policy_velocity_weight_width90'):
        data[key]=np.zeros((1800,100))
    np.savez_compressed(directory/'rollout.npz',**data)
    save_yaml(load_experiment(DEFAULT_TEMPLATE),directory/'resolved_config.yaml')
    save_yaml({'status':'complete','completed_episodes':100},directory/'run_status.yaml')
    save_yaml({'constant_success_rate':.5},directory/'benchmark_metrics.yaml')
    save_yaml({'history_preserved':True,'max_command_error':0,'max_delay_error':0,'steps':1800},directory/'command_audit.yaml')
    save_yaml({'calibration_sha256':Calibration(model).sha256,'scenarios':{
        'runs/full__weak':{'attempts':[{'directory':'runs/full__weak/attempt_001'}]}}},tmp_path/'protocol/manifest.yaml')
    compare_velocity_suite(tmp_path)
    assert '完成 1/21' in (tmp_path/'comparison/report_zh.md').read_text()
    with (tmp_path/'comparison/summary.csv').open() as stream:
        rr=list(csv.DictReader(stream))
    all_prefix=next(r for r in rr if r['mode']=='full' and r['group']=='weak' and r['window']=='early'
                    and r['cohort']=='all_prefix' and r['metric']=='ball_mae_m')
    assert float(all_prefix['mean'])==pytest.approx(.11) and int(all_prefix['n'])==100
    assert (tmp_path/'comparison/window_boxplots.pdf').stat().st_size>1000
