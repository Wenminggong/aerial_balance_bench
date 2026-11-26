from __future__ import annotations

import json
from collections import deque

import numpy as np
import pytest
import torch

import baselines.acados_nmpc_policy as acados
from online_human_intent_control.config import load_experiment
from online_human_intent_control.reporting import RolloutRecorder
from online_human_intent_control.velocity_weighting import (
    MODES, PRIOR_VARIANCE, Calibration, VelocityWeightCfg, VelocityWeightScheduler,
    fit_isotonic, raw_confidence,
)
from test_acados_nmpc_policy import FakeController, fields, make_cfg, observation, fake_controller
from test_online_human_intent_policy import make_online


def model_file(tmp_path):
    p = tmp_path/'model.json'
    p.write_text(json.dumps(dict(schema_version=1,feature='prior_variance_reduction',
        prior_variance=PRIOR_VARIANCE,epsilon_m=.02,x=[0,.5,1],y=[.1,.8,1])))
    return p


def test_weighted_pava_ties_and_interpolation(tmp_path):
    x,y = fit_isotonic([0, .5, .5, 1], [1,0,1,0], [1,1,3,1])
    np.testing.assert_allclose(y, 4/6)
    assert np.all(np.diff(x)>0)
    c = Calibration(model_file(tmp_path))
    np.testing.assert_allclose(c([-.1,.25,.75,2]), [.1,.45,.9,1])
    with pytest.raises(ValueError): fit_isotonic([0],[1],[0])


@pytest.mark.parametrize('mode',MODES)
def test_schedule_bounds_initial_value_and_partial_reset(mode,tmp_path):
    cfg=VelocityWeightCfg(mode=mode,calibration_file=str(model_file(tmp_path)))
    scheduler=VelocityWeightScheduler(cfg,2,1/60)
    covariance=np.zeros((2,3,3)); covariance[:,0,0]=[0,PRIOR_VARIANCE]
    scheduler.publish({'covariance':covariance,'quantiles':np.zeros((2,7))},np.ones(2))
    first=scheduler.select([True,True])
    np.testing.assert_allclose(first,1 if mode=='full' else .5 if mode=='constant' else .3)
    for _ in range(1800): result=scheduler.select([True,True])
    assert np.all((result>=0)&(result<=1))
    if mode not in ('full','constant'): assert result[0]>.99
    preserved=scheduler.alpha[1]
    scheduler.reset([0])
    assert scheduler.active_steps[0]==0 and scheduler.alpha[0]==.3
    assert scheduler.alpha[1]==preserved
    assert scheduler.select([False,True])[0]==1


def test_variance_and_config_validation(tmp_path):
    np.testing.assert_allclose(raw_confidence([PRIOR_VARIANCE,0,-1e-12]),[0,1,1])
    for bad in (-1e-4,np.nan,np.inf):
        with pytest.raises(ValueError): raw_confidence([bad])
    for kwargs in ({'mode':'unknown'},{'alpha_min':-1},{'smoothing_seconds':0},{'mode':'calibrated'}):
        with pytest.raises(ValueError): VelocityWeightCfg(**kwargs)
    cfg=load_experiment(overrides={'estimator':{'method':'bayes_continuous'},'control':{'strategy':'follow'},
        'velocity_weighting':{'mode':'time'},'runner':{'archive_profile':'weighted'}})
    assert cfg['experiment']['velocity_weighting']['alpha_min']==.3
    with pytest.raises(ValueError,match='requires bayes'):
        load_experiment(overrides={'velocity_weighting':{'mode':'time'}})


@pytest.mark.parametrize('value', [0, -.1, 1.1, np.nan, np.inf, True])
def test_invalid_full_control_threshold(value):
    with pytest.raises(ValueError, match='c_full'):
        VelocityWeightCfg(mode='raw', c_full=value)


@pytest.mark.parametrize('minimum', [0., .3])
def test_raw_floor_threshold_smoothing_and_reset(minimum):
    cfg = VelocityWeightCfg(mode='raw', alpha_min=minimum, c_full=.6)
    s = VelocityWeightScheduler(cfg, 4, 1/60)
    covariance = np.zeros((4, 3, 3))
    covariance[:, 0, 0] = PRIOR_VARIANCE * np.array([1., .7, .4, .1])
    s.publish({'covariance': covariance, 'quantiles': np.zeros((4, 7))}, np.zeros(4))
    np.testing.assert_array_equal(s.select(np.ones(4, bool)), np.full(4, minimum))
    target = minimum + (1-minimum)*np.array([0., .5, 1., 1.])
    np.testing.assert_allclose(s.target, target)
    np.testing.assert_allclose(s.select(np.ones(4, bool)), minimum-np.expm1(-1/60/.75)*(target-minimum))
    for _ in range(1800):
        s.select(np.ones(4, bool))
    np.testing.assert_allclose(s.alpha, target, atol=1e-12)
    previous = s.alpha.copy()
    s.reset([1])
    assert s.select(np.ones(4, bool))[1] == minimum
    np.testing.assert_allclose(s.alpha[[0, 2, 3]], previous[[0, 2, 3]])
    covariance[:, 0, 0] = PRIOR_VARIANCE
    s.publish({'covariance': covariance, 'quantiles': np.zeros((4, 7))}, np.ones(4))
    s.select(np.ones(4, bool))
    assert s.alpha[2] < previous[2]  # Worsening uncertainty can reduce authority.


def test_full_control_threshold_preserves_default_raw_and_other_modes():
    for mode in ('raw', 'raw_time'):
        a = VelocityWeightScheduler(VelocityWeightCfg(mode=mode), 1, 1/60)
        b = VelocityWeightScheduler(VelocityWeightCfg(mode=mode, c_full=1.), 1, 1/60)
        for score in np.linspace(0., 1., 50):
            a.score[:] = b.score[:] = score
            np.testing.assert_array_equal(a.select([True]), b.select([True]))
    with pytest.raises(ValueError, match='only applies'):
        VelocityWeightCfg(mode='time', c_full=.6)


def policy(delay=4, maximum=0):
    cfg=make_cfg(predictor=True)
    cfg.state_predictor.delay_step=delay
    cfg.constraints.max_velocity=maximum
    cfg.state_predictor.max_velocity=maximum
    return acados.AcadosNMPCPolicy(cfg,2,'cpu',1/60,raw_observation_fields=fields(6))


@pytest.mark.parametrize('delay',[0,4])
def test_weighting_absolute_command_preserves_history_and_limits(delay):
    p=policy(delay)
    old=np.zeros(2,dtype=np.float32)
    queue=deque([old.copy() for _ in range(delay)],maxlen=delay or None)
    for weight in ([1,1],[1,1],[.5,.2],[0,1],[1,.3],[.2,.8]):
        before=p.state_predictor.get_pending_commands()
        action=p.act(observation(2,6),command_weight=torch.tensor(weight)[:,None])
        wanted=np.asarray(weight,dtype=np.float32)*(old+np.float32(.02))
        delta=np.clip(wanted-old,-5/60,5/60)
        delta=np.where(np.asarray(weight)==1,np.float32(.02),delta)
        np.testing.assert_allclose(action[:,0],delta,atol=1e-8,rtol=0)
        old=old+delta
        np.testing.assert_allclose(p.state_predictor.command_z[:,0],old,atol=1e-8,rtol=0)
        if delay:
            after=p.state_predictor.get_pending_commands()
            assert torch.equal(before[1:],after[:-1])
            queue.append(old.copy())
            np.testing.assert_allclose(after[:,:,0],np.array(queue),atol=1e-8,rtol=0)
    p.reset([0])
    assert p.state_predictor.command_z[0]==0
    assert p.state_predictor.command_z[1]!=0


def test_identity_weight_is_bitwise_and_invalid_does_not_commit():
    first,second=policy(),policy()
    for _ in range(20):
        a=first.act(observation(2,6))
        b=second.act(observation(2,6),command_weight=torch.ones(2,1))
        assert torch.equal(a,b)
        assert torch.equal(first.state_predictor.command_queue,second.state_predictor.command_queue)
    old=first.state_predictor.command_queue.clone()
    for value in (torch.ones(2),torch.full((2,1),float('nan')),torch.full((2,1),1.1)):
        with pytest.raises(ValueError,match='command_weight'):
            first.act(observation(2,6),command_weight=value)
        assert torch.equal(old,first.state_predictor.command_queue)


def test_failure_and_external_actions_bypass_weighting():
    p=policy()
    p.act(observation(2,6))
    FakeController.next_status=np.array([1,0])
    a=p.act(observation(2,6),control_mask=torch.tensor([True,False]),
        external_actions=torch.tensor([[.01],[-.02]]),command_weight=torch.zeros(2,1))
    torch.testing.assert_close(a,torch.tensor([[0.],[-.02]]),rtol=0,atol=0)
    assert not p.command_weight_state['applied'].any()


def test_positive_and_negative_speed_caps():
    p=policy(maximum=.025)
    FakeController.next_action=np.array([[.08],[-.08]])
    for _ in range(3):
        a=p.act(observation(2,6),command_weight=torch.full((2,1),.5))
        assert torch.all(a.abs()<=5/60)
        assert torch.all(p.state_predictor.command_z.abs()<=.025)


def test_causal_posterior_and_terminal_partial_reset():
    p=make_online(method='bayes_continuous')
    p.weight_scheduler=VelocityWeightScheduler(VelocityWeightCfg(mode='raw'),2,1/60)
    raw=observation(2,6)
    for k in range(3):
        previous=p.weight_scheduler.variance.copy()
        p.act(raw,{'human_motion':{'velocity_z':torch.zeros(2)}})
        np.testing.assert_array_equal(p.get_state()['policy_velocity_weight_goal_variance'],previous)
        p.observe_transition(torch.tensor([.2,.4]),torch.tensor([.03,-.02]))
    before=p.weight_scheduler.variance[1]
    p.reset([0])
    assert p.weight_scheduler.variance[0]==PRIOR_VARIANCE
    assert p.weight_scheduler.variance[1]==before


def test_weighted_archive_is_additive():
    row={'observations':np.zeros((2,20)), 'velocity_weight_requested_command':np.ones(2),
         'posterior_covariance':np.zeros((2,3,3)), 'unused':np.ones(2)}
    compact=RolloutRecorder(2,tuple(map(str,range(20))),profile='compact')
    weighted=RolloutRecorder(2,tuple(map(str,range(20))),profile='weighted')
    compact.append(row); weighted.append(row)
    assert 'velocity_weight_requested_command' not in compact.arrays()
    assert 'velocity_weight_requested_command' in weighted.arrays()
    assert 'unused' not in weighted.arrays()
    assert weighted.arrays()['observations'].shape==(1,2,11)
