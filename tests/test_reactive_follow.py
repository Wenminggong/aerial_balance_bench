"""Check controller isolation and causal, episode-local empirical variance."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from baselines.acados_nmpc_policy import AcadosNMPCPolicy
from baselines.random_policy import RandomPolicy, RandomPolicyCfg
from online_human_intent_control.config import load_experiment
from online_human_intent_control.policy import OnlineIntentPolicy
from online_human_intent_control.scheduling import TargetScheduleCfg
from online_human_intent_control.velocity_weighting import VelocityWeightCfg
from test_acados_nmpc_policy import fake_controller, fields, make_cfg, observation


def make_policy(estimator, measured):
    cfg = make_cfg(predictor=True)
    cfg.state_predictor.delay_step = 4
    cfg.human_motion.enabled = measured
    nmpc = AcadosNMPCPolicy(cfg, 2, 'cpu', 1/60, raw_observation_fields=fields(6))
    spec = load_experiment(overrides={'estimator':{'method':estimator}})['estimator_spec']
    return OnlineIntentPolicy(nmpc, RandomPolicy(RandomPolicyCfg(seed=42, max_velocity=.1),2,'cpu',1/60),
        method=estimator, spec=spec, schedule_cfg=TargetScheduleCfg(strategy='follow'),
        raw_observation_fields=fields(6), step_dt=1/60, velocity_weighting=VelocityWeightCfg(mode='raw',c_full=.6))


def test_window_population_variance_tracks_published_samples_and_partial_reset():
    p = make_policy('window_average', False)
    obs = observation(2,6)
    histories=[[],[]]
    for k in range(307):
        if k==301:
            p.reset([1])
            histories[1].clear()
        p.act(obs)
        state=p.get_state()
        for i,h in enumerate(histories):
            assert bool(state['policy_control_active'][i]) == bool(h)
            if h:
                assert state['policy_velocity_weight_window_variance'][i] == pytest.approx(np.var(h[-300:]),abs=1e-12)
                if len(h)==1:
                    assert state['policy_velocity_weight_weight'][i] == pytest.approx(.3)
        post=torch.tensor([.3 if k<4 else .2+.003*(k%49), .4+.2*(k%2)])
        result=p.observe_transition(post, torch.zeros(2))
        for i,h in enumerate(histories):
            h.append(float(post[i]))
            assert result['window_count'][i]==min(len(h),300)
            assert result['estimate'][i]==pytest.approx(np.mean(h[-300:]),abs=1e-12)
            assert result['window_variance'][i]==pytest.approx(np.var(h[-300:]),abs=1e-12)


@pytest.mark.parametrize('method',['window_average','bayes_continuous'])
def test_reactive_ignores_action_time_measurement_but_retains_response(method):
    a,b=make_policy(method,False),make_policy(method,False)
    obs=observation(2,6)
    poisoned=obs.clone()
    poisoned[:,b.adapter.positions+b.adapter.velocities]=float('nan')
    for k in range(4):
        first=a.act(obs)
        second=b.act(poisoned,{'human_motion':{'velocity_z':torch.full((2,),float('nan'))}})
        torch.testing.assert_close(first,second,rtol=0,atol=0)
        if k:
            np.testing.assert_array_equal(a.nmpc.controller.last_states,b.nmpc.controller.last_states)
            assert a.nmpc.controller.last_parameters.shape[-1]==5
        a.observe_transition(torch.tensor([.22,.45]),torch.tensor([.05,-.07]))
        b.observe_transition(torch.tensor([.22,.45]),torch.tensor([.05,-.07]) if k<3 else torch.tensor([-.2,.2]))
    identical=np.array_equal(a.scheduler.latest,b.scheduler.latest)
    assert identical == (method=='window_average')


def test_measured_routes_current_measurement_to_predictor_and_horizon():
    p=make_policy('window_average',True)
    obs=observation(2,6)
    for k in range(2):
        h=torch.tensor([.02,-.03])*(k+1)
        p.act(obs,{'human_motion':{'velocity_z':h}})
        assert torch.equal(p.nmpc.state_predictor.human_velocity_z_used,h)
        if k:
            stage=p.nmpc.controller.last_parameters
            assert stage.shape[-1]==6
            np.testing.assert_array_equal(stage[:,:,5],np.broadcast_to(h.numpy()[:,None],stage[:,:,5].shape))
        p.observe_transition(obs[:,0],h)
