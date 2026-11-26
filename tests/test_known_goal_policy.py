from __future__ import annotations

import numpy as np
import torch
import baselines.acados_nmpc_policy as acados
from online_human_intent_control.known_goal import KnownGoalPolicy
from online_human_intent_control.observations import current_human_extras
from online_human_intent_control.reporting import RolloutRecorder, generate_report
from online_human_intent_control.runner import run_loop
from test_online_human_intent_policy import controller
from test_acados_nmpc_policy import fields, make_cfg, observation
from test_online_human_intent_runner import FakeEnv, experiment


def make_policy():
    cfg = make_cfg(predictor=True)
    cfg.human_motion.enabled = True
    nmpc = acados.AcadosNMPCPolicy(cfg, 2, "cpu", 1/60, raw_observation_fields=fields(6))
    return KnownGoalPolicy(nmpc, raw_observation_fields=fields(6), step_dt=1/60)


def test_known_target_starts_immediately_and_keeps_real_preview(controller):
    policy = make_policy()
    raw = observation(2, 6)
    policy.reset()
    policy.act(raw, current_human_extras(torch.tensor([.1, -.2])))
    torch.testing.assert_close(policy.robot_observation, raw)
    assert policy.nmpc.controller.last_parameters is not None
    assert policy.get_state()['policy_control_active'].all()
    assert torch.all(policy.get_state()['policy_activation_time_s'] == 0)
    result = policy.observe_transition(torch.tensor([.31, .32]), torch.zeros(2))
    assert 'estimate' not in result
    policy.reset([0])
    np.testing.assert_array_equal(policy.episode_steps, [0, 1])
    policy.close()


def test_known_goal_runner_retains_terminals_and_no_estimated_goal(controller, tmp_path):
    cfg = experiment()
    cfg['control']['strategy'] = 'known_goal'
    cfg['experiment']['estimator']['method'] = 'none'
    policy = make_policy()
    recorder = RolloutRecorder(2, fields(6), profile='compact')
    outcome = run_loop(FakeEnv(), policy, cfg, recorder)
    data = recorder.arrays()
    assert outcome['status'] == 'complete'
    assert np.isnan(data['estimate']).all()
    assert data['policy_control_active'].all()
    np.testing.assert_allclose(data['policy_robot_target'], data['observations'][:,:,9])
    np.testing.assert_allclose(data['policy_activation_time_s'], 0)
    np.testing.assert_array_equal(data['episode_id'], [[0,0],[0,0],[1,0],[1,0]])
    np.testing.assert_allclose(data['step_pb'][1,0], .22)
    s=generate_report(data,cfg,tmp_path,status=outcome['status'],plots=False)
    assert s['metrics']['intent_full_mae']['valid_episodes']==0
    assert s['metrics']['ball_full_mae']['valid_episodes']==2
