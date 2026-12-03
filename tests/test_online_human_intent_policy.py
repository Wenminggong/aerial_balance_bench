from __future__ import annotations

from collections import deque

import numpy as np
import pytest
import torch

import baselines.acados_nmpc_policy as acados
from baselines.random_policy import RandomPolicy, RandomPolicyCfg
from online_human_intent_control.config import load_experiment
from online_human_intent_control.observations import ObservationAdapter, current_human_extras
from online_human_intent_control.policy import OnlineIntentPolicy
from online_human_intent_control.scheduling import TargetScheduleCfg, TargetScheduler
from refine_offline_human_intent_estimation.data import ObservableStep
from refine_offline_human_intent_estimation.registry import create
from test_acados_nmpc_policy import FakeController, fields, make_cfg, observation


class CountingController(FakeController):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = 0

    def solve(self, *args):
        self.calls += 1
        return super().solve(*args)


@pytest.fixture
def controller(monkeypatch):
    CountingController.next_action = None
    CountingController.next_status = None
    CountingController.raise_on_solve = False
    monkeypatch.setattr(acados, "AcadosNMPCController", CountingController)


def make_online(method="window_average", strategy="follow", wait=.05):
    cfg = make_cfg(predictor=True)
    cfg.state_predictor.delay_step = 4
    cfg.human_motion.enabled = True
    nmpc = acados.AcadosNMPCPolicy(cfg, 2, "cpu", 1 / 60, raw_observation_fields=fields(6))
    hover = RandomPolicy(RandomPolicyCfg(seed=42, max_velocity=.1), 2, "cpu", 1 / 60)
    spec = load_experiment(overrides={"estimator": {"method": method}})["estimator_spec"]
    return OnlineIntentPolicy(nmpc, hover, method=method, spec=spec,
        schedule_cfg=TargetScheduleCfg(strategy=strategy, wait_seconds=wait),
        raw_observation_fields=fields(6), step_dt=1 / 60)


@pytest.mark.parametrize("mode,expected", [("latest", .4), ("mean", .3)])
def test_wait_threshold_window_and_freeze(mode, expected):
    scheduler = TargetScheduler(TargetScheduleCfg(wait_seconds=.21, freeze_mode=mode,
                                                  freeze_window_seconds=.2), 1, .1)
    for value in (.1, .2):
        scheduler.publish(np.array([value]))
        target, active = scheduler.reference(np.array([.6]))
        assert not active[0]
        assert target[0] == .6
    scheduler.publish(np.array([.4]))
    target, active = scheduler.reference(np.array([.6]))
    assert active[0]
    assert target[0] == pytest.approx(expected)
    assert scheduler.activation_time[0] == pytest.approx(.3)
    scheduler.publish(np.array([.7]))
    assert scheduler.reference(np.array([.6]))[0][0] == pytest.approx(expected)


def test_follow_first_frame_partial_reset_and_no_activation_without_action():
    scheduler = TargetScheduler(TargetScheduleCfg(strategy="follow"), 2, .1)
    assert not scheduler.reference(np.array([.2, .3]))[1].any()
    scheduler.publish(np.array([.4, .5]))
    assert not scheduler.active.any()  # Terminal publish alone must not count as takeover.
    np.testing.assert_allclose(scheduler.reference(np.array([.2, .3]))[0], [.4, .5])
    scheduler.reset([0])
    np.testing.assert_array_equal(scheduler.steps, [0, 1])
    scheduler.publish(np.array([.2, .6]))
    np.testing.assert_allclose(scheduler.reference(np.array([.2, .3]))[0], [.2, .6])
    np.testing.assert_allclose(scheduler.activation_time, [.1, .1])
    zero_wait = TargetScheduler(TargetScheduleCfg(wait_seconds=0), 1, .1)
    assert not zero_wait.reference(np.array([.2]))[1][0]
    zero_wait.publish(np.array([.25]))
    assert zero_wait.reference(np.array([.2]))[0][0] == .25


@pytest.mark.parametrize("method", ["window_average", "bayes_continuous", "bayes_changepoint"])
@pytest.mark.parametrize("strategy", ["follow", "wait_then_hold"])
def test_hidden_goals_and_preview_cannot_change_actions(controller, method, strategy):
    first, second = make_online(method, strategy), make_online(method, strategy)
    first.reset()
    second.reset()
    raw = observation(2, 6)
    poisoned = raw.clone()
    adapter = first.adapter
    poisoned[:, adapter.positions + adapter.velocities] = float("nan")
    extras = current_human_extras(torch.tensor([.02, -.03]))
    extras["benchmark"] = {"goal": -999}
    for k in range(5):
        a = first.act(raw, extras)
        b = second.act(poisoned, extras)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(first.robot_observation, second.robot_observation)
        assert torch.all(first.robot_observation[:, adapter.velocities] == 0)
        for policy in (first, second):
            policy.observe_transition(torch.tensor([.31 + .001*k, .45 - .001*k]), torch.tensor([.03, -.02]))
        np.testing.assert_allclose(first.scheduler.latest, second.scheduler.latest)
    assert torch.isnan(poisoned[:, adapter.positions]).all()  # No mutation of env observations.


@pytest.mark.parametrize("method", ["window_average", "bayes_continuous"])
def test_stream_matches_offline_transition_api_including_partial_reset(controller, method):
    policy = make_online(method)
    spec = load_experiment(overrides={"estimator": {"method": method}})["estimator_spec"]
    offline = create(method, 2, 1/60, spec)
    raw = observation(2, 6)
    for k in range(8):
        if k == 4:
            policy.reset([0])
            offline.reset([0])
        raw[:, 0] = torch.tensor([.2 + .001*k, .5 - .002*k])
        raw[:, 1] = torch.tensor([.06, -.12])
        pre = policy.adapter.before(raw)
        post = torch.tensor([.21 + .001*k, .48 - .002*k])
        human = torch.tensor([.05 + .001*k, -.03 + .002*k])
        policy.act(raw, current_human_extras(human))
        streamed = policy.observe_transition(post, human)
        reference = offline.update(ObservableStep(pre[:, 0], pre[:, 1], pre[:, 2],
            post.numpy().astype(float), human.numpy().astype(float), np.ones(2, bool)))
        np.testing.assert_allclose(streamed["estimate"], reference.estimate, rtol=0, atol=1e-12)
        if method == "bayes_continuous":
            np.testing.assert_allclose(streamed["posterior_statistics"], reference.diagnostics["statistics"], atol=1e-12)
        if k == 0 and method == "window_average":
            np.testing.assert_allclose(streamed["estimate"], post.numpy())
        if k == 0 and method == "bayes_continuous":
            np.testing.assert_allclose(streamed["estimate"], [.35, .35], atol=1e-10)


def test_external_actions_keep_command_and_four_step_delay_across_handoff(controller):
    policy = make_online().nmpc
    raw = observation(2, 6)
    extras = current_human_extras(torch.tensor([.03, -.02]))
    commands = np.zeros(2)
    queue = deque([np.zeros(2) for _ in range(4)], maxlen=4)
    for k in range(7):
        mask = torch.tensor([k >= 5, k >= 6])
        external = torch.tensor([[.003], [-.004]])
        action = policy.act(raw, extras, control_mask=mask, external_actions=external)
        expected = np.where(mask.numpy(), .02, external[:, 0].numpy())
        commands += expected
        queue.append(commands.copy())
        np.testing.assert_allclose(action[:, 0], expected, atol=1e-8)
        np.testing.assert_allclose(policy.state_predictor.command_z[:, 0], commands, atol=1e-8)
        np.testing.assert_allclose(policy.state_predictor.get_pending_commands()[:, :, 0], np.array(queue), atol=1e-8)
        if k < 5:
            assert policy.controller.calls == 0
            assert policy.solver_status.tolist() == [-2, -2]
            assert policy.fallback.tolist() == [0, 0]
        if k == 5:
            np.testing.assert_allclose(policy.controller.last_states[:, 4], commands - expected, atol=1e-8)
            assert policy.controller.reset_calls[-1] == [0]
    assert policy.controller.reset_calls[-1] == [1]
    assert policy.controller.calls == 2
    policy.reset([0])
    assert policy.state_predictor.command_z[0, 0] == 0
    assert policy.state_predictor.command_z[1, 0] != 0
    assert torch.all(policy.state_predictor.get_pending_commands()[:, 0] == 0)


def test_mixed_solver_failure_preserves_external_action(controller):
    policy = make_online().nmpc
    CountingController.raise_on_solve = True
    action = policy.act(observation(2, 6), current_human_extras(torch.zeros(2)),
                        control_mask=torch.tensor([True, False]), external_actions=torch.tensor([[.01], [-.02]]))
    torch.testing.assert_close(action, torch.tensor([[0.], [-.02]]))
    assert policy.fallback.tolist() == [1, 0]
    assert policy.solver_status.tolist() == [-1, -2]
    with pytest.raises(ValueError, match="external_actions"):
        policy.act(observation(2, 6), control_mask=torch.zeros(2, dtype=torch.bool))


@pytest.mark.parametrize("method", ["window_average", "bayes_continuous"])
def test_fifty_second_synthetic_measurement_stream(method):
    dt = 1/60
    spec = load_experiment(overrides={"estimator": {"method": method}})["estimator_spec"]
    estimator = create(method, 1, dt, spec)
    scheduler = TargetScheduler(TargetScheduleCfg(), 1, dt)
    response = 0.
    rho = np.exp(-dt/.3)
    for k in range(3000):
        t = k*dt
        p = .35 + .1*np.sin(t)
        v = .1*np.cos(t)
        response = rho*response + (1-rho)*(.3*(p-.25) + v)
        sample = ObservableStep(np.array([p]), np.array([v]), np.array([0.]),
            np.array([.35 + .1*np.sin(t+dt)]), np.array([response]), np.ones(1, bool))
        result = estimator.update(sample)
        scheduler.publish(result.estimate)
        scheduler.reference(np.array([p]))
    assert scheduler.steps[0] == 3000
    assert scheduler.activation_time[0] == pytest.approx(5)
    assert np.isfinite(result.estimate).all()
    if method == "bayes_continuous":
        assert estimator.stats[0].count == 2999
        assert np.isfinite(result.diagnostics["quantiles"]).all()
