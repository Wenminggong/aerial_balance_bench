"""Stage alignment, Oracle lifecycle and legacy compatibility of human previews."""
from __future__ import annotations

import ast
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

import baselines.acados_nmpc_core as core
import baselines.acados_nmpc_policy as policy_module
from test_acados_human_motion import predictor
from test_acados_nmpc_core import make_cfg
from test_acados_nmpc_policy import FakeController, fields, observation, make_cfg as policy_cfg
from test_sine_human_behavior import sine_model, prepare


def make_policy(monkeypatch, method, delay=4, horizon=2):
    FakeController.next_action = FakeController.next_status = None
    FakeController.raise_on_solve = False
    monkeypatch.setattr(policy_module, "AcadosNMPCController", FakeController)
    cfg = policy_cfg(predictor=True)
    cfg.state_predictor.delay_step = delay
    cfg.solver.n_horizon = horizon
    cfg.solver.qp_solver_cond_N = min(2, horizon)
    cfg.human_motion.enabled = method != "reactive"
    cfg.human_motion.method = method if method != "reactive" else "measured_velocity"
    return policy_module.AcadosNMPCPolicy(cfg, 2, "cpu", 1/60, raw_observation_fields=fields(delay+horizon))


@pytest.mark.parametrize("solver", ["euler", "rk4"])
@pytest.mark.parametrize("tau", [0., .187])
def test_sequence_constant_equivalence_and_endpoint_derivatives(solver, tau):
    cfg = make_cfg()
    pred = predictor(cfg, solver=solver, tau=tau)
    other = deepcopy(pred)
    obs = observation(2, 4)[:, :11]
    for a in [.01, -.02, .03, -.01]:
        action = torch.tensor([[a], [-a]])
        pred.update_after_action(action)
        other.update_after_action(action)
    constant = torch.tensor([.04, -.03])
    expected = other.predict(obs, human_velocity_z=constant).clone()
    torch.testing.assert_close(pred.predict(obs, human_velocity_sequence=constant[:, None].expand(-1, 5)), expected, rtol=0, atol=0)
    sequence = torch.tensor([[.01, .02, -.03, .04, .07], [-.01, -.02, .03, -.04, -.06]])
    result = pred.predict(obs, human_velocity_sequence=sequence).clone()
    derivatives = pred._derivatives(result[:, 0], result[:, 1], result[:, 3], result[:, 7], sequence[:, -1])
    torch.testing.assert_close(result[:, 2], derivatives[:, 1], rtol=0, atol=0)
    torch.testing.assert_close(result[:, 4], derivatives[:, 2], rtol=0, atol=0)
    if solver == "rk4":
        cfg.human_motion.enabled = True
        x = np.c_[obs[:, [0, 1, 3, 7]].numpy(), np.zeros(2)]
        for j, command in enumerate(pred.get_pending_commands().numpy()[..., 0]):
            x[:, 4] = command
            params = np.tile([.35, 0., tau, .86, -.0035, 0.], (2, 1))
            params[:, 5] = sequence[:, j]
            x = core.discrete_dynamics_numpy(x, np.zeros((2, 1)), params, cfg)
        np.testing.assert_allclose(result[:, [0, 1, 3, 7]], x[:, :4], atol=1e-7)


def test_sequence_validation_no_stale_input():
    pred = predictor(make_cfg())
    obs = observation(2, 4)[:, :11]
    for invalid in [torch.ones(2, 4), torch.full((2, 5), float("nan")), [[1.]*5]*2, torch.ones(2, 5, dtype=torch.complex64)]:
        with pytest.raises((ValueError, TypeError)):
            pred.predict(obs, human_velocity_sequence=invalid)
    with pytest.raises(ValueError, match="only one"):
        pred.predict(obs, human_velocity_sequence=torch.ones(2, 5), human_velocity_z=torch.zeros(2))
    pred.predict(obs, human_velocity_sequence=torch.ones(2, 5)*.01)
    result = pred.predict(obs).clone()
    baseline = predictor(make_cfg()).predict(obs)
    torch.testing.assert_close(result, baseline, rtol=0, atol=0)


@pytest.mark.parametrize("delay", [0, 1, 4])
@pytest.mark.parametrize("horizon", [1, 5, 30])
def test_oracle_offsets_stages_and_pure_parameter_input(monkeypatch, delay, horizon):
    policy = make_policy(monkeypatch, "oracle_sine", delay, horizon)
    offsets = policy.human_velocity_preview_offsets_s
    wave = sine_model(n=2, human_sine_phase_rad_range=(.6, .6))
    preview = wave.preview_velocity_command(offsets)
    section = {"velocity_z": torch.tensor([.02, -.02]), "velocity_command_preview": preview, "preview_offsets_s": offsets}
    policy.act(observation(2, delay+horizon), {"human_motion": section})
    np.testing.assert_array_equal(policy.controller.last_parameters[..., 5], preview[:, delay:])
    torch.testing.assert_close(policy.human_velocity_z_used, preview[:, 0], rtol=0, atol=0)
    # Ignore the just-enqueued action when comparing the pre-action predicted state.
    fresh = make_policy(monkeypatch, "oracle_sine", delay, horizon)
    predicted = fresh.state_predictor.predict(observation(2, delay+horizon)[:, :11], human_velocity_sequence=preview[:, :delay+1])
    np.testing.assert_allclose(policy.controller.last_states[:, :4], predicted[:, [0, 1, 3, 7]], atol=1e-7)
    preview.fill_(999)
    offsets.fill_(999)
    assert policy.human_velocity_preview.max() < .1
    assert policy.human_velocity_preview_offsets_s[0] == 0
    before = policy.human_velocity_preview[1].clone()
    policy.reset([0])
    assert policy.human_velocity_preview[0].count_nonzero() == 0
    torch.testing.assert_close(policy.human_velocity_preview[1], before, rtol=0, atol=0)
    policy.to("cpu")


def helper(name):
    path = Path(__file__).parents[1] / "scripts/acados_nmpc_unified_eval.py"
    node = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == name)
    scope = {"Any": Any}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    return scope[name]


def test_runner_preview_reset_and_method_isolation(monkeypatch):
    policy = make_policy(monkeypatch, "oracle_sine")
    model = sine_model(n=2, human_sine_phase_rad_range=(.6, .6))
    calls = []
    def preview(offsets):
        calls.append(offsets.clone())
        return model.preview_velocity_command(offsets)
    env = SimpleNamespace(robustness=SimpleNamespace(
        get_state=lambda: {"human_vel_z": torch.zeros(2)}, get_human_velocity_command_preview=preview))
    extras_fn = helper("_policy_extras")
    old = extras_fn({}, env, True, method="oracle_sine", preview_offsets_s=policy.human_velocity_preview_offsets_s)
    for _ in range(3):
        prepare(model)
        for _ in range(3):
            model.advance_substep()
    before_reset = model.preview_velocity_command(policy.human_velocity_preview_offsets_s)
    model.reset([0], torch.zeros(2))
    current = extras_fn({}, env, True, method="oracle_sine", preview_offsets_s=policy.human_velocity_preview_offsets_s)
    torch.testing.assert_close(current["human_motion"]["velocity_command_preview"][0], old["human_motion"]["velocity_command_preview"][0])
    torch.testing.assert_close(current["human_motion"]["velocity_command_preview"][1], before_reset[1])
    assert not torch.equal(before_reset[0], current["human_motion"]["velocity_command_preview"][0])
    for method in ("measured_velocity", "augment_random_jerk"):
        extras_fn({}, env, True, method=method)
    extras_fn({}, None, False, method="oracle_sine")
    assert len(calls) == 2
    validate = helper("_validate_human_preview_environment")
    for mode in ("cooperative", "disturbed", "random-walk"):
        with pytest.raises(ValueError, match="requires"):
            validate(policy.cfg, SimpleNamespace(robustness=SimpleNamespace(human_behavior_type=mode)))
    validate(policy.cfg, SimpleNamespace(robustness=SimpleNamespace(human_behavior_type="sine")))
    disabled = sine_model(n=2, enabled=False)
    assert not disabled.preview_velocity_command(policy.human_velocity_preview_offsets_s).any()


def test_new_modes_share_solver_fingerprint_and_arj_is_causal(monkeypatch):
    measured = make_policy(monkeypatch, "measured_velocity")
    oracle = make_policy(monkeypatch, "oracle_sine")
    arj = make_policy(monkeypatch, "augment_random_jerk")
    assert core.controller_fingerprint(measured.controller_cfg) == core.controller_fingerprint(oracle.controller_cfg) == core.controller_fingerprint(arj.controller_cfg)
    old = deepcopy(measured.controller_cfg)
    old.human_motion = core.HumanMotionCfg(enabled=True)
    assert core.controller_fingerprint(old) == core.controller_fingerprint(measured.controller_cfg)
    obs = observation(2, 6)
    extras = {"human_motion": {"velocity_z": torch.tensor([.03, -.02]), "velocity_command_preview": torch.full((2, 7), float("nan"))}}
    rng = torch.random.get_rng_state().clone()
    arj.act(obs, extras)
    assert arj.human_estimator.update_count.tolist() == [1, 1]
    # The OCP starts from observed/predicted physics, not the UKF's posterior physics.
    arj.human_estimator.state[:, 0] += .1
    FakeController.raise_on_solve = True
    arj.act(obs, extras)
    assert arj.human_estimator.update_count.tolist() == [2, 2]
    assert arj.fallback.tolist() == [1, 1]
    assert torch.equal(rng, torch.random.get_rng_state())
    previous = arj.human_estimator.state[1].clone()
    arj.reset([0])
    torch.testing.assert_close(arj.human_estimator.state[1], previous, rtol=0, atol=0)
    assert arj.human_estimator.initialized.tolist() == [False, True]
    FakeController.raise_on_solve = False
    arj.act(obs, extras)
    np.testing.assert_array_equal(arj.controller.last_parameters[..., 5], arj.human_velocity_preview[:, 4:])
    assert arj.human_estimator.state[0, 4:].tolist() == [0., 0.]


def test_oracle_invalid_input_errors_before_solver_fallback(monkeypatch):
    policy = make_policy(monkeypatch, "oracle_sine")
    valid = {"velocity_z": torch.zeros(2), "velocity_command_preview": torch.zeros(2, 7),
             "preview_offsets_s": policy.human_velocity_preview_offsets_s}
    FakeController.raise_on_solve = True
    for key, bad in [("velocity_command_preview", None), ("velocity_command_preview", torch.zeros(2, 6)),
                     ("velocity_command_preview", torch.full((2, 7), float("nan"))),
                     ("preview_offsets_s", torch.ones(7)), ("preview_offsets_s", torch.zeros(1))]:
        section = dict(valid, **{key: bad})
        with pytest.raises(ValueError, match="human_motion"):
            policy.act(observation(2, 6), {"human_motion": section})
    FakeController.raise_on_solve = False
