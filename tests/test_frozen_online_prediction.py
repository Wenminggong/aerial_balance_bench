"""Full-preview parity, lifecycle and delay/OCP alignment with the frozen offline models."""

from unittest.mock import Mock

import numpy as np
import pytest
import torch

from baselines.frozen_human_predictor import FrozenHumanPredictor
from scripts.composite_prediction.models import VelocityPredictor
from human_prediction_impact.storage import reconstruct_preview
from test_human_motion_preview import make_policy, observation, helper

METHODS = ("ou_recenter", "cooperative_feedback_history")


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("delay,horizon", [(0, 5), (18, 30), (30, 30)])
def test_live_full_preview_and_logging(monkeypatch, method, delay, horizon):
    policy = make_policy(monkeypatch, method, delay=delay, horizon=horizon)
    model = policy.frozen_predictor.model
    independent = VelocityPredictor(model["spec"], 2)
    delay_predict = Mock(wraps=policy.state_predictor.predict)
    monkeypatch.setattr(policy.state_predictor, "predict", delay_predict)
    offsets = policy.human_velocity_preview_offsets_s.numpy()
    steps = np.arange(len(offsets))
    rng = np.random.default_rng(728)
    for k in range(45):
        obs = observation(2, delay + horizon)
        obs[:, :11] = torch.tensor(rng.normal(0, 0.3, (2, 11)), dtype=obs.dtype)
        v = torch.tensor([0.23, -0.18]) + torch.tensor(rng.normal(0, 0.04, 2), dtype=torch.float32)
        if k == 29:
            policy.reset([0])
            independent.reset([0])
        independent.update(obs[:, :11].numpy(), v.numpy())
        output = policy.act(obs, {"human_motion": {"velocity_z": v}})
        expected = independent.preview(steps).astype(np.float32)
        actual = policy.human_velocity_preview.numpy()
        np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=1e-6)
        np.testing.assert_array_equal(actual[:, 0], v.numpy())
        np.testing.assert_array_equal(policy.controller.last_parameters[..., 5], actual[:, delay:])
        np.testing.assert_array_equal(
            delay_predict.call_args.kwargs["human_velocity_sequence"], actual[:, : delay + 1]
        )
        state = policy.get_state()
        reconstructed = reconstruct_preview(
            method,
            v.numpy(),
            offsets,
            frozen_state=state["policy_frozen_preview_state"].numpy(),
            frozen_model=model,
        )
        np.testing.assert_allclose(reconstructed, actual, atol=1e-7, rtol=1e-6)
        assert "policy_arj_human_state" not in state and torch.isfinite(output).all()
    assert policy.get_resolved_metadata()["frozen_velocity_model"] == model


@pytest.mark.parametrize("method,mode", zip(METHODS, ("random-walk", "cooperative")))
def test_model_contract(monkeypatch, method, mode):
    from types import SimpleNamespace

    for dt, end in [(1 / 50, 48), (1 / 60, 61)]:
        with pytest.raises(ValueError, match="60"):
            FrozenHumanPredictor(method, 2, "cpu", dt, end)
    policy = make_policy(monkeypatch, method)
    validate = helper("_validate_human_preview_environment")
    validate(policy.cfg, SimpleNamespace(robustness=SimpleNamespace(human_behavior_type=mode)))
    with pytest.raises(ValueError, match="requires"):
        validate(policy.cfg, SimpleNamespace(robustness=SimpleNamespace(human_behavior_type="sine")))
