"""CPU regressions for joint UKF model mismatch and simulation configuration."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from baselines.acados_nmpc_core import AcadosNMPCModelCfg
from baselines.acados_nmpc_policy import AcadosNMPCPolicyCfg
from baselines.human_motion_estimator import AugmentRandomJerkCfg, AugmentRandomJerkEstimator
from human_prediction_impact.protocol import generate_configs, load_protocol, tasks


@pytest.fixture
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_sine_velocity_survives_geometry_residual_and_ball_impulses(single_thread):
    """An accurate hand measurement must dominate a conflicting motion model.

    Four phases/periods, independent 1 mm/s sensor noise, and deliberately
    inconsistent ball/omega observations. No plant model or sine parameters are
    passed to the estimator; this is an estimator stress test, not an Isaac run.
    """
    n, steps, dt = 4, 480, 1 / 60
    model = AcadosNMPCModelCfg(plank_length=1.06, rope_length=.9, ball_position_offset=.33,
                              gravity=9.81, ball_mass=.0005, ball_radius=.023)
    est = AugmentRandomJerkEstimator(AugmentRandomJerkCfg(), model, n, "cpu", dt)
    time = np.arange(steps)[:, None] * dt
    w = 2 * np.pi / np.array([4., 5., 6., 5.5])
    vh = np.array([.1, .15, .2, .17]) * np.sin(time * w + [0., .8, 1.7, 2.8])
    noise = np.random.default_rng(2911).normal(0, .001, vh.shape)
    track = np.empty((steps, n, 3))
    for k in range(steps):
        t = k * dt
        obs = torch.zeros(n, 11)
        # A plausible geometry before injecting model-discrepancy observations.
        theta = .04 * np.sin(.7 * t)
        omega = .028 * np.cos(.7 * t)
        beta = np.arcsin(model.plank_length / model.rope_length * (1 - np.cos(theta)))
        gain = np.cos(beta) / (model.plank_length * np.cos(beta - theta))
        obs[:, 0] = .35 + .1 * np.sin(.5 * t)
        obs[:, 1] = .05 * np.cos(.5 * t)
        obs[:, 3] = theta
        obs[:, 4] = omega + (0.6 * np.sin(12 * t) if t >= 2 else 0.)
        obs[:, 7] = torch.from_numpy(vh[k] - omega / gain).float()
        if k in (180, 300, 420):
            obs[:, 0] = .023
            obs[:, 1] = -1.  # Unmodelled ball impact observation.
        est.update(obs, torch.from_numpy(vh[k] + noise[k]).float())
        track[k] = est.state[:, 3:].numpy()
    assert est.fallback_count.sum() == 0
    assert torch.linalg.eigvalsh(est.covariance).min() > 0
    assert np.max(np.abs(track[..., 0] - vh)) < .01
    assert np.max(np.abs(track[..., 1])) < .5
    assert np.max(np.abs(track[..., 2])) < 1.5
    shift = 18
    s = shift * dt
    pred = track[:-shift, :, 0] + s * track[:-shift, :, 1] + (s + np.expm1(-s)) * track[:-shift, :, 2]
    # Evaluate after startup; current velocity still checked above on all frames.
    pred_error = pred[120:] - vh[120 + shift:]
    constant_error = vh[120:-shift] - vh[120 + shift:]
    assert np.sqrt(np.mean(pred_error**2)) < .5 * np.sqrt(np.mean(constant_error**2))


def test_study_and_example_resolve_same_arj_parameters(tmp_path):
    root = Path(__file__).resolve().parents[1]
    example = yaml.safe_load((root / "baselines/configs/acados_nmpc_human_arj_eval.yaml").read_text())
    expected = asdict(AcadosNMPCPolicyCfg.from_dict(example["policy_overrides"]).human_motion.arj)
    defaults = asdict(AugmentRandomJerkCfg())
    for key, value in expected.items():
        np.testing.assert_array_equal(value, defaults[key])
    cfg = load_protocol()
    for task in tasks(cfg):
        _, run = generate_configs(cfg, task, tmp_path, tmp_path / "attempt")
        policy = AcadosNMPCPolicyCfg.from_dict(run["policy_overrides"])
        if task["method"] == "augment_random_jerk":
            assert asdict(policy.human_motion.arj) == defaults


def test_legacy_covariances_can_be_explicitly_restored():
    legacy = dict(process_covariance_diag=[1e-5, 1e-3, 1e-5, 1e-4, 1e-3, 1e-2],
                  measurement_covariance_diag=[1e-6, 1e-4, 1e-6, 1e-3, 1e-2],
                  initial_covariance_diag=[1e-5, 1e-3, 1e-5, 1e-2, 1e-1, 1e-1])
    cfg = AcadosNMPCPolicyCfg.from_dict({"human_motion": {"arj": legacy}})
    for key, values in legacy.items():
        assert list(getattr(cfg.human_motion.arj, key)) == values
