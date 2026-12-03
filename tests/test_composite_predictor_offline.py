"""Causality, split, masking and batch/stream parity at 60 Hz."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.composite_prediction.evaluate import bootstrap_weights, episode_mean, gain
from scripts.composite_prediction.fit import LEADS, Sample, episode_errors, hold
from scripts.composite_prediction.models import FEATURES, KNOTS, VelocityPredictor
from scripts.composite_prediction.protocol import split_ids


def sample(n=3, t=80):
    rng = np.random.default_rng(928)
    obs = rng.normal(size=(t, n, 11))
    velocity = rng.normal(0, 0.12, size=(t + 1, n))
    log = SimpleNamespace(observations=obs, velocity=velocity, lengths=np.full(n, t))
    return Sample.prepare("synthetic", np.arange(n), log)


def spec(kind):
    if kind == "feedback":
        size = len(FEATURES["history"])
        weights = np.random.default_rng(61).normal(0, 0.03, size=(len(KNOTS), size + 1))
        weights[0] = 0
        return dict(
            kind=kind,
            variant="history",
            mean=np.linspace(0.1, 1, size).tolist(),
            scale=np.linspace(0.5, 2, size).tolist(),
            weights=weights.tolist(),
        )
    if kind == "recenter":
        return dict(kind=kind, rate=0.3, gain=3.0, deadzone=0.03, alpha=0.5)
    return dict(kind=kind, rate=0.8)


@pytest.mark.parametrize("kind", ["ou", "recenter", "feedback"])
def test_live_preview_equals_reloaded_offline_forecast(kind):
    s = sample()
    params = spec(kind)
    steps = [6, 0, 16, 6, 60]
    replay = s.predict(params, steps)
    predictor = VelocityPredictor(json.loads(json.dumps(params)), len(s.ids))
    for k in range(len(s.v)):
        predictor.update(s.log.observations[k], s.log.velocity[k])
        pred = predictor.preview(steps)
        np.testing.assert_allclose(pred, replay[k], rtol=1e-12, atol=1e-13)
        np.testing.assert_array_equal(pred[:, 1], s.v[k])
        pred[:] = 7
        np.testing.assert_allclose(predictor.preview(steps), replay[k], rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("kind", ["ou", "recenter", "feedback"])
def test_partial_reset_and_unseen_future(kind):
    s = sample()
    p = VelocityPredictor(spec(kind), 3)
    control = VelocityPredictor(spec(kind), 3)
    for k in range(22):
        for m in (p, control):
            m.update(s.log.observations[k], s.log.velocity[k])
    p.reset([1])
    with pytest.raises(RuntimeError):
        p.preview([1])
    k = 22
    fresh = VelocityPredictor(spec(kind), 1)
    fresh.update(s.log.observations[k, 1:2], s.log.velocity[k, 1:2])
    for m in (p, control):
        m.update(s.log.observations[k], s.log.velocity[k])
    steps = [0, 6, 18]
    np.testing.assert_allclose(p.preview(steps)[1], fresh.preview(steps)[0])
    np.testing.assert_allclose(p.preview(steps)[[0, 2]], control.preview(steps)[[0, 2]])
    before = s.predict(spec(kind), steps)[: k + 1].copy()
    s.log.observations[k + 1 :] += 10
    s.log.velocity[k + 1 :] *= -9
    changed = Sample.prepare(s.name, s.ids, s.log)
    np.testing.assert_array_equal(changed.predict(spec(kind), steps)[: k + 1], before)


def test_terminal_boundary_and_episode_weighting():
    s = sample(n=2, t=5)
    s.log.lengths[:] = [2, 5]
    s.log.velocity[:, 0] = [1, 2, 4, 100, 200, 300]
    s.log.velocity[:, 1] = [1, 2, 3, 4, 5, 6]
    leads = np.array([0, 1, 2, 3])
    count, mse, mae = episode_errors(s, hold(s, leads), leads)
    np.testing.assert_array_equal(count, [[2, 2, 1, 0], [5, 5, 4, 3]])
    np.testing.assert_allclose(mse[0], [0, 2.5, 9, np.nan], equal_nan=True)
    np.testing.assert_allclose(mae[0], [0, 1.5, 3, np.nan], equal_nan=True)
    np.testing.assert_allclose(episode_mean(mse, np.ones((1, 2))), [[0, 1.75, 6.5, 9]])


def test_split_and_ou_constant_limit():
    ids = set(range(300))
    parts = [set(split_ids(300, name)) for name in ("train", "development", "transfer")]
    assert set.union(*parts) == ids and sum(map(len, parts)) == 300
    for n in (48, 100):
        for role, group in zip(("train", "development", "transfer"), parts):
            assert set(split_ids(n, role)) == group.intersection(range(n))
    s = sample()
    means = s.predict(dict(kind="ou", rate=0.0), LEADS)
    np.testing.assert_array_equal(means, hold(s, LEADS))
    for bad in ([-1], [61], [0.25], []):
        with pytest.raises(ValueError):
            s.predict(spec("ou"), bad)


def test_bootstrap_uses_same_episodes_at_all_leads():
    weights = bootstrap_weights(3)
    np.testing.assert_array_equal(weights.sum(axis=1), 3)
    mse = np.broadcast_to(np.array([1, 4, 9])[:, None], (3, 61))
    ref = np.sqrt(episode_mean(mse, weights))
    np.testing.assert_allclose(gain(0.8 * ref, ref), 20.0)


def test_reactive_archive_uses_measured_hand_and_terminal_boundary(tmp_path):
    import h5py
    from scripts.calibrate_composite_arj import recording

    path = tmp_path / "rollout.h5"
    with h5py.File(path, "w") as f:
        f.attrs["complete"] = True
        f.attrs["metadata"] = json.dumps(
            dict(
                method="reactive", dt=1 / 60, resolved_policy={"resolved_policy_config": {"model": {}}}
            )
        )
        f["lengths"] = [2, 4]
        f["data/observations"] = np.zeros((4, 2, 11))
        f["data/actual_human_velocity_pre"] = [[0, 0], [2, 4], [99, 5], [99, 6]]
        f["data/human_measurement"] = np.zeros((4, 2))
        f["data/human_vel_z"] = [[2, 4], [3, 5], [99, 6], [99, 7]]
    log = recording("fake", np.arange(2), path=path)
    np.testing.assert_array_equal(log.velocity[:3, 0], [0, 2, 3])
    np.testing.assert_array_equal(log.velocity[:, 1], [0, 4, 5, 6, 7])


def test_legacy_archive_first_episode_stops_at_autoreset(tmp_path):
    import yaml
    from scripts.calibrate_composite_arj import recording

    (tmp_path / "resolved_run.yaml").write_text(
        yaml.safe_dump({"control_step_dt": 1 / 60, "resolved_policy_config": {"model": {}}})
    )
    path = tmp_path / "rollout.npz"
    obs = np.zeros((5, 2, 11))
    obs[:, :, 0] = np.array([[0, 0.1], [0.1, 0.2], [0, 0.3], [0.5, 0.4], [0.6, 0.5]])
    post_hand = np.array([[1, 1], [2, 2], [7, 3], [9, 4], [11, 5.0]])
    terminated = np.zeros((5, 2), bool)
    terminated[1, 0] = True
    truncated = np.zeros_like(terminated)
    truncated[-1] = True
    np.savez(
        path,
        observations=obs,
        observation_fields="pb vb ab theta omega alpha drz vrz arz pg a_prev".split(),
        terminated=terminated,
        truncated=truncated,
        step_human_vel_z=post_hand,
        step_pb=np.array([[0.1, 0.2], [0.7, 0.3], [0.5, 0.4], [0.6, 0.5], [0.7, 0.6]]),
    )
    log = recording("fake", np.arange(2), path=path)
    np.testing.assert_array_equal(log.lengths, [2, 5])
    np.testing.assert_array_equal(log.velocity[:3, 0], [0, 1, 2])
    s = Sample.prepare("fake", np.arange(2), log)
    num, mse, _ = episode_errors(s, hold(s, [2]), [2])
    np.testing.assert_array_equal(num[:, 0], [1, 4])
    np.testing.assert_allclose(mse[:, 0], [4.0, 4.0])
