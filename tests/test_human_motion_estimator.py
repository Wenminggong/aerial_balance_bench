"""ARJ math, causal update timing, failure isolation and device contracts."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest
import torch

from baselines.acados_nmpc_core import AcadosNMPCModelCfg, geometry_numpy
from baselines.human_motion_estimator import AugmentRandomJerkCfg, AugmentRandomJerkEstimator
from test_acados_nmpc_policy import observation


def estimator(n=2, device="cpu", **kwargs):
    model = AcadosNMPCModelCfg(plank_length=1.06, rope_length=.9, ball_position_offset=.33,
                               gravity=9.81, ball_mass=.0005, ball_radius=.023)
    return AugmentRandomJerkEstimator(AugmentRandomJerkCfg(**kwargs), model, n, device, 1/60)


def raw(n=2):
    return observation(n, 2)[:, :11].clone()


@pytest.mark.parametrize("decay", [0., 1e-12, 1e-3, 1., 20.])
def test_preview_against_exact_matrix_exponential_and_purity(decay):
    est = estimator(lambda_j=decay)
    rng = torch.random.get_rng_state().clone()
    est.update(raw(), torch.tensor([.02, -.03]))
    est.state[:, 3:] = torch.tensor([[.02, .03, -.04], [-.03, -.02, .06]], dtype=torch.float64)
    times = torch.tensor([0., 1e-8, 1/60, .1, .5, 2., 5.], dtype=torch.float64)
    matrix = torch.tensor([[0., 1., 0.], [0., 0., 1.], [0., 0., -decay]], dtype=torch.float64)
    expected = torch.stack([(est.state[:, 3:] @ torch.matrix_exp(t * matrix).T)[:, 0] for t in times], dim=1).float()
    before = {k: v.clone() for k, v in vars(est).items() if isinstance(v, torch.Tensor)}
    result = est.preview_velocity(times)
    torch.testing.assert_close(result, expected, rtol=2e-6, atol=1e-8)
    result.fill_(999)
    torch.testing.assert_close(est.preview_velocity(times), expected, rtol=2e-6, atol=1e-8)
    for name, value in before.items():
        assert torch.equal(value, getattr(est, name)), name
    assert torch.equal(rng, torch.random.get_rng_state())


def test_current_geometry_and_causal_drone_input(monkeypatch):
    est = estimator()
    obs = raw()
    calls = []
    original = est._propagate
    def record(state, previous, current):
        calls.append((previous.clone(), current.clone()))
        return original(state, previous, current)
    monkeypatch.setattr(est, "_propagate", record)
    est.update(obs, torch.tensor([.02, -.03]))
    assert not calls
    torch.testing.assert_close(est.state[:, 3:], torch.tensor([[.02, 0, 0], [-.03, 0, 0]], dtype=torch.float64))
    expected = geometry_numpy(obs[:, 3].numpy(), obs[:, 7].numpy(), est.model, est.state[:, 3].numpy())[1]
    np.testing.assert_allclose(est._measurement(est.state, obs[:, 7].double())[:, 3], expected, atol=1e-8)
    previous = obs[:, 7].clone()
    obs[:, 7] += .01
    est.update(obs, torch.tensor([.021, -.029]))
    torch.testing.assert_close(calls[0][0][:, 0], previous.double())
    torch.testing.assert_close(calls[0][1][:, 0], obs[:, 7].double())
    assert est.update_count.tolist() == [2, 2]


def test_additive_process_noise_matches_linear_kalman_update(monkeypatch):
    est = estimator(n=1)
    est.update(raw(1), torch.tensor([.02]))
    f = torch.eye(6, dtype=torch.float64)
    f[3, 4], f[4, 5] = .02, .02
    c = torch.zeros((5, 6), dtype=torch.float64)
    c[0, 0] = c[1, 1] = c[2, 2] = c[3, 4] = c[4, 3] = 1
    monkeypatch.setattr(est, "_propagate", lambda x, *_: x @ f.T)
    monkeypatch.setattr(est, "_measurement", lambda x, _: x @ c.T)
    obs = raw(1)
    obs[:, 0] += .01
    obs[:, 4] = .03
    measured = torch.tensor([.04])
    y = torch.cat((obs[:, [0, 1, 3, 4]], measured[:, None]), dim=-1).double()[0].numpy()
    fn, cn = f.numpy(), c.numpy()
    prior = fn @ est.state[0].numpy()
    covariance = fn @ est.covariance[0].numpy() @ fn.T + est.q.numpy()
    gain = np.linalg.solve(cn @ covariance @ cn.T + est.r.numpy(), cn @ covariance).T
    expected = prior + gain @ (y - cn @ prior)
    expected_p = covariance - gain @ cn @ covariance
    est.update(obs, measured)
    np.testing.assert_allclose(est.state[0], expected, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(est.covariance[0], expected_p, rtol=1e-7, atol=1e-9)
    assert not est.fallback.any()


def test_partial_reset_numerical_failure_and_no_rng_consumption():
    est = estimator()
    rng = torch.random.get_rng_state().clone()
    obs, vh = raw(), torch.tensor([.02, -.03])
    est.update(obs, vh)
    healthy = deepcopy(est)
    est.covariance[0, 0, 0] = float("nan")
    est.update(obs, vh)
    healthy.update(obs, vh)
    assert est.fallback.tolist() == [True, False]
    assert est.fallback_count.tolist() == [1, 0]
    torch.testing.assert_close(est.state[1], healthy.state[1], rtol=0, atol=0)
    torch.testing.assert_close(est.preview_velocity(torch.tensor([0., .5]))[0], vh[0].expand(2))
    est.update(obs, vh)
    assert not est.fallback.any()
    before = {name: value[1].clone() for name, value in vars(est).items()
              if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == 2}
    est.reset([0])
    for name, value in before.items():
        assert torch.equal(getattr(est, name)[1], value), name
    with pytest.raises(RuntimeError, match="after reset"):
        est.preview_velocity(torch.tensor([0.]))
    est.update(obs, vh)
    assert est.update_count.tolist() == [1, 4]
    assert est.state[0, 4:].tolist() == [0., 0.]
    est.reset([])
    assert torch.equal(rng, torch.random.get_rng_state())


@pytest.mark.parametrize("kwargs", [
    {"lambda_j": -1}, {"lambda_j": float("inf")}, {"alpha": 0}, {"beta": -1}, {"kappa": -6},
    {"process_covariance_diag": [1, 2]}, {"process_covariance_diag": [-1]*6},
    {"measurement_covariance_diag": [0]*5}, {"initial_covariance_diag": [float("nan")]*6},
])
def test_invalid_configs(kwargs):
    with pytest.raises(ValueError):
        estimator(**kwargs)


@pytest.mark.parametrize("times", [torch.tensor([]), torch.zeros(2, 1), torch.tensor([-1.]), torch.tensor([float("nan")]), torch.tensor([1j])])
def test_invalid_preview_offsets(times):
    est = estimator()
    est.update(raw(), torch.zeros(2))
    with pytest.raises(ValueError):
        est.preview_velocity(times)


def test_filter_tracks_known_constant_acceleration_and_covariance_stays_positive():
    est = estimator(lambda_j=0.)
    truth = torch.tensor([[.35, 0., 0., .01, .02, 0.], [.35, 0., 0., -.01, -.02, 0.]], dtype=torch.float64)
    obs = raw()
    for _ in range(120):
        obs[:, [0, 1, 3]] = truth[:, :3].float()
        obs[:, 7] = 0
        obs[:, 4] = est._measurement(truth, torch.zeros(2))[:, 3].float()
        est.update(obs, truth[:, 3])
        truth = est._propagate(truth, torch.zeros(2), torch.zeros(2))
    assert not est.fallback_count.any()
    assert torch.linalg.eigvalsh(est.covariance).min() > 0
    torch.testing.assert_close(est.state[:, 4], torch.tensor([.02, -.02], dtype=torch.float64), rtol=.15, atol=.002)
    torch.testing.assert_close(est.state[:, 3], truth[:, 3] - truth[:, 4]/60, rtol=.03, atol=.002)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_filter_and_preview_agree_with_cpu():
    cpu, gpu = estimator(), estimator(device="cuda")
    for k in range(10):
        obs, vh = raw(), torch.tensor([.02 + k*.001, -.03 + k*.002])
        cpu.update(obs, vh)
        gpu.update(obs.cuda(), vh.cuda())
    torch.testing.assert_close(cpu.state, gpu.state.cpu(), rtol=1e-5, atol=1e-7)
    times = torch.tensor([0., .1, .5])
    torch.testing.assert_close(cpu.preview_velocity(times), gpu.preview_velocity(times).cpu(), rtol=1e-5, atol=1e-7)
    gpu.to("cpu")
    assert gpu.state.dtype == torch.float64 and gpu.state.device.type == "cpu"
