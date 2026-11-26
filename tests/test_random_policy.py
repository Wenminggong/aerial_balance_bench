"""Pure Torch hover controller contracts; no Isaac app required."""

from __future__ import annotations

import math

import pytest
import torch

from baselines.random_policy import RandomPolicy, RandomPolicyCfg, resolve_random_policy_cfg


def make_policy(n=16, dt=0.02, device="cpu", **kwargs):
    return RandomPolicy(RandomPolicyCfg(**kwargs), n, device, dt, env_seed=123)


def test_sampling_and_parameter_lifecycle():
    p = make_policy(100)
    original = {key: value.clone() for key, value in p.get_state().items()}
    for key, interval in (("ou_theta", p.cfg.ou_theta_range), ("ou_std", p.cfg.ou_std_range)):
        values = original[key]
        assert torch.all((values >= interval[0]) & (values <= interval[1]))
        assert values.unique().numel() > 90
    obs = torch.zeros(100, 11)
    for _ in range(5):
        p.act(obs)
    torch.testing.assert_close(p.ou_theta[:, 0], original["ou_theta"], rtol=0, atol=0)
    torch.testing.assert_close(p.ou_std[:, 0], original["ou_std"], rtol=0, atol=0)
    before = {key: value.clone() for key, value in p.get_state().items()}
    noise_rng = p.noise_generator.get_state().clone()
    p.reset([0, 3])
    assert torch.equal(noise_rng, p.noise_generator.get_state())
    assert not torch.equal(before["ou_theta"][[0, 3]], p.ou_theta[[0, 3], 0])
    remaining = torch.ones(100, dtype=torch.bool)
    remaining[[0, 3]] = False
    for key, value in p.get_state().items():
        assert torch.equal(value[remaining], before[key][remaining])
        if key not in {"ou_theta", "ou_std"}:
            assert torch.count_nonzero(value[[0, 3]]) == 0
    state = {key: value.clone() for key, value in p.get_state().items()}
    rng = p.parameter_generator.get_state().clone()
    p.reset([])
    assert torch.equal(rng, p.parameter_generator.get_state())
    for key, value in p.get_state().items():
        assert torch.equal(state[key], value)


def test_fixed_parameters_zero_noise_and_height_feedback():
    p = make_policy(2, ou_theta_range=[2, 2], ou_std_range=[0, 0])
    assert p.ou_theta.tolist() == [[2], [2]]
    obs = torch.zeros(2, 11)
    obs[:, 6] = torch.tensor([0.2, -0.2])
    for _ in range(50):
        action = p.act({"policy": obs})
    assert p.command_velocity[:, 0].tolist() == pytest.approx([-0.05, 0.05])
    assert torch.count_nonzero(p.ou_noise) == 0
    assert action.abs().max().item() < 1e-6
    p = make_policy(2, ou_std_range=[0, 0], height_kp=0)
    assert torch.count_nonzero(p.act(obs)) == 0


def test_private_rng_reproducibility_goal_independence_and_partial_reset():
    global_before = torch.random.get_rng_state().clone()
    p, q = make_policy(), make_policy()
    obs = torch.zeros(16, 11)
    changed_goal = obs.clone()
    changed_goal[:, 9] = 100
    for _ in range(10):
        assert torch.equal(p.act(obs), q.act(changed_goal))
    q.reset([0, 2])
    for _ in range(20):
        a, b = p.act(obs), q.act(obs)
        assert torch.equal(a[3:], b[3:])
        assert torch.equal(p.ou_noise[3:], q.ou_noise[3:])
    assert torch.equal(global_before, torch.random.get_rng_state())
    assert not torch.equal(p.ou_noise[:3], q.ou_noise[:3])
    assert p.parameter_generator.initial_seed() == 124
    assert p.noise_generator.initial_seed() == 125
    assert make_policy(seed=7).noise_generator.initial_seed() == 9


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is unavailable"))])
def test_action_contract_and_persistent_one_direction_limits(device):
    p = make_policy(8, device=device, ou_std_range=[0, 0], max_velocity=0.017, max_acc=0.12)
    obs = torch.zeros(8, 11, device=device, dtype=torch.float64)
    obs[:, 6] = -100
    cumulative = torch.zeros(8, 1, device=device)
    for step in range(200):
        if step == 100:
            obs[:, 6] = 100
        action = p.act(obs)
        assert action.shape == (8, 1) and action.dtype == torch.float32
        assert action.device == torch.device(device)
        assert action.abs().max() <= p.delta_velocity_limit + 1e-7
        cumulative += action
        assert cumulative.abs().max() <= p.cfg.max_velocity + 1e-7
        torch.testing.assert_close(cumulative, p.command_velocity)
    saved = action.clone()
    p.reset()
    assert torch.equal(action, saved)
    assert torch.count_nonzero(p.command_velocity) == 0


@pytest.mark.parametrize("values", [
    {"ou_theta_range": [0, 1]}, {"ou_theta_range": [2, 1]}, {"ou_theta_range": [1]},
    {"ou_theta_range": [1, float("nan")]}, {"ou_std_range": [-1, 1]}, {"ou_std_range": [1, float("inf")]},
    {"ou_std_range": "0,1"}, {"max_acc": 0}, {"max_velocity": -0.1}, {"height_kp": -1},
    {"max_acc": True}, {"seed": -1}, {"seed": 1.5}, {"ou_theta": 2}, {"name": "typo"},
])
def test_invalid_config_rejected(values):
    with pytest.raises(ValueError):
        RandomPolicyCfg.from_dict(values)


def test_shared_interface_limits_and_seed_resolution():
    cfg = RandomPolicyCfg()
    resolved = resolve_random_policy_cfg(cfg, interface_name="velocity", interface_max_velocity=0.03,
                                         interface_max_acc=0.2, env_seed=45)
    assert (resolved.max_velocity, resolved.max_acc, resolved.seed) == (0.03, 0.2, 45)
    resolved = resolve_random_policy_cfg(cfg, interface_name="velocity", interface_max_velocity=0,
                                         interface_max_acc=5, env_seed=45)
    assert (resolved.max_velocity, resolved.max_acc) == (0.05, 0.5)
    assert cfg.seed is None and cfg.max_velocity == 0.05
    with pytest.raises(ValueError, match="velocity interface"):
        resolve_random_policy_cfg(cfg, interface_name="position", interface_max_velocity=0,
                                  interface_max_acc=5, env_seed=45)
    with pytest.raises(ValueError, match="velocity interface"):
        RandomPolicy(cfg, 1, "cpu", 0.02, interface_name="thrust")
    with pytest.raises(ValueError):
        make_policy(dt=0)


@pytest.mark.parametrize("dt", [0.01, 0.05])
def test_exact_ou_stationary_variance_and_physical_time_correlation(dt):
    # Independent ensemble snapshots: meaningful statistics without a long simulation.
    p = make_policy(12000, dt=dt, ou_theta_range=[2, 2], ou_std_range=[0.025, 0.025], height_kp=0)
    obs = torch.zeros(12000, 11)
    for _ in range(round(3 / dt)):
        p.act(obs)
    first = p.ou_noise[:, 0].clone()
    for _ in range(round(0.5 / dt)):
        p.act(obs)
    second = p.ou_noise[:, 0]
    assert first.std().item() == pytest.approx(0.025, rel=0.03)
    assert second.std().item() == pytest.approx(0.025, rel=0.03)
    assert abs(first.mean().item()) < 0.001
    correlation = torch.corrcoef(torch.stack([first, second]))[0, 1].item()
    assert correlation == pytest.approx(math.exp(-2 * 0.5), abs=0.03)
