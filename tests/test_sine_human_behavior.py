"""Sine command/preview contracts without an Isaac runtime."""

from __future__ import annotations

import math

import pytest
import torch

from environments.robustness.human_behavior import HumanBehaviorModel
from test_human_behavior import make_cfg, make_model


def sine_model(n=1, **overrides):
    config = dict(human_sine_velocity_amplitude_range=(0.03, 0.03),
                  human_sine_period_s_range=(2.0, 2.0), human_sine_phase_rad_range=(0.0, 0.0))
    config.update(overrides)
    return make_model("sine", n=n, **config)


def prepare(model, dt=1 / 60, decimation=3):
    # Even large feedback inputs and noise must not affect the sine waveform.
    value = torch.full((model.num_envs,), 100.0, device=model.device)
    model.prepare_step(value, value, value, dt, decimation, noise=value)


@pytest.mark.parametrize("decimation", [1, 3, 10])
@pytest.mark.parametrize("phase", [0.0, 0.7])
def test_analytic_waveform_and_preview_over_three_periods(decimation, phase):
    model = sine_model(human_sine_phase_rad_range=(phase, phase))
    dt = 1 / 60
    h = dt / decimation
    count = 360 * decimation
    offsets = torch.arange(count + 1, dtype=torch.float64) * h
    rng = torch.random.get_rng_state().clone()
    preview = model.preview_velocity_command(offsets)[0]
    amplitude, period, phi = (getattr(model, name).item() for name in
                              ("sine_amplitude", "sine_period", "sine_phase"))
    expected = amplitude * torch.sin(2 * math.pi * offsets / period + phi)
    torch.testing.assert_close(preview, expected.float(), rtol=0, atol=1e-8)
    assert model.vel_cmd.item() == pytest.approx(preview[0].item(), abs=1e-8)
    previous = model.vel_cmd.clone()
    for step in range(360):
        prepare(model, dt, decimation)
        old_command = previous.clone()
        for substep in range(decimation):
            tick = step * decimation + substep + 1
            command = model.advance_substep().clone()
            assert command.item() == pytest.approx(preview[tick].item(), abs=1e-8)
            assert (command - previous).abs().item() <= model.cfg.human_vel_max_acc * h + 1e-8
            previous = command
        assert model.acc_cmd.item() == pytest.approx(((previous - old_command) / dt).item(), abs=1e-7)
        assert model.sine_time.item() == pytest.approx((step + 1) * dt, abs=5e-7)
        # Repeated calls after the prepared interval must hold the last command/time.
        model.advance_substep()
        assert model.sine_physics_steps.item() == (step + 1) * decimation
    assert torch.equal(torch.random.get_rng_state(), rng)
    for name in ("ou_state", "pos_feedback", "cpid_vel", "cooperative_term", "disturbed_term"):
        assert torch.count_nonzero(getattr(model, name)) == 0


def test_random_parameters_are_independent_held_and_reproducible():
    def run():
        torch.manual_seed(32)
        model = sine_model(n=32, human_sine_velocity_amplitude_range=(0.01, 0.03),
                           human_sine_period_s_range=(2.0, 6.0),
                           human_sine_phase_rad_range=(-math.pi, math.pi))
        for name, low, high in (("sine_amplitude", 0.01, 0.03), ("sine_period", 2.0, 6.0),
                                ("sine_phase", -math.pi, math.pi)):
            values = getattr(model, name).clone()
            assert torch.all((values >= low) & (values <= high))
            assert torch.unique(values).numel() > 1
            prepare(model)
            for _ in range(3):
                model.advance_substep()
            assert torch.equal(values, getattr(model, name))
        return model.preview_velocity_command(torch.tensor([0.0, 1.0, 2.0]))
    torch.testing.assert_close(run(), run(), rtol=0, atol=0)


def test_partial_reset_and_nonzero_time_preview_are_isolated_and_pure():
    model = sine_model(n=3, human_sine_phase_rad_range=(0.4, 0.4))
    for _ in range(7):
        prepare(model)
        for _ in range(3):
            model.advance_substep()
    old_preview = model.preview_velocity_command(torch.tensor([0.0, 0.1]))
    before = {name: getattr(model, name).clone() for name in model._buffer_names}
    counts = model.sine_physics_steps.clone()
    model.reset([1], torch.zeros(3))
    for name, previous in before.items():
        torch.testing.assert_close(getattr(model, name)[[0, 2]], previous[[0, 2]], rtol=0, atol=0)
    assert torch.equal(model.sine_physics_steps[[0, 2]], counts[[0, 2]])
    assert model.sine_physics_steps[1] == 0
    assert model.sine_time[1] == 0
    offsets = torch.tensor([0.0, 1 / 180, 1 / 60, 0.1], dtype=torch.float64)
    snapshot = {name: value.clone() for name, value in vars(model).items() if isinstance(value, torch.Tensor)}
    rng = torch.random.get_rng_state().clone()
    expected = model.preview_velocity_command(offsets)
    for name, previous in snapshot.items():
        assert torch.equal(getattr(model, name), previous), name
    assert torch.equal(torch.random.get_rng_state(), rng)
    mutated = model.preview_velocity_command(offsets)
    mutated.fill_(999)
    torch.testing.assert_close(model.preview_velocity_command(offsets), expected, rtol=0, atol=0)
    torch.testing.assert_close(expected[[0, 2], 0], old_preview[[0, 2], 0], rtol=0, atol=0)
    assert expected[1, 0].item() == pytest.approx(0.03 * math.sin(0.4), abs=1e-8)
    prepare(model)
    torch.testing.assert_close(model.advance_substep()[:, 0], expected[:, 1], rtol=0, atol=1e-8)
    model.advance_substep()
    torch.testing.assert_close(model.advance_substep()[:, 0], expected[:, 2], rtol=0, atol=1e-8)
    model.reset([], torch.zeros(3))


def test_partial_reset_resamples_only_selected_parameters():
    model = sine_model(n=8, human_sine_velocity_amplitude_range=(0.01, 0.03),
                       human_sine_period_s_range=(2.0, 6.0), human_sine_phase_rad_range=(-1.0, 1.0))
    names = ("sine_amplitude", "sine_period", "sine_phase")
    before = {name: getattr(model, name).clone() for name in names}
    model.reset([2, 5], torch.zeros(8))
    for name in names:
        values = getattr(model, name)
        torch.testing.assert_close(values[[0, 1, 3, 4, 6, 7]], before[name][[0, 1, 3, 4, 6, 7]], rtol=0, atol=0)
        assert not torch.equal(values[[2, 5]], before[name][[2, 5]])


@pytest.mark.parametrize("gate", ["enabled", "external_disturbance_enabled"])
def test_disabled_sine_consumes_no_randomness_but_measures_motion(gate):
    rng = torch.random.get_rng_state().clone()
    model = sine_model(n=2, **{gate: False})
    prepare(model)
    assert not torch.any(model.advance_substep())
    assert not torch.any(model.preview_velocity_command(torch.tensor([0.0, 10.0])))
    assert torch.equal(torch.random.get_rng_state(), rng)
    model.record_measurement(torch.ones(2), torch.ones(2) * 0.2, torch.ones(2))
    assert torch.all(model.vel == 0.2)
    assert not torch.any(model.sine_tracking_error)
    assert not torch.any(model.sine_physics_steps)


def test_measurement_error_and_initial_nonzero_target():
    model = sine_model(human_sine_phase_rad_range=(math.pi / 2, math.pi / 2))
    assert model.vel_cmd.item() == pytest.approx(0.03)
    model.record_measurement(torch.zeros(1), torch.tensor([0.01]), torch.zeros(1), accumulate=False)
    assert model.sine_tracking_error.item() == pytest.approx(-0.02)
    assert model.vel.item() == pytest.approx(0.01)
    assert model.acc_count.item() == 0


def test_zero_amplitude_and_exact_acceleration_boundary():
    model = sine_model(human_sine_velocity_amplitude_range=(0.0, 0.0), human_vel_max_acc=0.0)
    prepare(model)
    assert model.advance_substep().item() == 0
    assert not torch.any(model.preview_velocity_command(torch.tensor([0.0, 100.0])))
    sine_model(human_vel_max_acc=2 * math.pi * 0.03 / 2.0)
    with pytest.raises(ValueError, match="human_vel_max_acc"):
        sine_model(human_vel_max_acc=2 * math.pi * 0.03 / 2.0 - 1e-10)


@pytest.mark.parametrize("overrides", [
    {"human_sine_velocity_amplitude_range": (-0.01, 0.03)},
    {"human_sine_velocity_amplitude_range": (0.04, 0.03)},
    {"human_sine_velocity_amplitude_range": (0.01,)},
    {"human_sine_velocity_amplitude_range": (0.01, float("nan"))},
    {"human_sine_period_s_range": (0.0, 2.0)},
    {"human_sine_period_s_range": (-1.0, 2.0)},
    {"human_sine_period_s_range": (3.0, 2.0)},
    {"human_sine_period_s_range": (2.0, float("inf"))},
    {"human_sine_period_s_range": None},
    {"human_sine_period_s_range": (1e-50, 2.0), "human_sine_velocity_amplitude_range": (0, 0)},
    {"human_sine_period_s_range": (2.0, 1e100)},
    {"human_sine_phase_rad_range": (1.0, -1.0)},
    {"human_sine_phase_rad_range": (0.0, float("nan"))},
    {"human_sine_phase_rad_range": (-3e38, 3e38)},
    {"human_sine_velocity_amplitude_range": (0.01, 0.5)},
])
def test_invalid_sine_configuration_fails_early(overrides):
    with pytest.raises(ValueError):
        sine_model(**overrides)


@pytest.mark.parametrize("offsets", [torch.tensor([]), torch.zeros(1, 1), torch.tensor([-0.1]),
                                      torch.tensor([float("nan")]), torch.tensor([float("inf")]),
                                      torch.tensor([1j])])
def test_invalid_preview_offsets(offsets):
    with pytest.raises(ValueError):
        sine_model().preview_velocity_command(offsets)


def test_preview_type_mode_and_lifecycle_errors():
    with pytest.raises(TypeError):
        sine_model().preview_velocity_command([0.0])
    model = HumanBehaviorModel(make_cfg(human_behavior_type="sine"), 1, "cpu")
    with pytest.raises(RuntimeError, match="Reset"):
        model.preview_velocity_command(torch.zeros(1))
    with pytest.raises(RuntimeError, match="prepare_step"):
        sine_model().advance_substep()
    for mode in ("cooperative", "random-walk", "random", "disturbed"):
        # New fields are not validated or sampled for an old mode.
        old = make_model(mode, human_sine_period_s_range=(0, 0))
        with pytest.raises(ValueError, match="only supported"):
            old.preview_velocity_command(torch.zeros(1))
        for key, value in old.get_state().items():
            if key.startswith("human_sine_"):
                assert not torch.any(value)
    model = sine_model()
    prepare(model)
    with pytest.raises(ValueError, match="fixed physics timestep"):
        prepare(model, dt=0.1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_sine_cuda_execution_and_cpu_offsets():
    model = HumanBehaviorModel(make_cfg(human_behavior_type="sine"), 4, "cuda")
    model.reset(torch.arange(4, device="cuda"), torch.zeros(4, device="cuda"))
    expected = model.preview_velocity_command(torch.tensor([1 / 180], dtype=torch.float64))
    prepare(model)
    torch.testing.assert_close(model.advance_substep(), expected, rtol=0, atol=1e-8)
    assert expected.device.type == "cuda"
    assert expected.dtype == torch.float32
