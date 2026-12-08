"""Runner/reset/logging and diagnostic windows without an Isaac runtime."""

from __future__ import annotations

import ast
import csv
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from scripts.random_policy_eval import _build_env_cfg, _make_output_dir, run_rollout
from aerial_balance_bench.baselines.random_policy import RandomPolicy, RandomPolicyCfg, resolve_random_policy_cfg
from aerial_balance_bench.utils.hover_diagnostics import HoverDiagnostics, HoverDiagnosticsCfg
from aerial_balance_bench.utils.io import append_csv_row


ROOT = Path(__file__).resolve().parents[1]


class AutoResetEnv:
    """Two asynchronous environments with measured overshoot and terminal snapshots."""

    num_envs = 2
    step_dt = 1.0
    observation_fields = tuple(str(i) for i in range(11))

    def __init__(self):
        self.unwrapped = self
        self.obs = torch.zeros(2, 11)
        self.commands = torch.zeros(2)
        self.length = torch.zeros(2, dtype=torch.long)
        self.completed = 0

    def reset(self):
        self.obs.zero_()
        self.commands.zero_()
        self.length.zero_()
        return {"policy": self.obs}, {"benchmark": {"completed_episodes": 0}}

    def step(self, actions):
        self.commands.add_(actions[:, 0])
        self.length += 1
        self.obs[:, 6] = self.length * 0.01
        self.obs[:, 7] = 0.06  # Physical overshoot must be retained.
        self.obs[:, 8] = 0.1
        terminated = torch.tensor([self.length[0] == 2, False])
        truncated = torch.tensor([False, self.length[1] == 3])
        done = terminated | truncated
        step = {"drz": self.obs[:, 6].clone(), "vrz": self.obs[:, 7].clone(),
                "arz": self.obs[:, 8].clone(), "command_z": self.commands.clone(),
                "human_vel_z": torch.full((2,), 0.02)}
        self.obs[done] = 0
        self.commands[done] = 0
        self.length[done] = 0
        self.completed += int(done.sum())
        return {"policy": self.obs}, torch.ones(2), terminated, truncated, {
            "step": step, "benchmark": {"completed_episodes": self.completed, "success_rate": 0.5},
        }


def test_async_reset_terminal_alignment_npz_and_csv(tmp_path):
    env = AutoResetEnv()
    policy = RandomPolicy(RandomPolicyCfg(seed=12), 2, "cpu", env.step_dt)
    payload, diagnostics, metrics = run_rollout(
        env, policy, max_steps=4, target_episodes=10,
        diagnostics_cfg=HoverDiagnosticsCfg(late_start_s=2),
    )
    assert metrics["completed_episodes"] == 3
    assert payload["episode_id"].tolist() == [[0, 0], [0, 0], [1, 0], [1, 1]]
    assert payload["observations"][:, 0, 6].tolist() == pytest.approx([0, 0.01, 0, 0.01])
    assert payload["step_drz"][:, 0].tolist() == pytest.approx([0.01, 0.02, 0.01, 0.02])
    assert payload["step_vrz"][1, 0] == pytest.approx(0.06)
    # First action after each reset accumulates from zero; every command agrees with the interface.
    np.testing.assert_allclose(payload["policy_command_velocity"], payload["step_command_z"], atol=1e-7)
    assert payload["policy_command_velocity"][2, 0] == payload["actions"][2, 0, 0]
    assert payload["policy_command_velocity"][3, 1] == payload["actions"][3, 1, 0]
    theta = payload["policy_ou_theta"]
    assert theta[0, 0] == theta[1, 0] and theta[2, 0] == theta[3, 0]
    assert theta[0, 0] != theta[2, 0] and theta[0, 1] == theta[2, 1]
    assert theta[2, 1] != theta[3, 1]
    assert all(row["ou_theta"] == theta[np.flatnonzero(payload["episode_id"][:, row["env_id"]] == row["episode_id"])[0], row["env_id"]]
               for row in diagnostics.rows)
    assert [row["end_status"] for row in diagnostics.rows] == ["terminated", "time_limit", "terminated", "unfinished"]
    assert [row["late_samples"] for row in diagnostics.rows] == [1, 2, 1, 0]
    assert diagnostics.rows[-1]["late_actual_velocity_mean"] is None
    summary = diagnostics.summary()
    assert summary["complete_episodes"] == 1 and summary["unfinished_episodes"] == 1
    assert summary["actual_velocity_exceed_count"] == 8
    assert not summary["statistical_acceptance_pass"]
    np.savez_compressed(tmp_path / "rollout.npz", **payload)
    with np.load(tmp_path / "rollout.npz") as saved:
        assert saved["step_human_vel_z"].shape == (4, 2)
        np.testing.assert_array_equal(saved["policy_ou_theta"], theta)
    for row in diagnostics.rows:
        append_csv_row(tmp_path / "hover_episodes.csv", row)
    with (tmp_path / "hover_episodes.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4 and rows[-1]["late_actual_velocity_mean"] == ""


def test_requested_episode_stop_keeps_parallel_unfinished_trajectory():
    env = AutoResetEnv()
    p = RandomPolicy(RandomPolicyCfg(), 2, "cpu", 1)
    payload, diagnostics, _ = run_rollout(env, p, max_steps=10, target_episodes=1,
                                         diagnostics_cfg=HoverDiagnosticsCfg())
    assert len(payload["actions"]) == 2
    assert [row["end_status"] for row in diagnostics.rows] == ["terminated", "unfinished"]


@pytest.mark.parametrize("n", [9, 10])
def test_acceptance_requires_ten_complete_episodes_and_per_episode_thresholds(n):
    cfg = HoverDiagnosticsCfg(late_start_s=0)
    d = HoverDiagnostics(n, 1, 0.05, cfg)
    state = {name: np.zeros(n) for name in ("ou_theta", "ou_std", "command_velocity", "velocity_clipped", "acceleration_clipped")}
    for i in range(4):
        vrz = np.full(n, 0.02 if i % 2 else -0.02)
        vrz[0] = 0.02  # One biased episode fails, despite acceptable population mean.
        d.update(state, {"vrz": vrz, "drz": np.zeros(n)}, np.zeros(n, dtype=bool), np.full(n, i == 3))
    summary = d.summary()
    assert summary["diagnostic_pass_episodes"] == n - 1
    assert summary["statistical_acceptance_pass"] == (n == 10)
    assert summary["late_actual_velocity_rms_median"] == pytest.approx(0.02)


def test_height_drift_and_abs_velocity_statistics_not_demeaned():
    d = HoverDiagnostics(1, 1, 0.05, HoverDiagnosticsCfg(late_start_s=2))
    state = {name: np.zeros(1) for name in ("ou_theta", "ou_std", "command_velocity", "velocity_clipped", "acceleration_clipped")}
    for i, (v, z) in enumerate(((0.1, 0.07), (-0.06, 0.08), (0.02, 0.09))):
        d.update(state, {"vrz": np.array([v]), "drz": np.array([z])}, np.array([False]), np.array([i == 2]))
    row = d.rows[0]
    assert row["full_actual_velocity_mean"] == pytest.approx(0.02)
    assert row["full_actual_velocity_rms"] == pytest.approx(np.sqrt((0.1**2 + 0.06**2 + 0.02**2) / 3))
    assert row["full_actual_velocity_abs_p95"] == pytest.approx(0.096)
    assert row["full_actual_velocity_exceed_count"] == 2
    assert row["full_actual_velocity_max_excess"] == pytest.approx(0.05)
    assert row["late_actual_velocity_mean"] == pytest.approx(-0.02)
    assert row["full_height_abs_max"] == pytest.approx(0.09)
    assert row["full_height_peak_to_peak"] == pytest.approx(0.02)
    assert row["full_height_end"] == pytest.approx(0.09)
    assert not row["full_height_pass"] and not row["late_mean_velocity_pass"]


def test_unique_output_directories_and_no_overwrite(tmp_path):
    config = {"logging": {"root_dir": str(tmp_path)}}
    first = _make_output_dir(config, 1, 2)
    assert _make_output_dir(config, 1, 2) != first
    (first / "rollout.npz").write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        _make_output_dir(config, 1, 2, first.name)
    assert (first / "rollout.npz").read_bytes() == b"existing"


def test_evaluation_writes_summary_after_isaac_style_environment_close(monkeypatch, tmp_path):
    """Real DirectRLEnv.close deletes scene, invalidating its num_envs property."""
    from scripts import random_policy_eval as runner

    class ClosingEnv(AutoResetEnv):
        def __init__(self, cfg, render_mode):
            super().__init__()
            self.scene = SimpleNamespace(num_envs=2)
            self.device = "cpu"
            self.task = SimpleNamespace(get_config_info=lambda: {})
            self.raw_observation_dim = 11
            self.reference_preview_offsets = ()
            self.max_episode_length = 3

        @property
        def num_envs(self):
            return self.scene.num_envs

        def close(self):
            del self.scene

    cfg = SimpleNamespace(
        interface_name="velocity", task_name="unified_tracking", episode_length_s=3,
        scene=SimpleNamespace(num_envs=2), sim=SimpleNamespace(device="cpu"),
        velocity_interface=SimpleNamespace(max_acc=5.0, max_velocity=0.0),
        reference_preview=SimpleNamespace(enabled=False, future_steps=0),
        **{name: SimpleNamespace() for name in ("target_position_evaluator", "trajectory_tracking_evaluator",
                                               "unified_tracking_evaluator")},
    )
    module = ModuleType("aerial_balance_bench.environments.aerial_balance_env")
    module.AerialBalanceEnv = ClosingEnv
    module.AerialBalanceEnvCfg = lambda: cfg
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(runner, "_build_env_cfg", lambda *args: cfg)
    args = SimpleNamespace(config=str(tmp_path / "input.yaml"), seed=123, episodes=2,
                           run_name="close_regression", video=False, headless=True)
    config = {"logging": {"root_dir": str(tmp_path)}, "runner": {"max_steps": 4}}
    runner._run_evaluation(args, config)
    output = tmp_path / "close_regression"
    assert (output / "rollout.npz").is_file()
    assert (output / "hover_episodes.csv").is_file()
    assert (output / "hover_summary.yaml").is_file()
    with (output / "summary.csv").open() as stream:
        summary = next(csv.DictReader(stream))
    assert summary["num_envs"] == "2" and summary["completed_episodes"] == "2"
    assert (tmp_path / "summary.csv").is_file()


@pytest.mark.parametrize("existing_output", [False, True])
def test_main_reports_errors_before_kit_shutdown_and_checks_names_before_launch(
    monkeypatch, tmp_path, capsys, existing_output,
):
    from scripts import random_policy_eval as runner

    calls = []

    class FakeLauncher:
        @staticmethod
        def add_app_launcher_args(parser):
            parser.add_argument("--device", default="cuda:0")

        def __init__(self, args):
            calls.append("launch")
            self.app = SimpleNamespace(close=self.close)

        @staticmethod
        def close():
            calls.append("close")
            raise SystemExit(0)  # Simulate Kit terminating Python during close.

    module = ModuleType("omni.isaac.lab.app")
    module.AppLauncher = FakeLauncher
    monkeypatch.setitem(sys.modules, module.__name__, module)
    config_path = tmp_path / "input.yaml"
    config_path.write_text(yaml.safe_dump({"logging": {"root_dir": str(tmp_path)}}))
    monkeypatch.setattr(sys, "argv", ["random_policy_eval.py", "--config", str(config_path), "--run_name", "existing"])

    def fail(*args):
        raise RuntimeError("original evaluation failure")

    monkeypatch.setattr(runner, "_run_evaluation", fail)
    if existing_output:
        (tmp_path / "existing").mkdir()
        with pytest.raises(FileExistsError, match="Choose a new --run_name"):
            runner.main()
        assert calls == []
    else:
        with pytest.raises(SystemExit):
            runner.main()
        assert calls == ["launch", "close"]
        assert "RuntimeError: original evaluation failure" in capsys.readouterr().err


def test_random_hover_yaml_uses_supported_human_strength_and_resolves_shared_limits():
    config = yaml.safe_load((ROOT / "environments/configs/human_cooperative_random_eval.yaml").read_text())
    original = yaml.safe_load((ROOT / "environments/configs/human_cooperative_eval.yaml").read_text())
    # The random-hover example selects a narrower cooperative strength profile.
    # The plant, timing and disturbance settings are shared with the base YAML.
    gains = ("human_angle_kp", "human_angle_ti", "human_angle_td", "human_vel_kp")
    gain_keys = {gain + suffix for gain in gains for suffix in ("_min", "_max")}
    for key, value in original["robustness"].items():
        if key not in gain_keys:
            assert config["robustness"][key] == value
    for gain in gains:
        low, high = gain + "_min", gain + "_max"
        assert (original["robustness"][low] <= config["robustness"][low]
                <= config["robustness"][high] <= original["robustness"][high])
    assert config["env"]["episode_length_s"] == config["unified_tracking_evaluator"]["episode_length_s"] == 30
    for key in ("action_delay_enabled", "velocity_response_enabled", "ball_mass_variation_enabled", "controller_gain_variation_enabled"):
        assert config["robustness"][key] is False
    # Check each new robustness field against actual config defaults, without importing Isaac.
    tree = ast.parse((ROOT / "environments/robustness/robustness_manager.py").read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "RobustnessManagerCfg")
    keys = {node.target.id for node in cls.body if isinstance(node, ast.AnnAssign)}
    assert set(config["robustness"]) <= keys
    cfg = RandomPolicyCfg.from_dict(config["random_policy"])
    resolved = resolve_random_policy_cfg(cfg, interface_name=config["interface_name"], env_seed=config["env"]["seed"],
                                         interface_max_acc=config["velocity_interface"]["max_acc"],
                                         interface_max_velocity=config["velocity_interface"]["max_velocity"])
    assert resolved.max_acc == 0.5 and resolved.max_velocity == 0.10 and resolved.seed == 2026


def test_config_builder_synchronizes_duration_cli_device_and_control_period(monkeypatch):
    from scripts import random_policy_eval as runner

    monkeypatch.setattr(runner, "_cli_option_present", lambda option: option == "--device")
    args = SimpleNamespace(num_envs=2, device="cpu")
    cfg = SimpleNamespace(
        task_name="target_position", interface_name="velocity", episode_length_s=10,
        scene=SimpleNamespace(num_envs=1), sim=SimpleNamespace(device="cuda:0", dt=0.01), decimation=2,
        **{name: SimpleNamespace() for name in (
            "target_position_task", "trajectory_tracking_task", "unified_tracking_task", "reference_preview",
            "velocity_interface", "position_interface", "thrust_interface", "robustness",
            "target_position_evaluator", "trajectory_tracking_evaluator", "unified_tracking_evaluator")},
    )
    result = _build_env_cfg({"env": {"num_envs": 50, "episode_length_s": 30, "device": "cuda:0"},
                             "sim": {"dt": 0.005, "decimation": 4}}, 123, args, cfg)
    assert result.seed == 123 and result.scene.num_envs == 2 and result.sim.device == "cpu"
    assert result.sim.dt * result.decimation == pytest.approx(0.02)
    assert result.unified_tracking_evaluator.episode_length_s == 30
    assert result.target_position_evaluator.episode_length_s == 30
    assert result.trajectory_tracking_evaluator.episode_length_s == 30


def test_commands_agree_with_real_velocity_interface_under_stricter_limits():
    # Execute the real interface method while avoiding Isaac controller construction.
    path = ROOT / "environments/interfaces/velocity_interface.py"
    cls = next(node for node in ast.parse(path.read_text()).body if isinstance(node, ast.ClassDef)
               and node.name == "VelocityInterface")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "pre_physics_step")
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    cfg = resolve_random_policy_cfg(RandomPolicyCfg(), interface_name="velocity", interface_max_velocity=0.012,
                                     interface_max_acc=0.03, env_seed=123)
    policy = RandomPolicy(cfg, 2, "cpu", 0.02)
    interface = SimpleNamespace(cfg=cfg, device=torch.device("cpu"), delta_velocity_limit=0.03 * 0.02,
                                command_velocity=torch.zeros(2, 3), get_command_state=lambda: {})
    obs = torch.zeros(2, 11)
    obs[:, 6] = torch.tensor([-0.2, 0.2])
    for i in range(100):
        if i == 50:
            policy.reset([0])
            interface.command_velocity[0] = 0
        actions = policy.act(obs)
        namespace["pre_physics_step"](interface, actions)
        torch.testing.assert_close(interface.command_velocity[:, 2:3], policy.command_velocity, rtol=0, atol=1e-8)
        assert interface.command_velocity.abs().max() <= 0.012 + 1e-8


@pytest.mark.parametrize("values", [{"late_start_s": -1}, {"height_tolerance": float("nan")}, {"mean_velocity_tolerance": -1}])
def test_invalid_diagnostic_config(values):
    with pytest.raises(ValueError):
        HoverDiagnosticsCfg(**values)
