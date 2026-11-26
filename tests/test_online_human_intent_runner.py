from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from online_human_intent_control.config import load_experiment
from online_human_intent_control.reporting import RolloutRecorder, episode_metrics, generate_report, save_yaml, summarize_run
from online_human_intent_control.runner import run_loop
from test_acados_nmpc_policy import fields, observation
from test_online_human_intent_policy import controller, make_online


class FakeEnv:
    """A measured transition fixture, deliberately returning reset observations on done."""
    num_envs = 2
    device = "cpu"
    max_episode_length = 4

    def __init__(self):
        self.unwrapped = self
        self.human = torch.zeros(2)
        self.robustness = SimpleNamespace(get_state=lambda: {"human_vel_z": self.human})

    def reset(self):
        self.count = 0
        self.completed = 0
        self.commands = torch.zeros(2)
        self.human.zero_()
        self.raw = observation(2, 6)
        return {"policy": self.raw.clone()}, {"benchmark": {}}

    def step(self, actions):
        self.count += 1
        self.commands += actions[:, 0]
        p = torch.tensor([.2 + .01*self.count, .5 - .01*self.count])
        self.human[:] = torch.tensor([.1 + .01*self.count, -.2 - .01*self.count])
        terminal = torch.tensor([self.count == 2, False])
        timeout = torch.tensor([False, self.count == 4])
        self.completed += int((terminal | timeout).sum())
        snapshot = {"pb": p.clone(), "pg": torch.full((2,), .35), "human_vel_z": self.human.clone(),
                    "command_z": self.commands.clone(), "executed_command_z": self.commands.clone()}
        self.raw[:, 0] = p
        done = terminal | timeout
        self.raw[done, 0] = .65  # Must NOT be used as terminal pb_after.
        self.human[done] = 0.   # Current measurement for next decision must use reset state.
        self.commands[done] = 0.
        return {"policy": self.raw.clone()}, torch.zeros(2), terminal, timeout, {
            "step": snapshot, "benchmark": {"completed_episodes": self.completed, "constant_success_rate": .123}}


def experiment():
    return load_experiment(overrides={"control": {"strategy": "follow"},
                                     "runner": {"target_episodes": 2, "max_steps": 4}})


def test_runner_retains_terminal_transition_and_resets_only_selected_rows(controller, tmp_path):
    cfg = experiment()
    policy = make_online(strategy="follow")
    recorder = RolloutRecorder(2, fields(6))
    outcome = run_loop(FakeEnv(), policy, cfg, recorder)
    data = recorder.arrays()
    assert outcome["status"] == "complete"
    np.testing.assert_array_equal(data["episode_id"], [[0, 0], [0, 0], [1, 0], [1, 0]])
    assert data["step_pb"][1, 0] == pytest.approx(.22)
    assert data["observations"][2, 0, 0] == pytest.approx(.65)
    assert data["estimate"][1, 0] == pytest.approx(.215)  # Includes terminal p=.22, not reset p=.65.
    assert data["estimate"][2, 0] == pytest.approx(.23)   # Window reset; first new post measurement.
    assert data["estimate"][2, 1] == pytest.approx(.48)   # Other environment keeps its history.
    assert data["current_human_velocity"][2, 0] == 0
    assert data["step_human_vel_z"][1, 0] == pytest.approx(.12)
    np.testing.assert_allclose(data["acados_nmpc_human_velocity_z_used"], data["current_human_velocity"])
    assert not data["policy_control_active"][2, 0]
    assert data["policy_control_active"][2, 1]
    np.testing.assert_allclose(data["policy_predictor_command_z"], data["step_command_z"], atol=1e-8)
    summary = generate_report(data, cfg, tmp_path, benchmark=outcome["benchmark"], plots=False)
    assert summary["completed_episodes"] == 2
    assert summary["unfinished_episodes"] == 1
    assert summary["terminated_episodes"] == 1
    assert summary["benchmark"]["constant_success_rate"] == .123
    assert summary["metrics"]["ball_last5_mae"]["valid_episodes"] == 0
    assert summary["timing"]["decision_wall_time"]["samples"] == 4  # Batch timing, not 8 calls.
    np.savez_compressed(tmp_path / "rollout.npz", **data)
    save_yaml(cfg, tmp_path / "resolved_config.yaml")
    save_yaml(outcome, tmp_path / "run_status.yaml")
    save_yaml(outcome["benchmark"], tmp_path / "benchmark_metrics.yaml")
    regenerated = summarize_run(tmp_path, plots=True)
    assert (tmp_path / "error_curves.png").stat().st_size > 1000
    assert regenerated["completed_episodes"] == summary["completed_episodes"]
    assert regenerated["metrics"]["ball_full_mae"] == summary["metrics"]["ball_full_mae"]


def test_estimator_failure_keeps_transition_and_does_not_fallback(controller, monkeypatch, tmp_path):
    policy = make_online()
    def fail(sample):
        raise FloatingPointError("synthetic posterior failure")
    monkeypatch.setattr(policy.estimator, "update", fail)
    recorder = RolloutRecorder(2, fields(6))
    with pytest.raises(FloatingPointError, match="posterior failure"):
        run_loop(FakeEnv(), policy, experiment(), recorder)
    assert len(recorder.rows) == 1
    assert policy.pending_before is not None
    data = recorder.arrays()
    assert np.isnan(data["estimate"]).all()
    assert np.isfinite(data["step_pb"]).all()
    summary = generate_report(data, experiment(), tmp_path, status="failed", plots=False)
    assert summary["status"] == "failed"
    assert summary["unfinished_episodes"] == 2


def test_wait_termination_is_not_counted_as_activation(controller):
    cfg = experiment()
    cfg["control"]["strategy"] = "wait_then_hold"
    policy = make_online(strategy="wait_then_hold", wait=1.)
    recorder = RolloutRecorder(2, fields(6))
    run_loop(FakeEnv(), policy, cfg, recorder)
    rows = episode_metrics(recorder.arrays(), cfg)
    assert not any(row["controlled"] for row in rows)
    assert all(np.isnan(row["activation_time_s"]) for row in rows)
    assert all(row["nmpc_failure_steps"] == 0 for row in rows)


def test_first_episode_cohort_keeps_every_autoreset_transition(controller, tmp_path):
    class RepeatedEarlyTermination(FakeEnv):
        def step(self, actions):
            obs, reward, terminated, truncated, infos = super().step(actions)
            if self.count == 3:
                terminated[0] = True  # A second completed episode must not end the run.
            return obs, reward, terminated, truncated, infos

    cfg = experiment()
    cfg["experiment"]["runner"]["first_episode_only"] = True
    recorder = RolloutRecorder(2, fields(6), profile="compact")
    outcome = run_loop(RepeatedEarlyTermination(), make_online(strategy="follow"), cfg, recorder)
    data = recorder.arrays()
    assert outcome["completed_episodes"] == 2
    assert len(recorder.rows) == 4
    assert data["observations"].shape == (4, 2, 11)
    np.testing.assert_array_equal(data["sample_valid"], [[1, 1], [1, 1], [0, 1], [0, 1]])
    assert np.isfinite(data["estimate"]).all()  # Extra episodes are retained, never blanked.
    assert data["step_pb"][2, 0] == pytest.approx(.23)
    summary = generate_report(data, cfg, tmp_path, plots=False)
    assert summary["completed_episodes"] == 2
    assert summary["terminated_episodes"] == 1
    assert summary["archived_episodes"] == 4
    assert summary["additional_autoreset_episodes"] == 2
    assert summary["unfinished_episodes"] == 0
    import csv
    with (tmp_path / "episodes.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4
    assert sum(row["evaluation_cohort"] == "True" for row in rows) == 2
    with (tmp_path / "error_curves.csv").open() as stream:
        curves = list(csv.DictReader(stream))
    assert [int(row["ball_samples"]) for row in curves] == [2, 2, 1, 1]


def test_suite_comparison_uses_cohort_and_generates_figures(controller, tmp_path):
    from online_human_intent_control.comparison import compare_suite
    cfg = experiment()
    cfg["experiment"]["runner"]["first_episode_only"] = True
    recorder = RolloutRecorder(2, fields(6), profile="compact")
    outcome = run_loop(FakeEnv(), make_online(strategy="follow"), cfg, recorder)
    run = tmp_path / "runs/window_average__follow__middle"
    run.mkdir(parents=True)
    generate_report(recorder.arrays(), cfg, run, benchmark={"constant_success_rate": .5}, plots=False)
    rows = compare_suite(tmp_path)
    assert len(rows) == 1
    assert rows[0]["completed_episodes"] == 2
    assert rows[0]["archived_episodes"] == 3
    for name in ("performance_comparison.png", "error_trajectories.pdf", "comparison.csv", "report.md", "report_zh.md"):
        assert (tmp_path / "comparison" / name).stat().st_size > 100


def test_primary_metrics_exclude_early_termination_but_keep_all_records(controller, tmp_path):
    cfg = experiment()
    cfg['environment']['env']['episode_length_s'] = 4*cfg['step_dt']
    cfg['experiment']['runner']['first_episode_only'] = True
    policy = make_online(strategy='follow')
    recorder = RolloutRecorder(2, fields(6), profile='compact')
    outcome = run_loop(FakeEnv(), policy, cfg, recorder)
    summary = generate_report(recorder.arrays(), cfg, tmp_path, status=outcome['status'], plots=False)
    assert summary['completed_episodes'] == 2
    assert summary['terminated_episodes'] == 1
    assert summary['full_horizon_episodes'] == 1
    assert summary['archived_episodes'] == 3
    assert summary['full_horizon_metrics']['ball_full_mae']['mean'] == pytest.approx(.125)
    assert summary['metrics']['ball_full_mae']['mean'] == pytest.approx(.13)
    import csv
    with (tmp_path/'error_curves_full_horizon.csv').open() as stream:
        curves = list(csv.DictReader(stream))
    assert len(curves) == 4
    assert all(int(row['ball_samples']) == 1 for row in curves)
