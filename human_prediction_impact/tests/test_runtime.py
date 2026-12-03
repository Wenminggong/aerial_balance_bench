"""Exercise the actual streaming loop with CPU tensors and a fake autoresetting plant."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from environments.evaluation.unified_tracking_evaluator import UnifiedTrackingEvaluator, UnifiedTrackingEvaluatorCfg
from environments.tasks.unified_tracking_task import TRAJECTORY_TYPE_TO_ID
from human_prediction_impact.protocol import load_protocol
from human_prediction_impact.runtime import run_compact
from human_prediction_impact.storage import COMMAND_FIELDS, HUMAN_FIELDS, PAIR_FIELDS, load_raw, write_json
from human_prediction_impact.evaluation.analyze import analyze_run
from human_prediction_impact.evaluation.report import generate_report


class FakePlant:
    def __init__(self, reference_types=("constant", "constant")):
        self.unwrapped = self
        self.reference_types = reference_types
        self.num_envs, self.device, self.max_episode_length = 2, "cpu", 5
        self.step_dt, self.physics_dt = .1, .1/3
        self.cfg = SimpleNamespace(decimation=3, episode_length_s=.5, velocity_interface=SimpleNamespace(max_acc=5.),
                                   max_theta=.7, beam_position_min=0., beam_position_max=.7,
                                   unified_tracking_task=SimpleNamespace(max_error_for_failure=.5))
        self.evaluator = UnifiedTrackingEvaluator(UnifiedTrackingEvaluatorCfg(episode_length_s=.5, num_eval_episodes=2,
                                                                              steady_state_window_s=.2), 2, "cpu", .1)
        self.robustness = SimpleNamespace(human_behavior=object(), get_state=self.human_state)
        self.reset()

    def human_state(self):
        command = .1*torch.sin(self.counter.double()*self.step_dt*2*torch.pi/4)
        return dict(human_pos_z=torch.zeros(2), human_vel_z=command.float(), human_acc_z=torch.zeros(2),
                    human_target_vel_z=command.float())

    def snapshot(self):
        fields = {key: torch.zeros(2) for key in (*PAIR_FIELDS, *COMMAND_FIELDS)}
        fields.update(human_sine_velocity_amplitude=torch.full((2,), .1), human_sine_period_s=torch.full((2,), 4.),
                      human_sine_phase_rad=torch.zeros(2), pb=self.obs[:, 0].clone(), pg=torch.zeros(2),
                      transition_observation=self.obs.clone(), trajectory_type_id=self.trajectory_type_id,
                      **self.human_state())
        return fields

    def reset(self):
        self.counter = torch.zeros(2, dtype=torch.long)
        self.global_step = 0
        self.trajectory_type_id = torch.tensor([TRAJECTORY_TYPE_TO_ID[t] for t in self.reference_types])
        self.obs = torch.zeros((2, 11))
        return {"policy": self.obs.clone()}, {"step": self.snapshot()}

    def step(self, actions):
        self.counter += 1
        self.global_step += 1
        self.obs[:, 0] = self.counter.float()*.01
        terminated = torch.tensor([self.global_step == 2, False])
        truncated = torch.tensor([False, self.global_step == 5])
        before_reset = self.snapshot()
        if terminated[0]:
            self.counter[0] = 0
            self.obs[0] = 999  # returned post-autoreset observation must not replace terminal
            self.trajectory_type_id[0] = TRAJECTORY_TYPE_TO_ID["triangle"]
        return {"policy": self.obs.clone()}, torch.zeros(2), terminated, truncated, {"step": before_reset}


class FakePolicy:
    def __init__(self, plant, method):
        self.plant, self.human_motion_method = plant, method
        self.human_velocity_preview_offsets_s = torch.tensor([0., .1, .2])
        from baselines.frozen_human_predictor import FrozenHumanPredictor
        from utils.human_velocity_preview import FROZEN_METHODS
        self.predictor = FrozenHumanPredictor(method, 2, "cpu", plant.step_dt, 2) if method in FROZEN_METHODS else None
        self.reset_ids = []

    def reset(self, ids=None):
        if self.predictor is not None:
            self.predictor.reset(slice(None) if ids is None else ids)
        self.reset_ids.append(None if ids is None else ids.clone())

    def get_resolved_metadata(self):
        resolved = {"resolved_policy_config": {"human_motion": {"arj": {"lambda_j": 1.}}}}
        if self.predictor is not None:
            resolved["frozen_velocity_model"] = self.predictor.model
        return resolved

    def act(self, obs, extras):
        v = self.plant.human_state()["human_vel_z"]
        method = self.human_motion_method
        measured = v if method != "reactive" else torch.zeros_like(v)
        preview = measured[:, None].expand(2, 3)
        if method == "oracle_sine":
            t = self.plant.counter.double()[:, None]*.1 + self.human_velocity_preview_offsets_s.double()
            preview = (torch.tensor(.1, dtype=torch.float32).double()*torch.sin(t*2*torch.pi/4)).float()
        self.state = {"policy_human_velocity_measurement_z": measured,
                      "policy_human_velocity_preview": preview,
                      "acados_nmpc_solver_status": torch.zeros(2), "acados_nmpc_fallback": torch.zeros(2),
                      "acados_nmpc_solver_time": torch.ones(2)*.001}
        if self.predictor is not None:
            self.predictor.update(obs["policy"][:, :11], measured)
            self.state.update(policy_human_velocity_preview=self.predictor.preview(),
                              policy_frozen_preview_state=self.predictor.compact)
        if method == "augment_random_jerk":
            self.state.update(policy_arj_human_state=torch.stack([v, v*0, v*0], dim=-1).double(),
                              policy_arj_fallback=torch.zeros(2, dtype=torch.bool),
                              policy_arj_covariance_repaired=torch.zeros(2, dtype=torch.bool),
                              policy_arj_covariance_diag=torch.ones((2, 6), dtype=torch.float64),
                              policy_arj_innovation=torch.zeros((2, 5), dtype=torch.float64))
        return torch.zeros((2, 1))

    def get_state(self):
        return self.state


@pytest.mark.parametrize("method", ["reactive", "measured_velocity", "augment_random_jerk", "oracle_sine"])
def test_full_cpu_loop_evaluator_and_analysis(tmp_path, method):
    study, output = tmp_path, tmp_path / method
    output.mkdir()
    write_json(study / "budget.json", {"limit_bytes": 100*1024**2, "reserve_bytes": 0})
    cfg = load_protocol()
    cfg.update(chunk_steps=2, bootstrap_samples=10)
    task = {"method": method, "condition": {"delay": 0, "tau_ms": 0, "horizon": 2}}
    plant = FakePlant()
    policy = FakePolicy(plant, method)
    run_compact(plant, policy, 666, output, {"protocol": cfg, "task": task, "study": str(study)}, lambda infos: {})
    raw = load_raw(output / "rollout.h5")
    assert raw["lengths"].tolist() == [2, 5]
    assert raw["terminal_observations"][0, 0] == pytest.approx(.02)
    assert np.all(raw["observations"][2:, 0] == 0)
    runtime = json.loads((output / "runtime.json").read_text())
    assert runtime["benchmark"]["completed_episodes"] == 2
    assert runtime["benchmark"]["constant_completed_episodes"] == 2
    assert runtime["benchmark"]["sine_completed_episodes"] == 0
    assert runtime["benchmark"]["triangle_completed_episodes"] == 0
    assert np.isfinite(runtime["benchmark"]["constant_success_rate"])
    assert np.isfinite(runtime["benchmark"]["constant_steady_state_error"])
    assert len(policy.reset_ids) == 3
    summary = analyze_run(output)
    assert summary["episodes"] == 2
    assert summary["mae"] == pytest.approx((.015+.03)/2)
    assert summary["survival"] == .5
    assert summary["preview_max_abs_error"] < 1e-6
    manifest = {"status": "running", "tasks": [{**task, "status": "complete", "completed_path": method}]}
    generate_report(study, manifest, cfg)
    assert (study / "tables/results.csv").exists()
    assert (study / "figures/horizon.svg").exists()
    assert "Oracle" in (study / "report.md").read_text()


def test_collector_preserves_per_environment_reference_type_across_autoreset(tmp_path):
    write_json(tmp_path / "budget.json", {"limit_bytes": 100*1024**2, "reserve_bytes": 0})
    output = tmp_path / "mixed"
    output.mkdir()
    plant = FakePlant(reference_types=("constant", "sine"))
    policy = FakePolicy(plant, "reactive")
    task = {"method": "reactive", "condition": {"delay": 0, "tau_ms": 0, "horizon": 2}}
    run_compact(plant, policy, 666, output,
                {"protocol": load_protocol(), "task": task, "study": str(tmp_path)}, lambda infos: {})
    metrics = json.loads((output / "runtime.json").read_text())["benchmark"]
    assert metrics["completed_episodes"] == 2
    assert metrics["constant_completed_episodes"] == 1
    assert metrics["sine_completed_episodes"] == 1
    assert metrics["triangle_completed_episodes"] == 0
