"""Composite-study protocol, real OU input hook and first-episode audits on CPU."""

from __future__ import annotations

import csv
import json
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch
import yaml

from environments.robustness.robustness_manager import RobustnessManager, RobustnessManagerCfg
from human_prediction_impact.evaluation.analyze import analyze_run
from human_prediction_impact.evaluation.grid_preflight import verify_grid_preflight
from human_prediction_impact.evaluation.grid_report import interaction_contrasts
from human_prediction_impact.evaluation.report import generate_report
from human_prediction_impact.protocol import (
    DEFAULT_CONFIG,
    GRID_CONFIG,
    Condition,
    generate_configs,
    load_protocol,
    preflight_tasks,
    study_methods,
    tasks,
)
from human_prediction_impact.runtime import run_compact
from human_prediction_impact.storage import (
    COMMAND_FIELDS,
    OU_FIELD,
    load_raw,
    pairing_fields,
    verify_pairing,
    write_json,
)
from human_prediction_impact.tests.test_runtime import FakePlant, FakePolicy
from human_prediction_impact.tests.test_study import launcher


@pytest.mark.parametrize("mode", ["cooperative", "random-walk"])
@pytest.mark.parametrize("design,count,pre", [(DEFAULT_CONFIG, 48, 6), (GRID_CONFIG, 27, 3)])
def test_composite_protocol(mode, design, count, pre, tmp_path):
    cfg = load_protocol(design, human_behavior=mode)
    schedule = tasks(cfg)
    assert len(schedule) == len({t["id"] for t in schedule}) == count
    assert len(preflight_tasks(cfg)) == pre
    predictor = "ou_recenter" if mode == "random-walk" else "cooperative_feedback_history"
    assert study_methods(cfg) == ("reactive", "measured_velocity", predictor)
    assert {t["method"] for t in preflight_tasks(cfg)} == set(study_methods(cfg))
    assert not ({"period_s_range", "human_max_acc"} & cfg.keys())
    if design == DEFAULT_CONFIG:
        assert sum(t["coarse"] for t in schedule) == 21
    path = tmp_path / "protocol.yaml"
    path.write_text(yaml.safe_dump(cfg))
    assert load_protocol(path) == cfg
    with pytest.raises(ValueError, match="mismatch"):
        load_protocol(path, human_behavior="sine")
    with pytest.raises(ValueError, match="oracle_sine"):
        generate_configs(cfg, {**schedule[0], "method": "oracle_sine"}, tmp_path, tmp_path)
    plant, run = generate_configs(cfg, schedule[-1], tmp_path, tmp_path)
    sine, sine_run = generate_configs(load_protocol(design), {**schedule[-1], "method": "augment_random_jerk"}, tmp_path, tmp_path)
    assert run["policy_overrides"]["human_motion"]["method"] == predictor
    sine_run["policy_overrides"]["human_motion"]["method"] = predictor
    assert run["policy_overrides"] == sine_run["policy_overrides"]
    for key in plant.keys() - {"robustness"}:
        assert plant[key] == sine[key]
    params = plant["robustness"]
    assert params["human_behavior_type"] == mode
    assert params["human_vel_max_acc"] == 0.5 and params["human_pos_feedback_sample"]
    assert params["external_disturbance_ou_mu"] == 0 and params["human_ou_enabled"]
    assert params["external_disturbance_ou_sigma_range"] == [0.01, 0.05]
    theta, clip = ([0.1, 0.3], 0.1) if mode == "random-walk" else ([0.5, 1.0], 0.03)
    assert params["external_disturbance_ou_theta_range"] == theta
    assert params["external_disturbance_ou_clip"] == clip


@pytest.mark.parametrize("mode", ["cooperative", "random-walk"])
@pytest.mark.parametrize("design", [DEFAULT_CONFIG, GRID_CONFIG])
def test_calibrated_arj_only_changes_selected_policy(mode, design, tmp_path):
    from baselines.acados_nmpc_policy import AcadosNMPCPolicyCfg

    original = load_protocol(design, human_behavior=mode)
    calibrated = load_protocol(design, human_behavior=mode, calibrated_arj=True)
    path = tmp_path / "protocol.yaml"
    path.write_text(yaml.safe_dump(calibrated))
    assert load_protocol(path) == calibrated
    original.pop("prediction_method")  # previously resolved ARJ schedule
    for task in tasks(original)[:3]:
        plant, run = generate_configs(calibrated, task, tmp_path, tmp_path)
        old_plant, old_run = generate_configs(original, task, tmp_path, tmp_path)
        assert plant == old_plant
        policy = run["policy_overrides"]
        if task["method"] == "augment_random_jerk":
            parsed = AcadosNMPCPolicyCfg.from_dict(policy)
            assert parsed.human_motion.arj.lambda_j == calibrated["arj_parameters"]["lambda_j"]
            assert policy["human_motion"].pop("arj") == calibrated["arj_parameters"]
        assert policy == old_run["policy_overrides"]
    with pytest.raises(ValueError, match="requires random-walk or cooperative"):
        load_protocol(design, human_behavior="sine", calibrated_arj=True)


class CompositePlant(FakePlant):
    """Use the real model/manager; simulate only joint tracking and the episode clock."""

    def __init__(self, cfg, failure_step):
        self.failure_step = failure_step
        robust = RobustnessManagerCfg(
            enabled=True,
            external_disturbance_enabled=True,
            human_behavior_type=cfg["human_behavior"],
            **cfg["human_parameters"],
        )
        self.manager = RobustnessManager(robust, 2, "cpu")
        super().__init__()
        self.step_dt = 1 / 60
        self.physics_dt = self.step_dt / 3
        self.robustness = self.manager
        self.drone_rope_plank = SimpleNamespace(data=SimpleNamespace(joint_pos=torch.zeros(2, 1)))
        self.slider_holder_joint_ids = [0]
        self.task = SimpleNamespace(get_reference=lambda steps: (torch.zeros(2), torch.zeros(2)))

    def reset(self):
        self.manager.human_behavior.reset(torch.arange(2), torch.zeros(2))
        return super().reset()

    def human_state(self):
        return self.manager.human_behavior.get_state()

    def snapshot(self):
        fields = {k: v.clone() for k, v in self.manager.get_state().items() if "sine" not in k}
        fields.update({k: torch.zeros(2) for k in COMMAND_FIELDS})
        fields.update(
            pg=torch.zeros(2),
            pb=self.obs[:, 0].clone(),
            transition_observation=self.obs.clone(),
            delay_step=torch.zeros(2),
            velocity_response_tau_s=torch.zeros(2),
            trajectory_type_id=self.trajectory_type_id,
        )
        return fields

    def step(self, actions):
        self.pb, self.theta, self.episode_length_buf = self.obs[:, 0], torch.zeros(2), self.counter
        self.manager.prepare_human_step(self)
        model = self.manager.human_behavior
        for _ in range(3):
            vel = model.advance_substep()
            model.record_measurement(torch.zeros(2), vel, torch.zeros(2))
        self.counter += 1
        self.global_step += 1
        self.obs[:, 0] = 0.01 * self.counter
        terminated = torch.tensor([self.global_step == self.failure_step, False])
        truncated = torch.tensor([False, self.global_step == 5])
        before_reset = self.snapshot()
        if terminated[0]:
            self.counter[0] = 0
            model.reset([0], torch.zeros(2))
            torch.rand(17)  # emulate unrelated reset-time draws
        return {"policy": self.obs.clone()}, torch.zeros(2), terminated, truncated, {"step": before_reset}


@pytest.mark.parametrize("mode", ["cooperative", "random-walk"])
def test_paired_rollouts_and_reports(mode, tmp_path):
    cfg = load_protocol(human_behavior=mode)
    cfg.update(chunk_steps=2, bootstrap_samples=10)
    write_json(tmp_path / "budget.json", {"limit_bytes": 100 * 1024**2, "reserve_bytes": 0})
    manifest = {"tasks": []}
    paths = []
    for i, method in enumerate(study_methods(cfg)):
        task = {"method": method, "condition": {"delay": 0, "tau_ms": 0, "horizon": 2}, "preflight": True}
        path = tmp_path / method
        plant = CompositePlant(cfg, failure_step=2 + i)
        policy = FakePolicy(plant, method)
        policy.human_velocity_preview_offsets_s = torch.arange(3) / 60
        run_compact_options = {"protocol": cfg, "task": task, "study": str(tmp_path)}
        run_compact(plant, policy, 666, path, run_compact_options, lambda infos: {})
        assert plant.robustness.human_ou_generator is None
        summary = analyze_run(path)
        assert 0 < summary["hand_speed_p95"] <= summary["hand_speed_max"]
        verify_grid_preflight(path, cfg, task["condition"])
        raw = load_raw(path / "rollout.h5")
        assert raw["lengths"].tolist() == [2 + i, 5]
        assert not any("sine" in k for k in raw["initial"])
        assert json.loads((path / "forecast.json").read_text())["oracle_command"] == {}
        if paths:
            verify_pairing(paths[0], path, mode)
            a = load_raw(paths[0] / "rollout.h5")
            np.testing.assert_array_equal(a[OU_FIELD][:, 1], raw[OU_FIELD][:, 1])
        paths.append(path)
        manifest["tasks"].append({**task, "status": "complete", "completed_path": method})

    retry = tmp_path / "retry"
    plant = CompositePlant(cfg, failure_step=4)
    policy = FakePolicy(plant, task["method"])
    policy.human_velocity_preview_offsets_s = torch.arange(3) / 60
    run_compact(plant, policy, 666, retry, run_compact_options, lambda infos: {})
    verify_pairing(paths[-1], retry, mode)
    np.testing.assert_array_equal(load_raw(retry / "rollout.h5")["human_vel_z"], raw["human_vel_z"])

    for design in (DEFAULT_CONFIG, GRID_CONFIG):
        report_cfg = load_protocol(design, human_behavior=mode)
        report_cfg["bootstrap_samples"] = 10
        generate_report(tmp_path, manifest, report_cfg)
        report = (tmp_path / "report.md").read_text()
        assert mode in report and "P95" in report and "Oracle" not in report
        with (tmp_path / "tables/paired_differences.csv").open() as f:
            pairs = {(r["candidate"], r["baseline"]) for r in csv.DictReader(f)}
        assert len(pairs) == 3 and (study_methods(cfg)[2], "reactive") in pairs

    with h5py.File(paths[-1] / "rollout.h5", "r+") as f:
        f[f"data/{OU_FIELD}"][1, 0] += 0.125  # exactly on the earlier terminal boundary
    with pytest.raises(ValueError, match="env=0 step=2"):
        verify_pairing(paths[0], paths[-1], mode)
    with pytest.raises(ValueError, match="OU drift"):
        verify_grid_preflight(paths[-1], cfg, task["condition"])


def test_resume_uses_saved_behavior_or_rejects_explicit_mismatch(tmp_path, monkeypatch, capsys):
    module = launcher()
    cfg = load_protocol(human_behavior="random-walk")
    (tmp_path / "protocol_resolved.yaml").write_text(yaml.safe_dump(cfg))
    (tmp_path / "manifest.yaml").write_text(
        yaml.safe_dump(dict(identity="test", tasks=tasks(cfg), preflight=preflight_tasks(cfg)))
    )
    write_json(tmp_path / "provenance/source_hashes.json", {})
    monkeypatch.setattr(module, "fingerprint", lambda cfg: ("test", {}))
    args = ["--resume", str(tmp_path), "--dry-run", "--skip-preflight"]
    assert module.main(args) == 0
    assert "random-walk" in capsys.readouterr().out
    with pytest.raises(ValueError, match="behavior mismatch"):
        module.main(args + ["--human-behavior", "cooperative"])


def test_grid_interaction_excludes_ci_after_ou_mismatch(tmp_path):
    cfg = load_protocol(GRID_CONFIG, human_behavior="random-walk")
    rows, groups = [], {}
    for d in [10, 30]:
        for tau in [100, 500]:
            cell = Condition(d, tau)
            groups[cell.key] = {}
            for method in study_methods(cfg)[1:3]:
                path = tmp_path / cell.key / method
                path.mkdir(parents=True)
                groups[cell.key][method] = {
                    "failure_penalized_rmse": np.ones(2),
                    "target_zone_fraction": np.ones(2),
                }
                rows.append(dict(condition=cell.key, method=method, path=path.relative_to(tmp_path)))
                with h5py.File(path / "rollout.h5", "w") as f:
                    f.attrs["metadata"] = json.dumps(dict(protocol=cfg, ou_seed=123, ou_stream_version=1))
                    f["lengths"] = [3, 2]
                    f["data/" + OU_FIELD] = np.zeros((3, 2))
                    initial = dict.fromkeys(pairing_fields("random-walk"), [0.0, 0.0])
                    initial.update(
                        observations=np.zeros((2, 11)),
                        delay_step=[d - 1, d + 1],
                        velocity_response_tau_s=[tau / 1000, tau / 1000],
                    )
                    for name, value in initial.items():
                        f["initial/" + name] = value
    assert all(r["status"] == "paired" for r in interaction_contrasts(tmp_path, cfg, rows, groups))
    with h5py.File(tmp_path / "d10_tau100_n30/measured_velocity/rollout.h5", "r+") as f:
        f["data/" + OU_FIELD][1, 1] = 0.01
    for row in interaction_contrasts(tmp_path, cfg, rows, groups):
        assert row["status"] == "unpaired" and row["ci_low"] is row["ci_high"] is None
        assert "env=1 step=2" in row["pairing_mismatch"]
