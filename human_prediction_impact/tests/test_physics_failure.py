"""Per-environment fault accounting, strict diagnostics and rotor time scaling."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from human_prediction_impact.evaluation.analyze import analyze_run
from human_prediction_impact.physics_monitor import PhysicsMonitor
from human_prediction_impact.protocol import Condition, generate_configs, load_protocol
from human_prediction_impact.runtime import run_compact
from human_prediction_impact.storage import PHYSICS_FAILURE, load_raw, write_json
from human_prediction_impact.tests.test_runtime import FakePlant, FakePolicy
from utils.drone_models.propulsor_model import rotor_filter_fraction


def test_physics_hz_preserves_throttle_pole(tmp_path):
    cfg = load_protocol(physics_hz=360, physics_failure_mode="isolate")
    task = {"condition": vars(Condition(delay=18)), "method": "measured_velocity"}
    plant, _ = generate_configs(cfg, task, tmp_path, tmp_path)
    assert plant["sim"] == {"dt": 1/360, "decimation": 6}
    reference = plant["velocity_interface"]["propulsor_reference_dt_s"]
    fraction = rotor_filter_fraction(1/360, reference)
    assert (1-fraction)**6 == pytest.approx((1-.43)**3)
    with pytest.raises(ValueError):
        load_protocol(physics_hz=100)


def test_joint_armature_is_applied_equally_to_the_plant_only(tmp_path):
    cfg = load_protocol(human_behavior="cooperative", passive_joint_armature=1e-4)
    for method in ("reactive", "measured_velocity", "cooperative_feedback_history"):
        task = {"condition": vars(Condition(delay=18)), "method": method}
        plant, run = generate_configs(cfg, task, tmp_path, tmp_path)
        assert plant["sim"] == {"dt": 1/180, "decimation": 3, "passive_joint_armature": 1e-4}
        assert "passive_joint_armature" not in run["policy_overrides"]
    for bad in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="passive_joint_armature"):
            load_protocol(passive_joint_armature=bad)


def test_fault_identification_and_analyzer_priority(tmp_path):
    robot = SimpleNamespace(joint_pos=torch.zeros(2, 3), joint_vel=torch.zeros(2, 3),
                            body_state_w=torch.zeros(2, 1, 13))
    env = SimpleNamespace(drone_rope_plank=SimpleNamespace(data=robot, joint_names=["a","b","c"]),
                          drone_body_ids=[0], ball=SimpleNamespace(data=SimpleNamespace(root_state_w=torch.zeros(2,13))),
                          pb=torch.zeros(2), theta=torch.zeros(2), control_interface=SimpleNamespace(
                              last_action=torch.zeros(2,1), executed_velocity=torch.zeros(2,3)))
    monitor = PhysicsMonitor(tmp_path)
    monitor.begin_step(320)
    monitor.record_actuation(torch.ones(2, 4), torch.ones(2, 5, 3), torch.zeros(2, 5, 3))
    monitor.observe(env, 2)
    robot.joint_vel[1, 2] = float("nan")
    with pytest.raises(FloatingPointError, match="step 320, substep 3"):
        monitor.observe(env, 3)
    record = json.loads((tmp_path/"failure.json").read_text())
    assert record["rows"][0]["invalid_components"] == {"joint_vel":[2]}
    assert record["rows"][0]["env_id"] == 1
    assert record["rows"][0]["actuation_finite"]
    assert record["rows"][0]["actuation_before_integration"]["applied_forces_body_N"][0] == [1., 1., 1.]
    assert record["rows"][0]["previous_substep"]["physics_substep"] == 2
    assert record["rows"][0]["previous_substep"]["joint_vel"] == [0., 0., 0.]
    (tmp_path/"rollout.partial.h5").touch()
    with pytest.raises(RuntimeError, match="step 320, substep 3"):
        analyze_run(tmp_path)
    (tmp_path/"failure.json").unlink()
    with pytest.raises(RuntimeError, match="Incomplete rollout"):
        analyze_run(tmp_path)


def test_isolation_repairs_only_faulty_rows_before_the_next_substep(tmp_path):
    robot = SimpleNamespace(joint_pos=torch.zeros(2, 1), joint_vel=torch.zeros(2, 1),
                            body_state_w=torch.zeros(2, 1, 13))
    ball = torch.zeros(2, 13)
    calls = []
    def reset_robot(ids):
        calls.append(("robot", ids.tolist()))
        robot.joint_pos[ids] = 0
    env = SimpleNamespace(
        cfg=SimpleNamespace(decimation=3), drone_body_ids=[0], pb=torch.tensor([.2, .3]), theta=torch.zeros(2),
        drone_rope_plank=SimpleNamespace(data=robot, joint_names=["rope"]), _reset_robot_state=reset_robot,
        ball=SimpleNamespace(data=SimpleNamespace(root_state_w=ball)),
        scene=SimpleNamespace(write_data_to_sim=lambda: None), sim=SimpleNamespace(forward=lambda: None),
        set_ball_position_along_beam=lambda ids, pb: calls.append(("ball", ids.tolist())),
        control_interface=SimpleNamespace(last_action=torch.zeros(2, 1), executed_velocity=torch.zeros(2, 3),
                                          reset=lambda ids, env: calls.append(("control", ids.tolist()))))
    monitor = PhysicsMonitor(tmp_path, "isolate")
    monitor.begin_step(6)
    monitor.observe(env, 1)
    robot.joint_pos[1] = torch.nan
    monitor.observe(env, 2)
    monitor.observe(env, 3)
    assert monitor.failed_ids == {1} and monitor.event_count == 1
    assert calls == [("robot", [1]), ("ball", [1]), ("control", [1])]
    monitor.after_episode_reset(torch.tensor([1]))
    monitor.begin_step(7)
    robot.joint_pos[1] = torch.nan
    monitor.observe(env, 1)
    event = json.loads((tmp_path/"physics_failures/00007_1.json").read_text())
    assert event["rows"][0]["previous_substep"] is None


@pytest.mark.parametrize("fault_step", [1, 2])
def test_failed_endpoint_is_excluded_from_metrics_and_previews(tmp_path, fault_step):
    class Plant(FakePlant):
        def step(self, action):
            obs, reward, term, trunc, infos = super().step(action)
            if self.global_step == fault_step:
                term[0] = True
                infos["step"]["physics_numerical_failure"] = torch.tensor([True,False])
                infos["step"]["transition_observation"][0, :9] = torch.nan
                infos["step"]["pb"][0] = torch.nan
                self.physics_monitor.event_count += 1
            return obs, reward, term, trunc, infos

    plant = Plant()
    cfg = load_protocol(physics_failure_mode="isolate")
    task = {"condition": {"delay":0, "tau_ms":0, "horizon":2}, "method":"measured_velocity"}
    write_json(tmp_path/"budget.json", {"limit_bytes":100*1024**2, "reserve_bytes":0})
    path = tmp_path/"run"
    run_compact(plant, FakePolicy(plant, "measured_velocity"), 666, path,
                {"study": str(tmp_path), "task": task, "protocol":cfg}, lambda infos:{})
    summary = analyze_run(path)
    raw = load_raw(path/"rollout.h5")
    assert raw["lengths"].tolist() == [fault_step, 5]
    assert raw["termination_reason"][fault_step-1, 0] == PHYSICS_FAILURE
    assert np.isnan(raw["terminal_observations"][0]).all()
    assert summary["physics_failed_first_episodes"] == summary["physics_failure_events"] == 1
    with np.load(path/"episode_metrics.npz") as metrics:
        assert metrics["failure_penalized_rmse"][0] == pytest.approx(np.sqrt(((fault_step-1)*.01**2+(6-fault_step)*.5**2)/5))
        assert metrics["survival"].tolist() == [0,1]
        assert metrics["ended_physics_numerical_failure"].tolist() == [1,0]
        if fault_step == 1:
            assert np.isnan(metrics["human_max_abs_velocity"][0])
    fc = json.loads((path/"forecast.json").read_text())
    assert fc["human_velocity"]["1"]["count"] == 5 + fault_step-1
