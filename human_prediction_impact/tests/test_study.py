"""CPU-only protocol, storage, analysis, and launcher checks."""
from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import yaml

from human_prediction_impact.protocol import (ROOT, Condition, conditions, generate_configs,
                                               load_protocol, preflight_tasks, tasks)
from human_prediction_impact.storage import (COMMAND_FIELDS, HUMAN_FIELDS, PAIR_FIELDS, CompactWriter,
                                             SpaceBudget, complete_artifacts, load_raw, mark_complete,
                                             reconstruct_preview, verify_pairing, write_json)
from human_prediction_impact.evaluation.analyze import bootstrap_mean, episode_metrics, forecasts


def launcher():
    spec = importlib.util.spec_from_file_location("hpi_launcher_test", ROOT / "human_prediction_impact/scripts/run_study.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_protocol_counts_order_and_nominal_isolation(tmp_path):
    cfg = load_protocol()
    assert len(conditions(cfg)) == 16
    schedule = tasks(cfg)
    assert len(schedule) == len({t["id"] for t in schedule}) == 64
    assert sum(t["coarse"] for t in schedule) == 28
    assert all(t["coarse"] for t in schedule[:28])
    assert 64*cfg["episodes"] == 19200
    assert len(preflight_tasks()) == 7
    from baselines.acados_nmpc_policy import AcadosNMPCPolicyCfg
    for task in schedule:
        env, run = generate_configs(cfg, task, tmp_path, tmp_path / "attempt")
        d, tau, n = (task["condition"][k] for k in ("delay", "tau_ms", "horizon"))
        r, p = env["robustness"], run["policy_overrides"]
        assert r["delay_step_choices"] == (list(range(d-2, d+3)) if d else [])
        assert r["velocity_response_tau_s_range"] == ([tau/1000-.02, tau/1000+.02] if tau else [0., 0.])
        assert p["state_predictor"]["delay_step"] == d
        assert p["response"]["tau_s"] == tau/1000
        assert p["state_predictor"]["velocity_response_tau_s"] == tau/1000
        assert p["solver"]["qp_solver_cond_N"] == min(10, n)
        assert r["velocity_response_sim_tau_s"] > 0 and r["velocity_response_noise_mode"] == "none"
        assert env["env"]["num_envs"] == run["runner"]["target_episodes"] == 300
        assert env["reference_preview"]["future_steps"] >= d+n
        assert env["sim"]["decimation"] == 3 and run["runner"]["max_steps"] == 1200
        from environments.robustness.robustness_manager import RobustnessManagerCfg
        from environments.tasks.unified_tracking_task import UnifiedTrackingTaskCfg
        from environments.evaluation.unified_tracking_evaluator import UnifiedTrackingEvaluatorCfg
        for name, cls in (("robustness", RobustnessManagerCfg), ("unified_tracking_task", UnifiedTrackingTaskCfg),
                          ("unified_tracking_evaluator", UnifiedTrackingEvaluatorCfg)):
            actual = cls()
            assert all(hasattr(actual, key) for key in env[name])
        AcadosNMPCPolicyCfg.from_dict(p)  # validates actual policy schema on CPU


def fixture_run(path: Path, method="oracle_sine", chunk=2):
    n, steps, dt = 2, 5, .1
    initial = {key: np.zeros(n, np.float32) for key in (*PAIR_FIELDS, *HUMAN_FIELDS)}
    initial["human_sine_velocity_amplitude"][:] = [.1, .2]
    initial["human_sine_period_s"][:] = [4., 6.]
    initial["observations"] = np.zeros((n, 11), np.float32)
    meta = {"method": method, "dt": dt, "physics_dt": dt/3, "decimation": 3,
            "max_steps": steps, "action_limit": .5, "offsets": [0., .1, .2],
            "lambda_j": 1., "task": {"condition": {"delay": 0}}}
    writer = CompactWriter(path, initial, meta, chunk_steps=chunk)
    first_terminal = None
    for step in range(steps):
        current = reconstruct_preview("oracle_sine", np.zeros(n), [0.],
                                      amplitude=initial["human_sine_velocity_amplitude"],
                                      period=initial["human_sine_period_s"], phase=np.zeros(n),
                                      time_s=np.full(n, step*dt))[..., 0]
        command = reconstruct_preview("oracle_sine", np.zeros(n), [0.],
                                      amplitude=initial["human_sine_velocity_amplitude"],
                                      period=initial["human_sine_period_s"], phase=np.zeros(n),
                                      time_s=np.full(n, (step+1)*dt))[..., 0]
        obs = np.full((n, 11), step*.01, np.float32)
        obs[:, 9] = 0
        post = obs.copy()
        post[:, 0] = (step+1)*.01
        row = dict(observations=obs, actions=np.zeros((n, 1), np.float32), rewards=np.ones(n, np.float32),
                   terminated=np.array([step == 1, False]), truncated=np.array([False, step == 4]),
                   step_pb=post[:, 0], human_measurement=current, actual_human_velocity_pre=current,
                   solver_status=np.zeros(n, np.float32), solver_fallback=np.array([True, False]),
                   policy_wall_s=np.ones(n)*.02, env_wall_s=np.ones(n)*.01)
        row.update({k: np.zeros(n, np.float32) for k in (*HUMAN_FIELDS, *COMMAND_FIELDS)})
        row["human_target_vel_z"] = command
        row["human_vel_z"] = command.copy()
        if method == "augment_random_jerk":
            row["arj_state"] = np.column_stack([current, current*0, current*0]).astype(np.float64)
            row["arj_fallback"] = np.zeros(n, bool)
        if step > 1:
            # Huge autoreset artifacts MUST NOT enter the ended first episode.
            for value in row.values():
                if value.dtype.kind == "f":
                    value[0] = 999
        ended = writer.append(row, post, {"innovation": np.ones((n, 5), np.float64)*step})
        if step == 1:
            assert ended.tolist() == [True, False]
            first_terminal = post[0].copy()
        row["observations"][:] = -999  # writer owns a snapshot
    writer.close(complete=True)
    return initial, first_terminal


def test_lossless_roundtrip_terminal_and_first_episode(tmp_path):
    initial, terminal = fixture_run(tmp_path, method="augment_random_jerk")
    raw = load_raw(tmp_path / "rollout.h5")
    assert raw["lengths"].tolist() == [2, 5]
    np.testing.assert_array_equal(raw["terminal_observations"][0], terminal)
    assert np.all(raw["observations"][2:, 0] == 0)
    assert raw["arj_state"].dtype == np.float64
    assert raw["observations"].dtype == np.float32
    np.testing.assert_array_equal(raw["initial"]["observations"], initial["observations"])
    with h5py.File(tmp_path / "rollout.h5") as f:
        assert f["data/observations"].compression == "gzip" and f["data/observations"].shuffle
    diagnostic = json.loads((tmp_path / "diagnostics.json").read_text())
    assert diagnostic["statistics"]["innovation"]["count"][0] == [2]*5
    assert len(diagnostic["snapshots"]) == 2
    m = episode_metrics(raw)
    np.testing.assert_array_equal(m["survival"], [0, 1])
    assert m["mae"][0] == pytest.approx(.015)
    assert m["failure_penalized_rmse"][0] == pytest.approx(np.sqrt((.01**2+.02**2+3*.25)/5))


def test_forecast_terminal_boundary_and_no_reset_pairs(tmp_path):
    fixture_run(tmp_path)
    raw = load_raw(tmp_path / "rollout.h5")
    result = forecasts(raw)
    assert result["delay_state"] is None
    assert result["human_velocity"]["0"]["count"] == 7
    assert result["human_velocity"]["1"]["count"] == 7  # includes both final boundaries
    assert result["human_velocity"]["2"]["count"] == 5
    for v in result["oracle_command"].values():
        assert v["rmse"] < 1e-7
    for v in result["human_velocity"].values():
        assert v["rmse"] < 1e-7


def test_delayed_state_analysis_excludes_invalid_tail(tmp_path):
    from human_prediction_impact.storage import FIELDS, PREDICTED_FIELDS
    fixture_run(tmp_path)
    raw = load_raw(tmp_path / "rollout.h5")
    raw["metadata"]["task"]["condition"]["delay"] = 2
    boundary = np.concatenate([raw["observations"], np.zeros((1, 2, 11), np.float32)])
    boundary[raw["lengths"], np.arange(2)] = raw["terminal_observations"]
    for field in PREDICTED_FIELDS:
        pred = np.full((5, 2), 999., np.float32)
        for e, length in enumerate(raw["lengths"]):
            for k in range(length-1):
                pred[k, e] = boundary[k+2, e, FIELDS.index(field)]
        raw["predicted_"+field] = pred
    for metric in forecasts(raw)["delay_state"].values():
        assert metric["count"] == 5 and metric["rmse"] == 0


@pytest.mark.parametrize("lam", [0., 1e-9, 1., 10.])
def test_arj_reconstruction_matches_existing_estimator(lam):
    import torch
    from baselines.human_motion_estimator import AugmentRandomJerkEstimator, AugmentRandomJerkCfg
    assert "lambda_j" in AugmentRandomJerkCfg.__dataclass_fields__
    offset = torch.tensor([0., .01, .1, 1.], dtype=torch.float32)
    x = np.array([[.1, .2, .3], [-.2, .3, -.4]], np.float64)
    obj = object.__new__(AugmentRandomJerkEstimator)
    obj.cfg = AugmentRandomJerkCfg(lambda_j=lam)
    obj.device = torch.device("cpu")
    obj.state = torch.zeros((2, 6), dtype=torch.float64)
    obj.state[:, 3:] = torch.from_numpy(x)
    obj.initialized = torch.ones(2, dtype=torch.bool)
    before = torch.random.get_rng_state().clone()
    expected = obj.preview_velocity(offset).numpy()
    got = reconstruct_preview("augment_random_jerk", np.zeros(2), offset.numpy(), arj_state=x, lambda_j=lam)
    np.testing.assert_allclose(got, expected, atol=1e-7, rtol=1e-7)
    assert torch.equal(before, torch.random.get_rng_state())


def test_pairing_and_integrity(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    fixture_run(a)
    fixture_run(b)
    verify_pairing(a, b)
    for name in ("summary.json", "episode_metrics.npz", "forecast.json", "resolved_run.yaml"):
        (a / name).write_text("test artifact")
    mark_complete(a, "test")
    assert complete_artifacts(a, "test")
    assert not complete_artifacts(a, "different-code")
    (a / "summary.json").write_text("corrupt")
    assert not complete_artifacts(a, "test")
    with h5py.File(b / "rollout.h5", "r+") as f:
        f["initial/pg"][0] = .5
    with pytest.raises(ValueError, match="Pairing mismatch"):
        verify_pairing(a, b)


def test_budget_and_partial_run_keep_data(tmp_path):
    budget = SpaceBudget(tmp_path, 5, 0)
    (tmp_path / "existing").write_bytes(b"123456")
    with pytest.raises(OSError, match="budget"):
        budget.check()
    assert (tmp_path / "existing").read_bytes() == b"123456"
    init = {"observations": np.zeros((1, 11), np.float32)}
    w = CompactWriter(tmp_path / "partial", init, {}, chunk_steps=1)
    w.append({"terminated": np.array([False]), "truncated": np.array([False])}, np.zeros((1, 11), np.float32))
    w.close(complete=False)
    assert (tmp_path / "partial/rollout.partial.h5").exists()
    with pytest.raises(ValueError, match="Incomplete"):
        load_raw(tmp_path / "partial/rollout.partial.h5")


def test_old_npz_reader_and_bootstrap(tmp_path):
    x = np.arange(24).reshape(3, 2, 4)
    np.savez(tmp_path / "rollout.npz", observations=x)
    np.testing.assert_array_equal(load_raw(tmp_path / "rollout.npz")["observations"], x)
    assert bootstrap_mean(np.ones(300), 5000) == (1., 1., 1.)
    assert bootstrap_mean(np.array([np.nan]), 5) == (None, None, None)


@pytest.mark.parametrize("skip", [False, True])
def test_dry_run_does_not_import_isaac_or_write(tmp_path, monkeypatch, capsys, skip):
    module = launcher()
    monkeypatch.setattr(module, "check_runtime", lambda *args: pytest.fail("runtime check in dry-run"))
    monkeypatch.setattr(module, "launch", lambda *args: pytest.fail("launch in dry-run"))
    before = set(sys.modules)
    assert module.main(["--dry-run"] + (["--skip-preflight"] if skip else [])) == 0
    assert not any(k.startswith("omni") for k in set(sys.modules)-before)
    output = capsys.readouterr().out
    assert "19200 episodes" in output
    assert ("Preflight: skipped by request" in output) == skip


@pytest.mark.parametrize("skip", [False, True])
def test_cli_forwards_preflight_choice(monkeypatch, capsys, skip):
    module = launcher()
    calls, runtime_checks = [], []
    monkeypatch.setattr(module, "check_runtime", lambda env: runtime_checks.append(env) or {})
    monkeypatch.setattr(module.shutil, "disk_usage", lambda path: SimpleNamespace(free=10*1024**3))
    monkeypatch.setattr(module, "launch", lambda *args, **kwargs: calls.append(kwargs))
    assert module.main(["--skip-preflight"] if skip else []) == 0
    assert calls == [{"skip_preflight": skip}]
    assert len(runtime_checks) == 1  # --skip-preflight must not skip runtime checks


def test_skip_preflight_and_resume_with_default_preserves_task_states(tmp_path, monkeypatch, capsys):
    module = launcher()
    cfg = load_protocol()
    called, reports = [], []
    # Exercise the real launch orchestration without subprocesses or results.
    monkeypatch.setattr(module, "run_task", lambda study, task, *args: called.append(task["id"]))
    monkeypatch.setattr(module, "estimate_remaining_bytes", lambda *args: None)
    monkeypatch.setattr(module, "SpaceBudget", lambda *args: SimpleNamespace(check=lambda *args: None))
    monkeypatch.setattr(module.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout=b"test provenance"))
    from human_prediction_impact.evaluation import report
    monkeypatch.setattr(report, "generate_report", lambda study, manifest, cfg: reports.append(manifest["preflight_mode"]))
    study = tmp_path / "study"
    module.launch(cfg, study, "test", {}, {}, {}, skip_preflight=True)
    assert called == [t["id"] for t in tasks(cfg)]
    manifest = yaml.safe_load((study / "manifest.yaml").read_text())
    assert manifest["preflight_mode"] == "skipped_by_request"
    assert len(manifest["preflight"]) == 7
    assert manifest["preflight"] == preflight_tasks()  # untouched, never marked complete
    assert not (study / "preflight").exists()
    assert all(mode == "skipped_by_request" for mode in reports)

    # Omitting the flag on the next invocation restores normal preflight;
    # skipping is an invocation choice and does not masquerade as completion.
    called.clear()
    module.launch(cfg, study, "test", {}, {}, {})
    assert called == [t["id"] for t in preflight_tasks() + tasks(cfg)]
    assert yaml.safe_load((study / "manifest.yaml").read_text())["preflight_mode"] == "enabled"


def test_report_discloses_skipped_preflight_without_inventing_results(tmp_path):
    from human_prediction_impact.evaluation.report import generate_report
    manifest = {"tasks": tasks(load_protocol()), "preflight_mode": "skipped_by_request", "status": "running"}
    generate_report(tmp_path, manifest, load_protocol())
    report = (tmp_path / "report.md").read_text()
    assert "--skip-preflight" in report
    assert "完成 0/64" in report
    assert "这不表示当前代码已通过新的预检" in report


def test_child_environment_preserves_paths(monkeypatch):
    module = launcher()
    monkeypatch.setenv("LD_LIBRARY_PATH", "/keep/lib")
    monkeypatch.setenv("PYTHONPATH", "/keep/python")
    env = module.child_environment()
    assert env["LD_LIBRARY_PATH"].endswith(":/keep/lib")
    assert env["PYTHONPATH"].endswith(":/keep/python")
    assert env["OMP_NUM_THREADS"] == "1"


def test_opt_in_snapshot_uses_real_environment_method_without_launching():
    import torch
    path = ROOT / "environments/aerial_balance_env.py"
    tree = ast.parse(path.read_text())
    cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == "AerialBalanceEnv")
    method = next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == "_step_extras")
    ns = {"torch": torch}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), ns)
    plant = SimpleNamespace(**{k: torch.ones(2)*i for i, k in enumerate(("pb", "vb", "ab", "theta", "omega", "alpha", "drz", "vrz", "arz"))})
    plant.control_interface = SimpleNamespace(get_command_state=lambda: {"command_z": torch.zeros(2),
        "executed_command_z": torch.zeros(2), "last_action": torch.zeros((2, 1))})
    plant.episode_length_buf = torch.zeros(2)
    plant.task = SimpleNamespace(get_reference=lambda t: (torch.ones(2)*.35, torch.zeros(2)))
    plant.robustness = SimpleNamespace(get_state=lambda: {})
    assert "transition_observation" not in ns["_step_extras"](plant)
    plant.capture_transition_observation = True
    snapshot = ns["_step_extras"](plant)["transition_observation"]
    assert snapshot.shape == (2, 11)
    plant.pb[:] = 999
    assert torch.equal(snapshot[:, 0], torch.zeros(2))
    assert torch.equal(snapshot[:, 9], torch.ones(2)*.35)


def test_real_sine_model_corners_and_preview_match():
    import torch
    from environments.robustness.human_behavior import HumanBehaviorModel
    from environments.robustness.robustness_manager import RobustnessManagerCfg
    from human_prediction_impact.runtime import configure_preflight_corners
    cfg = RobustnessManagerCfg()
    cfg.enabled, cfg.external_disturbance_enabled, cfg.human_behavior_type = True, True, "sine"
    cfg.human_vel_max_acc = 3.
    human = HumanBehaviorModel(cfg, 4, "cpu")
    human.reset(torch.arange(4), torch.zeros((4, 1)))
    configure_preflight_corners(human, load_protocol())
    np.testing.assert_allclose(human.sine_amplitude[:, 0], [.1, .1, .2, .2])
    np.testing.assert_allclose(human.sine_period[:, 0], [4, 6, 4, 6])
    human._sine_physics_dt = 1/180
    human.sine_physics_steps[:] = torch.tensor([0, 3, 180, 360]).reshape(4, 1)
    offsets = torch.arange(61, dtype=torch.float32)/60
    state = human.get_state()
    reconstructed = reconstruct_preview("oracle_sine", np.zeros(4), offsets.numpy(),
        amplitude=state["human_sine_velocity_amplitude"].numpy(), period=state["human_sine_period_s"].numpy(),
        phase=state["human_sine_phase_rad"].numpy(), time_s=np.array([0, 3, 180, 360])/180)
    np.testing.assert_allclose(reconstructed, human.preview_velocity_command(offsets).numpy(), rtol=1e-6, atol=1e-6)


def test_orchestrator_interruption_and_resume_without_process(tmp_path, monkeypatch):
    module = launcher()
    cfg = load_protocol()
    task = tasks(cfg)[0]
    manifest = {"tasks": [task]}
    budget = SpaceBudget(tmp_path, 100*1024**2, 0)
    def interrupt(command, env, log, budget):
        assert command[-1] == "--headless"
        log.write_text("interrupted fake child")
        raise KeyboardInterrupt()
    monkeypatch.setattr(module, "invoke", interrupt)
    with pytest.raises(KeyboardInterrupt):
        module.run_task(tmp_path, task, cfg, manifest, {}, budget, "identity")
    assert task["status"] == "interrupted"
    first = tmp_path / task["current_path"]
    assert (first / "console.log").exists()
    assert yaml.safe_load((tmp_path / "manifest.yaml").read_text())["tasks"][0]["status"] == "interrupted"
    with pytest.raises(KeyboardInterrupt):
        module.run_task(tmp_path, task, cfg, manifest, {}, budget, "identity")
    second = tmp_path / task["current_path"]
    assert second.name == "attempt_002" and first.exists()
    fixture_run(second)
    for name in ("summary.json", "episode_metrics.npz", "forecast.json", "resolved_run.yaml"):
        (second / name).write_text("test artifact")
    mark_complete(second, "identity:" + task["id"])
    task["completed_path"] = str(second.relative_to(tmp_path))
    monkeypatch.setattr(module, "invoke", lambda *args: pytest.fail("Completed run relaunched"))
    module.run_task(tmp_path, task, cfg, manifest, {}, budget, "identity")
    assert task["status"] == "complete"


def test_disk_reserve_and_exclusive_lock(tmp_path, monkeypatch):
    import human_prediction_impact.storage as storage
    module = launcher()
    monkeypatch.setattr(storage.shutil, "disk_usage", lambda p: SimpleNamespace(free=10))
    with pytest.raises(OSError, match="reserve"):
        SpaceBudget(tmp_path, 10**8, 20).check()
    with module.study_lock(tmp_path):
        with pytest.raises(RuntimeError, match="Another launcher"):
            with module.study_lock(tmp_path):
                pass


def test_unknown_protocol_and_acceleration_rejected(tmp_path):
    cfg = load_protocol()
    cfg["unexpected"] = True
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="keys differ"):
        load_protocol(path)
    cfg.pop("unexpected")
    cfg["period_s_range"] = [.01, .02]
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="acceleration"):
        load_protocol(path)
