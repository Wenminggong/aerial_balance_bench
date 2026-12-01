"""Continuation checks use synthetic artifacts and never start Isaac."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest
import yaml

from human_prediction_impact.protocol import load_protocol, preflight_tasks, tasks
from human_prediction_impact.storage import REQUIRED_ARTIFACTS, mark_complete, write_json
from human_prediction_impact.tests.test_study import launcher


LAUNCHER = "human_prediction_impact/scripts/run_study.py"
MODEL = "baselines/human_motion_estimator.py"


def saved_study(path: Path, cfg=None):
    cfg = cfg or load_protocol()
    path.mkdir()
    manifest = {"identity": "original-study", "tasks": tasks(cfg), "preflight": preflight_tasks()}
    (path / "manifest.yaml").write_text(yaml.safe_dump(manifest))
    (path / "protocol_resolved.yaml").write_text(yaml.safe_dump(cfg))
    hashes = {LAUNCHER: "old-launcher", MODEL: "unchanged-model"}
    write_json(path / "provenance/source_hashes.json", hashes)
    write_json(path / "provenance/runtime_environment.json", {"gpu": "test GPU"})
    return manifest, hashes


def completed(study, task, *, name="attempt_001", identity="original-study"):
    relative = ("" if task.get("preflight") else "runs/") + task["id"] + "/" + name
    path = study / relative
    path.mkdir(parents=True)
    # Artifact integrity, not HDF5 semantics, is the continuation layer's job.
    for filename in REQUIRED_ARTIFACTS:
        (path / filename).write_text('{"raw_bytes": 100}')
    mark_complete(path, identity + ":" + task["id"])
    task.update(status="complete", completed_path=relative)
    return path


def snapshot(path):
    return {str(p.relative_to(path)): p.read_bytes() for p in path.rglob("*") if p.is_file()}


def test_explicit_resume_dry_run_skips_eight_and_never_writes(tmp_path, monkeypatch, capsys):
    module = launcher()
    study = tmp_path / "existing"
    cfg = load_protocol()
    cfg["seed"] = 123  # --resume must load the saved protocol, not today's default.
    manifest, hashes = saved_study(study, cfg)
    for index, task in enumerate(manifest["tasks"][:8]):
        completed(study, task, name="reused_previous" if index == 0 else "attempt_001")
    module.save_manifest(study, manifest)
    current = {**hashes, LAUNCHER: "new-launcher"}
    configs = []
    monkeypatch.setattr(module, "fingerprint", lambda cfg: configs.append(cfg) or ("new-study", current))
    monkeypatch.setattr(module, "check_runtime", lambda *a: pytest.fail("GPU check in dry-run"))
    monkeypatch.setattr(module, "launch", lambda *a, **kw: pytest.fail("Simulation in dry-run"))
    before, modules = snapshot(study), set(sys.modules)
    assert module.main(["--resume", str(study), "--skip-preflight", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "Verified complete: 8/64; pending: 56 evaluations (16800 episodes)" in out
    assert out.count("  SKIP ") == 8 and out.count("  RUN  ") == 56
    assert "RUN  coarse d30_tau000_n30/reactive" in out
    assert configs == [cfg]
    assert snapshot(study) == before
    assert not any(m.startswith("omni") for m in set(sys.modules) - modules)
    assert not (tmp_path / "new-study").exists()


@pytest.mark.parametrize("change", ["edit", "add", "remove"])
def test_resume_rejects_scientific_source_changes(tmp_path, change):
    module = launcher()
    study = tmp_path / "existing"
    _, hashes = saved_study(study)
    current = {**hashes, LAUNCHER: "new-launcher"}
    if change == "edit":
        current[MODEL] = "different-model"
    elif change == "add":
        current["human_prediction_impact/runtime_extra.py"] = "new-runtime"
    else:
        del current[MODEL]
    before = snapshot(study)
    with pytest.raises(ValueError, match="Experiment source changed"):
        module.launch(load_protocol(), study, "original-study", current, {}, {"gpu": "test GPU"})
    assert {k: v for k, v in snapshot(study).items() if k != ".lock"} == before


def test_resume_rejects_protocol_or_task_changes(tmp_path):
    module = launcher()
    study = tmp_path / "existing"
    manifest, hashes = saved_study(study)
    cfg = load_protocol()
    cfg["seed"] += 1
    with pytest.raises(ValueError, match="Protocol changed"):
        module.read_study(study, cfg, hashes)
    manifest["tasks"][0]["condition"]["delay"] = 6
    module.save_manifest(study, manifest)
    with pytest.raises(ValueError, match="tasks differ"):
        module.read_study(study, load_protocol(), hashes)


@pytest.mark.parametrize("missing", ["manifest.yaml", "provenance/source_hashes.json"])
def test_resume_incomplete_study_rejected_before_runtime(tmp_path, monkeypatch, missing):
    module = launcher()
    study = tmp_path / "existing"
    saved_study(study)
    (study / missing).unlink()
    monkeypatch.setattr(module, "check_runtime", lambda *a: pytest.fail("Runtime started"))
    with pytest.raises(ValueError, match="Cannot resume study: missing"):
        module.main(["--resume", str(study), "--dry-run"])


def test_resume_runtime_change_preserves_provenance(tmp_path):
    module = launcher()
    study = tmp_path / "existing"
    _, hashes = saved_study(study)
    before = snapshot(study)
    with pytest.raises(RuntimeError, match="Runtime environment changed"):
        module.launch(load_protocol(), study, "original-study", hashes, {}, {"gpu": "different GPU"})
    assert {k: v for k, v in snapshot(study).items() if k != ".lock"} == before


@pytest.mark.parametrize("has_current_path", [True, False])
def test_recover_complete_marker_after_manifest_interruption(tmp_path, has_current_path):
    module = launcher()
    task = tasks(load_protocol())[0]
    attempt = completed(tmp_path, task)
    relative = task.pop("completed_path")
    task.update(status="running", error="interrupted before manifest commit")
    if has_current_path:
        task["current_path"] = relative
    manifest = {"identity": "original-study", "preflight": [], "tasks": [task]}
    module.reconcile_results(tmp_path, manifest)
    assert task["status"] == "complete" and task["completed_path"] == relative
    assert "error" not in task
    assert (attempt / "complete.json").exists()


@pytest.mark.parametrize("problem", ["empty", "wrong_identity", "missing", "corrupt"])
def test_directory_alone_or_invalid_result_never_skipped(tmp_path, problem):
    module = launcher()
    task = tasks(load_protocol())[0]
    if problem == "empty":
        (tmp_path / "runs" / task["id"] / "attempt_001").mkdir(parents=True)
    else:
        path = completed(tmp_path, task, identity="other-study" if problem == "wrong_identity" else "original-study")
        if problem == "missing":
            (path / "rollout.h5").unlink()
        elif problem == "corrupt":
            (path / "summary.json").write_text("modified")
    manifest = {"identity": "original-study", "preflight": [], "tasks": [task]}
    module.reconcile_results(tmp_path, manifest)
    assert task.get("status") != "complete"
    assert module.completed_attempt(tmp_path, task, "original-study") is None


def test_corrupt_selected_result_does_not_select_older_attempt(tmp_path):
    module = launcher()
    task = tasks(load_protocol())[0]
    completed(tmp_path, task)
    selected = completed(tmp_path, task, name="attempt_002")
    (selected / "summary.json").write_text("corrupt")
    assert module.completed_attempt(tmp_path, task, "original-study") is None


def test_launch_continues_after_eight_preserves_provenance_and_retries(tmp_path, monkeypatch, capsys):
    module = launcher()
    study = tmp_path / "existing"
    manifest, hashes = saved_study(study)
    for task in manifest["tasks"][:8]:
        completed(study, task)
    # Commit marker exists, but the last manifest write was interrupted.
    manifest["tasks"][7]["current_path"] = manifest["tasks"][7].pop("completed_path")
    manifest["tasks"][7]["status"] = "running"
    module.save_manifest(study, manifest)
    original = snapshot(study / "provenance")
    current = {**hashes, LAUNCHER: "new-launcher"}
    calls = []

    def interrupt(command, env, log, budget):
        config = yaml.safe_load(Path(command[command.index("--config") + 1]).read_text())
        calls.append(config["human_prediction_impact"]["task"]["id"])
        log.write_text("fake child interrupted")
        raise KeyboardInterrupt()

    from human_prediction_impact.evaluation import report
    monkeypatch.setattr(module, "invoke", interrupt)
    monkeypatch.setattr(module, "estimate_remaining_bytes", lambda *a: None)
    monkeypatch.setattr(report, "generate_report", lambda *a: None)
    for attempt_number in (1, 2):
        with pytest.raises(KeyboardInterrupt):
            module.launch(load_protocol(), study, "original-study", current, {}, {"gpu": "test GPU"},
                          skip_preflight=True)
        updated = yaml.safe_load((study / "manifest.yaml").read_text())
        assert sum(t.get("status") == "complete" for t in updated["tasks"]) == 8
        task = updated["tasks"][8]
        assert task["status"] == "interrupted"
        assert task["current_path"].endswith(f"attempt_{attempt_number:03d}")
        assert task["execution_provenance"] == updated["active_continuation"]
        assert (study / task["execution_provenance"] / "sources" / LAUNCHER).exists()
        resume = json.loads((study / task["execution_provenance"] / "resume.json").read_text())
        assert resume["launcher_changes"] == {LAUNCHER: {"before": hashes[LAUNCHER], "after": current[LAUNCHER]}}
        assert all((study / "provenance" / name).read_bytes() == data for name, data in original.items())
    assert calls == ["d30_tau000_n30/reactive"] * 2
    assert (study / "runs/d30_tau000_n30/reactive/attempt_001/console.log").exists()
    assert capsys.readouterr().out.count("(integrity verified)") == 16


def test_resume_cli_forwards_original_identity(tmp_path, monkeypatch):
    module = launcher()
    study = tmp_path / "existing"
    _, hashes = saved_study(study)
    calls = []
    monkeypatch.setattr(module, "fingerprint", lambda cfg: ("new-study", {**hashes, LAUNCHER: "new"}))
    monkeypatch.setattr(module, "check_runtime", lambda *a: {})
    monkeypatch.setattr(module, "launch", lambda *args, **kwargs: calls.append((args, kwargs)))
    assert module.main(["--resume", str(study), "--skip-preflight"]) == 0
    args, kwargs = calls[0]
    assert args[1] == study and args[2] == "original-study"
    assert kwargs == {"skip_preflight": True}
