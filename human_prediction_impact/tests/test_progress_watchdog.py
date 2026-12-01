"""Progress, retries, and provenance checks without Isaac or CUDA."""
from __future__ import annotations

from dataclasses import asdict, replace
import json
from pathlib import Path
import signal
from types import SimpleNamespace

import pytest

from human_prediction_impact.execution_progress import ProgressReporter, ProgressWatchdog, WatchdogSettings
from human_prediction_impact import process_supervisor as supervisor
from human_prediction_impact.protocol import ROOT, load_protocol, sha256, tasks
from human_prediction_impact.storage import REQUIRED_ARTIFACTS, SpaceBudget, complete_artifacts
from human_prediction_impact.tests.test_study import launcher
from human_prediction_impact.tests.test_process_supervisor import FAST, invoke, record


def payload(phase, step, stamp, pid=123):
    return {"version": 1, "pid": pid, "phase": phase, "step": step, "monotonic_s": stamp}


def test_progress_only_advances_with_stage_or_completed_steps():
    cfg = WatchdogSettings(startup_idle_s=2, rollout_idle_s=1)
    watch = ProgressWatchdog(cfg, 0., 123)
    watch.observe(payload("rollout", 0, .1), .1)
    watch.observe(payload("rollout", 0, .9), .9)  # thread alive, zero work done
    watch.observe(payload("policy", -1, .9), .9)  # backwards stage
    watch.observe(payload("rollout", 100, .9, pid=999), .9)  # another attempt
    watch.observe(payload("rollout", 100, 100), .9)  # invalid future timestamp
    assert watch.last_progress == .1 and watch.stalled(1.2)
    watch.observe(payload("rollout", 1, 1.3), 1.3)
    assert watch.step == 1 and not watch.stalled(1.3)


def test_dynamic_interval_and_no_total_runtime_limit():
    cfg = WatchdogSettings(rollout_idle_s=1, max_rollout_idle_s=20, progress_factor=4)
    watch = ProgressWatchdog(cfg, 0., 123)
    for step in range(100):
        now = step * 2 + .1
        watch.observe(payload("rollout", step, now), now)
        assert not watch.stalled(now + .5)
    assert watch.limit() == pytest.approx(8.)
    assert watch.stalled(now + 8.1)
    watch.observe(payload("save", -1, now + 9), now + 9)
    assert watch.limit() == cfg.startup_idle_s


def test_startup_and_compilation_have_distinct_limits():
    cfg = WatchdogSettings()
    watch = ProgressWatchdog(cfg, 0., 123)
    assert watch.limit() == 120.
    watch.observe(payload("policy", -1, 10), 10)
    assert watch.limit() == 600.
    assert not watch.stalled(609) and watch.stalled(610)


def test_reporter_is_opt_in_and_does_not_fabricate_heartbeat(tmp_path, monkeypatch):
    import human_prediction_impact.execution_progress as progress
    path = tmp_path / "progress.json"
    monkeypatch.delenv("HPI_PROGRESS_PATH", raising=False)
    progress.report_progress("rollout", step=10)
    assert not path.exists()
    monkeypatch.setenv("HPI_PROGRESS_PATH", str(path))
    progress.report_progress("rollout", step=0)
    before = path.read_bytes()
    progress.report_progress("rollout", step=0)
    progress.report_progress("environment")
    assert path.read_bytes() == before
    progress.report_progress("save")
    assert json.loads(path.read_text())["phase"] == "save"


def test_reporter_throttles_steps_but_never_delays_stage_changes(tmp_path, monkeypatch):
    import human_prediction_impact.execution_progress as progress
    now = [10.]
    monkeypatch.setattr(progress.time, "monotonic", lambda: now[0])
    path = tmp_path / "progress.json"
    reporter = ProgressReporter(path)
    reporter.report("rollout", 0)
    reporter.report("rollout", 1)
    assert json.loads(path.read_text())["step"] == 0
    now[0] += 1
    reporter.report("rollout", 2)
    assert json.loads(path.read_text())["step"] == 2
    reporter.report("save")
    assert json.loads(path.read_text())["phase"] == "save"


WATCH = WatchdogSettings(startup_idle_s=.25, build_idle_s=.5, rollout_idle_s=.2,
                         max_rollout_idle_s=.5, progress_factor=3)


@pytest.mark.parametrize("source", [
    "import time; time.sleep(60)",
    "import time\nfor i in range(1000):\n print('Warning: still alive', flush=True)\n time.sleep(.01)",
])
def test_hung_startup_or_log_chatter_is_cleaned_before_timeout_returns(invoke, tmp_path, source):
    with pytest.raises(supervisor.ProgressTimeout, match="No execution progress in phase spawn"):
        invoke(source, settings=replace(FAST, watchdog=WATCH))
    state = record(tmp_path)
    assert state["cleanup_complete"] and state["progress_timeout"]["phase"] == "spawn"
    assert state["signals"] == ["SIGTERM"]
    assert supervisor.live_group_members(state["pgid"]) == []


PREFIX = (f"import sys, time, os; sys.path.insert(0, {str(ROOT)!r})\n"
          "from human_prediction_impact.execution_progress import ProgressReporter\n"
          "from pathlib import Path\n"
          "r = ProgressReporter(Path(os.environ['HPI_PROGRESS_PATH']), interval_s=0)\n")


def test_live_but_stalled_worker_escalates_to_kill(invoke, tmp_path):
    source = PREFIX + ("import signal\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                       "r.report('rollout', 3)\n"
                       "for i in range(10000):\n r.report('rollout', 3)\n time.sleep(.01)\n")
    with pytest.raises(supervisor.ProgressTimeout, match="phase rollout, step 3"):
        invoke(source, settings=replace(FAST, watchdog=WATCH))
    state = record(tmp_path)
    assert state["signals"] == ["SIGTERM", "SIGKILL"]
    assert state["cleanup_complete"] and state["returncode"] == -signal.SIGKILL


def test_genuine_progress_may_run_longer_than_startup_or_stall_limits(invoke, tmp_path):
    source = PREFIX + "for step in range(14):\n r.report('rollout', step)\n time.sleep(.04)\n"
    elapsed = invoke(source, settings=replace(FAST, watchdog=WATCH))
    assert elapsed > WATCH.startup_idle_s * 2
    assert record(tmp_path)["signals"] == []
    assert "progress_timeout" not in record(tmp_path)


def test_cleanup_reaps_child_after_proc_reports_no_live_members(monkeypatch):
    child = SimpleNamespace(pid=12345, returncode=None, poll=lambda: None)
    waits = []
    def wait(timeout):
        waits.append(timeout)
        child.returncode = 0
    child.wait = wait
    monkeypatch.setattr(supervisor, "live_group_members", lambda pid: [])
    state = {"signals": []}
    supervisor.cleanup_group(child, FAST, state)
    assert waits == [FAST.kill_grace_s]
    assert state["cleanup_complete"] and state["returncode"] == 0


def retry_fixture(tmp_path, monkeypatch, *, failures, exception_type=supervisor.ProgressTimeout):
    module = launcher()
    task = tasks(load_protocol())[0]
    manifest = {"tasks": [task]}
    env = {"HPI_WATCHDOG_SETTINGS": json.dumps(asdict(WatchdogSettings(max_retries=2)))}
    calls = []
    def fake_invoke(command, env, log, budget):
        calls.append(log.parent)
        log.write_text("fake worker")
        if len(calls) <= failures:
            if exception_type is supervisor.ProgressTimeout:
                raise exception_type("stalled", {"phase": "rollout", "last_step": 10})
            raise exception_type("stop")
        return .1
    from human_prediction_impact.evaluation import analyze
    def fake_analyze(path):
        for name in REQUIRED_ARTIFACTS:
            (path / name).write_text("{}")
    monkeypatch.setattr(module, "invoke", fake_invoke)
    monkeypatch.setattr(analyze, "analyze_run", fake_analyze)
    budget = SpaceBudget(tmp_path, 100*1024**2, 0)
    def run():
        module.run_task(tmp_path, task, load_protocol(), manifest, env, budget, "identity")
    return task, calls, run


def test_stalled_attempt_retries_same_task_preserving_partial_data(tmp_path, monkeypatch):
    task, calls, run = retry_fixture(tmp_path, monkeypatch, failures=1)
    run()
    assert [p.name for p in calls] == ["attempt_001", "attempt_002"]
    assert (calls[0] / "console.log").exists()
    assert not (calls[0] / "complete.json").exists()
    assert complete_artifacts(calls[1], "identity:" + task["id"])
    assert task["status"] == "complete" and task["watchdog_failures"] == 1
    assert len(task["timeout_history"]) == 1
    run()
    assert len(calls) == 2  # finished result still skips


def test_retry_budget_persists_across_launcher_restarts(tmp_path, monkeypatch):
    task, calls, run = retry_fixture(tmp_path, monkeypatch, failures=100)
    with pytest.raises(supervisor.ProgressTimeout):
        run()
    assert len(calls) == 3 and task["status"] == "watchdog_exhausted"
    with pytest.raises(RuntimeError, match="retries exhausted"):
        run()
    assert len(calls) == 3


@pytest.mark.parametrize("kind", [KeyboardInterrupt, OSError, ValueError, RuntimeError])
def test_non_timeout_failures_never_retry(tmp_path, monkeypatch, kind):
    task, calls, run = retry_fixture(tmp_path, monkeypatch, failures=100, exception_type=kind)
    with pytest.raises(kind):
        run()
    assert len(calls) == 1 and task.get("watchdog_failures", 0) == 0


def test_resume_ast_guard_allows_only_progress_instrumentation(tmp_path, monkeypatch):
    module = launcher()
    relative = "human_prediction_impact/runtime.py"
    old = tmp_path / "study/provenance/sources" / relative
    old.parent.mkdir(parents=True)
    original = "def run():\n    return 5\n"
    old.write_text(original)
    root = tmp_path / "current"
    new = root / relative
    new.parent.mkdir(parents=True)
    monkeypatch.setattr(module, "ROOT", root)
    new.write_text("from .execution_progress import report_progress as _hpi_progress\n"
                   "def run():\n    _hpi_progress('rollout', step=0)\n    return 5\n")
    assert module.progress_only_change(tmp_path / "study", relative, sha256(old))
    new.write_text(new.read_text().replace("return 5", "return 6"))
    assert not module.progress_only_change(tmp_path / "study", relative, sha256(old))
    new.write_text("def run():\n    _hpi_progress('rollout', step=evil())\n    return 5\n")
    assert not module.progress_only_change(tmp_path / "study", relative, sha256(old))
    assert not module.progress_only_change(tmp_path / "study", relative, "incorrect snapshot hash")


@pytest.mark.parametrize("kwargs", [{"startup_idle_s": 0}, {"rollout_idle_s": float("nan")},
                                    {"max_retries": -1}, {"max_retries": 1.5},
                                    {"max_rollout_idle_s": 1}])
def test_invalid_watchdog_settings_rejected(kwargs):
    with pytest.raises(ValueError):
        WatchdogSettings(**kwargs)


def test_telemetry_preserves_fake_rollout_and_random_state(tmp_path, monkeypatch):
    import numpy as np
    import torch
    from human_prediction_impact.tests.test_runtime import FakePlant, FakePolicy
    from human_prediction_impact.runtime import run_compact
    from human_prediction_impact.storage import load_raw, write_json
    write_json(tmp_path / "budget.json", {"limit_bytes": 100*1024**2, "reserve_bytes": 0})
    raws, states = [], []
    for enabled in (False, True):
        output = tmp_path / str(enabled)
        output.mkdir()
        if enabled:
            monkeypatch.setenv("HPI_PROGRESS_PATH", str(output / "progress.json"))
        else:
            monkeypatch.delenv("HPI_PROGRESS_PATH", raising=False)
        plant = FakePlant()
        task = {"method": "reactive", "condition": {"delay": 0, "tau_ms": 0, "horizon": 2}}
        run_compact(plant, FakePolicy(plant, "reactive"), 666, output,
                    {"protocol": load_protocol(), "task": task, "study": str(tmp_path)}, lambda infos: {})
        raws.append(load_raw(output / "rollout.h5"))
        states.append(torch.random.get_rng_state().clone())
    for name in ("observations", "actions", "rewards", "terminal_observations", "lengths", "human_vel_z"):
        np.testing.assert_array_equal(raws[0][name], raws[1][name])
    assert torch.equal(*states)
    assert json.loads((tmp_path / "True/progress.json").read_text())["phase"] == "save"
