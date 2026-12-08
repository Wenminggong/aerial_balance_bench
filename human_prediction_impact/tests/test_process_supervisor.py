"""Real CPU subprocess tests: no Isaac, GPU, or experiment execution."""
from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from human_prediction_impact import process_supervisor as supervisor


FAST = supervisor.ShutdownSettings(exit_grace_s=.15, terminate_grace_s=.15,
                                   kill_grace_s=2., cooldown_s=.05, poll_s=.01, budget_check_s=.15)


@pytest.fixture
def invoke(tmp_path, monkeypatch):
    children = []
    original_popen = subprocess.Popen

    def tracked_popen(*args, **kwargs):
        child = original_popen(*args, **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(supervisor.subprocess, "Popen", tracked_popen)

    def run(source, budget=None, settings=FAST):
        return supervisor.run_supervised(
            [sys.executable, "-c", source], os.environ.copy(), tmp_path / "console.log",
            budget or SimpleNamespace(check=lambda: None), tmp_path, settings)

    yield run
    # Even an assertion failure must not leave these test processes running.
    for child in children:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait(timeout=3)


def record(tmp_path):
    return json.loads((tmp_path / "process_cleanup.json").read_text())


def test_normal_exit_and_cooldown(invoke, tmp_path):
    assert supervisor.ShutdownSettings().cooldown_s == 5.
    elapsed = invoke("print('done')")
    state = record(tmp_path)
    assert state["returncode"] == 0
    assert state["cleanup_complete"]
    assert state["signals"] == []
    assert state["residual_pids"] == []
    assert elapsed >= FAST.cooldown_s
    assert state["supervised_wall_s"] >= FAST.cooldown_s
    assert (tmp_path / "console.log").read_text().strip() == "done"


def test_failure_snapshot_precedes_zero_process_exit(invoke, tmp_path):
    with pytest.raises(RuntimeError, match="nonfinite joint"):
        invoke("from pathlib import Path; import json; "
               "Path('failure.json').write_text(json.dumps({'error': 'nonfinite joint'}))")
    state = record(tmp_path)
    assert state["runner_returncode"] == 0
    assert state["cleanup_complete"]


@pytest.mark.parametrize("ignore_term", [False, True])
@pytest.mark.parametrize("exitcode", [0, 7])
def test_orphan_cleaned_even_after_leader_exits(invoke, tmp_path, ignore_term, exitcode):
    descendant = ("import os, signal, time; from pathlib import Path; "
                  + ("signal.signal(signal.SIGTERM, signal.SIG_IGN); " if ignore_term else "")
                  + "Path('ready').write_text(str(os.getpid())); time.sleep(60)")
    source = ("import subprocess, sys, time; from pathlib import Path\n"
              f"subprocess.Popen([sys.executable, '-c', {descendant!r}])\n"
              "while not Path('ready').exists(): time.sleep(.01)\n"
              f"sys.exit({exitcode})\n")
    if exitcode:
        with pytest.raises(RuntimeError, match="Runner exited 7"):
            invoke(source)
    else:
        invoke(source)
    state = record(tmp_path)
    pid = int((tmp_path / "ready").read_text())
    assert pid in state["residual_pids"]
    assert state["returncode"] == exitcode
    assert state["cleanup_complete"]
    assert state["signals"] == (["SIGTERM", "SIGKILL"] if ignore_term else ["SIGTERM"])
    assert supervisor.live_group_members(state["pgid"]) == []


def test_post_rollout_hung_shutdown_is_killed_and_remains_failed(invoke, tmp_path):
    with pytest.raises(RuntimeError, match="after saving runtime.json"):
        invoke("import signal, time; from pathlib import Path; "
               "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
               "Path('runtime.json').write_text('{}'); time.sleep(60)")
    state = record(tmp_path)
    assert state["shutdown_timeout"]
    assert state["cleanup_complete"]
    assert state["signals"] == ["SIGTERM", "SIGKILL"]
    assert state["returncode"] == -signal.SIGKILL


def test_active_rollout_has_no_wall_time_limit(invoke, tmp_path):
    invoke("import time; time.sleep(.3)", settings=replace(FAST, exit_grace_s=.02))
    assert not record(tmp_path)["shutdown_timeout"]
    assert record(tmp_path)["signals"] == []


@pytest.mark.parametrize("kind", ["disk", "interrupt", "sigterm"])
def test_errors_and_interrupts_cleanup_active_child(invoke, tmp_path, kind):
    def fail():
        if kind == "sigterm":
            os.kill(os.getpid(), signal.SIGTERM)
        if kind == "interrupt":
            raise KeyboardInterrupt("test interrupt")
        raise OSError("disk budget exceeded")

    handler_before = signal.getsignal(signal.SIGTERM)
    error = OSError if kind == "disk" else KeyboardInterrupt
    with pytest.raises(error):
        invoke("import time; time.sleep(60)", SimpleNamespace(check=fail))
    state = record(tmp_path)
    assert state["cleanup_complete"]
    assert state["signals"] == ["SIGTERM"]
    assert state["returncode"] == -signal.SIGTERM
    assert state["supervised_wall_s"] >= FAST.cooldown_s
    assert signal.getsignal(signal.SIGTERM) == handler_before


def test_unrelated_process_not_signalled(invoke, tmp_path):
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    try:
        with pytest.raises(RuntimeError, match="Runner exited 2"):
            invoke("raise SystemExit(2)")
        assert other.poll() is None
        assert other.pid != record(tmp_path)["pgid"]
    finally:
        other.terminate()
        other.wait(timeout=3)


def test_cleanup_failure_blocks_success(invoke, tmp_path, monkeypatch):
    monkeypatch.setattr(supervisor, "live_group_members", lambda pgid: [pgid])
    with pytest.raises(RuntimeError, match="Refusing to start another experiment"):
        invoke("pass", settings=replace(FAST, terminate_grace_s=.01, kill_grace_s=.01))
    state = record(tmp_path)
    assert not state["cleanup_complete"]
    assert "cleanup_error" in state


def test_never_signal_launchers_own_group():
    with pytest.raises(ValueError, match="launcher's process group"):
        supervisor.live_group_members(os.getpgrp())


def test_defer_second_interrupt_until_cleanup_done():
    reached = []
    before = signal.getsignal(signal.SIGINT)
    with pytest.raises(KeyboardInterrupt, match="during cleanup"):
        with supervisor.defer_interrupts():
            os.kill(os.getpid(), signal.SIGINT)
            reached.append("cleanup finished")
    assert reached == ["cleanup finished"]
    assert signal.getsignal(signal.SIGINT) == before
