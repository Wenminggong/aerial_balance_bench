"""Linux process-group supervision for sequential Isaac experiments."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import os
import json
from pathlib import Path
import signal
import subprocess
import time

from .storage import SpaceBudget, write_json
from .execution_progress import ProgressWatchdog, WatchdogSettings


class ProgressTimeout(RuntimeError):
    """Only this explicit infrastructure failure is eligible for auto retry."""
    def __init__(self, message: str, diagnostic: dict):
        super().__init__(message)
        self.diagnostic = diagnostic


@dataclass(frozen=True)
class ShutdownSettings:
    exit_grace_s: float = 30.0
    terminate_grace_s: float = 10.0
    kill_grace_s: float = 5.0
    cooldown_s: float = 5.0
    poll_s: float = 0.1
    budget_check_s: float = 10.0
    watchdog: WatchdogSettings | None = None


def live_group_members(pgid: int) -> list[int]:
    """Find live members, excluding zombies whose resources are already released.

    /proc is used because killpg(pgid, 0) also succeeds for orphan zombies.
    The launcher owns this group through Popen(start_new_session=True).
    """
    if pgid <= 1 or pgid == os.getpgrp():
        raise ValueError("Refusing to inspect or signal the launcher's process group")
    members = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            stat = (entry / "stat").read_text()
        except (FileNotFoundError, ProcessLookupError):
            continue  # process exited between listing and reading
        fields = stat[stat.rfind(")") + 2:].split()
        if int(fields[2]) == pgid and fields[0] not in ("Z", "X"):
            members.append(int(entry.name))
    return sorted(members)


@contextmanager
def termination_as_interrupt():
    """Let SIGTERM run the same cleanup path as Ctrl-C."""
    previous = signal.getsignal(signal.SIGTERM)

    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"Launcher received signal {signum}")

    signal.signal(signal.SIGTERM, interrupt)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


@contextmanager
def defer_interrupts():
    """Finish bounded cleanup even if Ctrl-C/SIGTERM arrives again."""
    pending = []
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    for sig in previous:
        signal.signal(sig, lambda signum, frame: pending.append(signum))
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    if pending:
        raise KeyboardInterrupt(f"Launcher received signal {pending[0]} during cleanup")


def _wait_for_group(child: subprocess.Popen, timeout: float, poll_s: float) -> list[int]:
    deadline = time.monotonic() + timeout
    while True:
        child.poll()  # reap the direct child, including after SIGKILL
        members = live_group_members(child.pid)
        if not members or time.monotonic() >= deadline:
            return members
        time.sleep(min(poll_s, max(0.0, deadline - time.monotonic())))


def cleanup_group(child: subprocess.Popen, settings: ShutdownSettings, record: dict) -> None:
    members = live_group_members(child.pid)
    record["residual_pids"] = members
    for sig, timeout in ((signal.SIGTERM, settings.terminate_grace_s),
                         (signal.SIGKILL, settings.kill_grace_s)):
        if not members:
            break
        print(f"[HPI] Cleanup process group {child.pid}: {sig.name}, live PIDs {members}", flush=True)
        try:
            os.killpg(child.pid, sig)
        except ProcessLookupError:
            pass  # group exited during the check
        record["signals"].append(sig.name)
        members = _wait_for_group(child, timeout, settings.poll_s)
    child.poll()
    if not members and child.returncode is None:
        # /proc can stop listing a live process just before waitpid observes its
        # exit. Reap the owned direct child instead of declaring a cleanup error.
        try:
            child.wait(timeout=settings.kill_grace_s)
        except subprocess.TimeoutExpired:
            pass
    record.update(remaining_pids=members, returncode=child.returncode,
                  cleanup_complete=not members and child.returncode is not None)
    if not record["cleanup_complete"]:
        raise RuntimeError(f"Process group {child.pid} did not exit after cleanup; "
                           f"remaining PIDs {members}. Refusing to start another experiment.")


def run_supervised(command: list[str], env: dict, log: Path, budget: SpaceBudget,
                   cwd: Path, settings: ShutdownSettings = ShutdownSettings()) -> float:
    """Wait, clean only this attempt's group, and cool down on every exit path.

    runtime.json is committed after the compact rollout is closed. It starts a
    shutdown deadline. Optional progress supervision detects stalled execution,
    with no limit on a run that continues to make valid progress. Forced
    termination remains a failed attempt even if data was saved.
    """
    started = time.perf_counter()
    started_monotonic = time.monotonic()
    progress_path = log.parent / "progress.json"
    child_env = env.copy()
    if settings.watchdog is not None:
        child_env["HPI_PROGRESS_PATH"] = str(progress_path.resolve())
    else:
        child_env.pop("HPI_PROGRESS_PATH", None)
    with log.open("w") as stream, termination_as_interrupt():
        child = subprocess.Popen(command, cwd=cwd, env=child_env, stdout=stream, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, start_new_session=True)
        watchdog = (ProgressWatchdog(settings.watchdog, started_monotonic, child.pid)
                    if settings.watchdog is not None else None)
        record = {"pid": child.pid, "pgid": child.pid, "signals": [], "cleanup_complete": False,
                  "shutdown_timeout": False, "cooldown_s": settings.cooldown_s,
                  "watchdog": asdict(settings.watchdog) if settings.watchdog is not None else None}
        try:
            completed_at = None
            next_budget_check = time.monotonic() + settings.budget_check_s
            while child.poll() is None:
                now = time.monotonic()
                if (log.parent / "runtime.json").exists():
                    if completed_at is None:
                        completed_at = now
                    if now - completed_at >= settings.exit_grace_s:
                        record["shutdown_timeout"] = True
                        raise ProgressTimeout(f"Runner did not exit within {settings.exit_grace_s:g} s "
                                              f"after saving runtime.json; see {log}",
                                              {"phase": "shutdown", "idle_s": now - completed_at,
                                               "idle_limit_s": settings.exit_grace_s})
                elif watchdog is not None:
                    watchdog.read(progress_path, now)
                    if watchdog.stalled(now):
                        diagnostic = watchdog.diagnostic(now)
                        raise ProgressTimeout(
                            f"No execution progress in phase {watchdog.phase}, step {watchdog.step}, "
                            f"for {diagnostic['idle_s']:.1f} s (limit {watchdog.limit():g} s); see {log}",
                            diagnostic)
                if now >= next_budget_check:
                    budget.check()
                    next_budget_check = now + settings.budget_check_s
                try:
                    child.wait(timeout=settings.poll_s)
                except subprocess.TimeoutExpired:
                    pass
            record["runner_returncode"] = child.returncode
            failure = log.parent / "failure.json"
            if failure.is_file():
                raise RuntimeError(f"{json.loads(failure.read_text())['error']}; see {failure}")
            if child.returncode:
                raise RuntimeError(f"Runner exited {child.returncode}; see {log}")
        except BaseException as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, ProgressTimeout):
                record["progress_timeout"] = exc.diagnostic
            raise
        finally:
            with defer_interrupts():
                try:
                    cleanup_group(child, settings, record)
                except BaseException as exc:
                    record["cleanup_error"] = f"{type(exc).__name__}: {exc}"
                    raise
                finally:
                    print(f"[HPI] Process {child.pid} returncode={child.returncode}; "
                          f"cleanup_complete={record['cleanup_complete']}; "
                          f"waiting {settings.cooldown_s:g} s before continuing.", flush=True)
                    time.sleep(settings.cooldown_s)
                    record["supervised_wall_s"] = time.perf_counter() - started
                    write_json(log.parent / "process_cleanup.json", record)
    return time.perf_counter() - started
