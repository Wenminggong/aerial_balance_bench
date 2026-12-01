"""Optional progress telemetry: stdlib only, no timer thread or simulation state."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import statistics
import time


PHASES = ("spawn", "app_start", "imports", "configuration", "environment", "policy",
          "ready", "reset", "rollout", "save", "shutdown")


@dataclass(frozen=True)
class WatchdogSettings:
    startup_idle_s: float = 120.0
    build_idle_s: float = 600.0
    rollout_idle_s: float = 60.0
    max_rollout_idle_s: float = 300.0
    progress_factor: float = 8.0
    max_retries: int = 2

    def __post_init__(self):
        for name, value in asdict(self).items():
            if name == "max_retries":
                if type(value) is not int or value < 0:
                    raise ValueError("max_retries must be a nonnegative integer")
            elif not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.max_rollout_idle_s < self.rollout_idle_s:
            raise ValueError("max_rollout_idle_s must be >= rollout_idle_s")


class ProgressReporter:
    """Only the worker's actual execution path can advance this report."""
    def __init__(self, path: Path, interval_s: float = 1.0):
        self.path, self.interval_s = path, interval_s
        self.phase, self.step, self.written_at = "spawn", -1, float("-inf")

    def report(self, phase: str, step: int = -1) -> None:
        now = time.monotonic()
        if phase not in PHASES or PHASES.index(phase) < PHASES.index(self.phase):
            return
        if phase == self.phase and (phase != "rollout" or step <= self.step):
            return
        if phase == self.phase and now - self.written_at < self.interval_s:
            return
        value = {"version": 1, "pid": os.getpid(), "phase": phase, "step": step,
                 "monotonic_s": now}
        temp = self.path.with_name(self.path.name + ".tmp")
        try:
            temp.write_text(json.dumps(value))
            os.replace(temp, self.path)
        except OSError:
            # Telemetry cannot change the controller/plant's normal error path.
            # The parent will diagnose missing progress if reporting stays broken.
            return
        self.phase, self.step, self.written_at = phase, step, now


_reporter: ProgressReporter | None = None


def report_progress(phase: str, *, step: int = -1) -> None:
    global _reporter
    destination = os.environ.get("HPI_PROGRESS_PATH")
    if not destination:
        return
    path = Path(destination)
    if _reporter is None or _reporter.path != path:
        _reporter = ProgressReporter(path)
    _reporter.report(phase, step)


class ProgressWatchdog:
    """Track stage/step advancement, never log chatter or background liveness."""
    def __init__(self, settings: WatchdogSettings, started: float, pid: int):
        self.settings, self.started, self.pid = settings, started, pid
        self.phase, self.step = "spawn", -1
        self.last_progress = started
        self.intervals: list[float] = []

    def observe(self, payload: dict, now: float) -> None:
        phase, step, stamp = payload.get("phase"), payload.get("step"), payload.get("monotonic_s")
        if (payload.get("version") != 1 or payload.get("pid") != self.pid or phase not in PHASES
                or type(step) is not int or not isinstance(stamp, (int, float))
                or not math.isfinite(stamp) or not self.started <= stamp <= now):
            return
        old_index, new_index = PHASES.index(self.phase), PHASES.index(phase)
        if new_index < old_index or stamp < self.last_progress:
            return
        if new_index == old_index and (phase != "rollout" or step <= self.step):
            return
        if phase == self.phase == "rollout" and stamp > self.last_progress:
            self.intervals.append(stamp - self.last_progress)
            self.intervals = self.intervals[-20:]
        self.phase, self.step, self.last_progress = phase, step, stamp

    def read(self, path: Path, now: float) -> None:
        try:
            value = json.loads(path.read_text())
        except (OSError, ValueError):
            return
        if isinstance(value, dict):
            self.observe(value, now)

    def limit(self) -> float:
        cfg = self.settings
        if self.phase == "policy":
            return cfg.build_idle_s
        if self.phase == "rollout":
            adaptive = cfg.progress_factor * statistics.median(self.intervals) if self.intervals else 0.0
            return min(cfg.max_rollout_idle_s, max(cfg.rollout_idle_s, adaptive))
        return cfg.startup_idle_s

    def stalled(self, now: float) -> bool:
        return now - self.last_progress >= self.limit()

    def diagnostic(self, now: float) -> dict:
        return {"phase": self.phase, "last_step": self.step,
                "idle_s": now - self.last_progress, "idle_limit_s": self.limit(),
                "attempt_elapsed_s": now - self.started}
