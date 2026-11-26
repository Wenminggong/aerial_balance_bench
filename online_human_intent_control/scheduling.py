"""Episode-local schedules driven only by published causal estimates."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

try:
    from ..refine_offline_human_intent_estimation.methods.position import RollingMean
except ImportError:
    from refine_offline_human_intent_estimation.methods.position import RollingMean


@dataclass
class TargetScheduleCfg:
    strategy: str = "wait_then_hold"
    wait_seconds: float = 5.0
    freeze_mode: str = "latest"
    freeze_window_seconds: float = 1.0

    def __post_init__(self):
        if self.strategy not in ("wait_then_hold", "follow"):
            raise ValueError("strategy must be wait_then_hold or follow")
        if self.freeze_mode not in ("latest", "mean"):
            raise ValueError("freeze_mode must be latest or mean")
        for name in ("wait_seconds", "freeze_window_seconds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.wait_seconds < 0 or self.freeze_window_seconds <= 0:
            raise ValueError("wait_seconds must be nonnegative and freeze_window_seconds positive")


class TargetScheduler:
    """Publish after transitions; activate only when a subsequent action is requested."""

    def __init__(self, cfg: TargetScheduleCfg, size: int, dt: float):
        if size < 1 or not math.isfinite(dt) or dt <= 0:
            raise ValueError("size and dt must be positive")
        self.cfg, self.size, self.dt = cfg, size, dt
        self.wait_steps = max(1, math.ceil(cfg.wait_seconds / dt - 1e-9))
        self.mean = RollingMean(max(1, math.ceil(cfg.freeze_window_seconds / dt - 1e-9)), size)
        self.steps = np.zeros(size, dtype=np.int64)
        self.latest = np.full(size, np.nan)
        self.window_mean = np.full(size, np.nan)
        self.target = np.full(size, np.nan)
        self.active = np.zeros(size, dtype=bool)
        self.activation_time = np.full(size, np.nan)
        self.reference_update_time = np.full(size, np.nan)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.steps[ids] = 0
        self.active[ids] = False
        for value in (self.latest, self.window_mean, self.target,
                      self.activation_time, self.reference_update_time):
            value[ids] = np.nan
        self.mean.reset(env_ids)

    def publish(self, estimate: np.ndarray):
        value = np.asarray(estimate, dtype=np.float64)
        if value.shape != (self.size,) or not np.isfinite(value).all():
            raise ValueError("Published estimates must be finite with shape (num_envs,)")
        if np.any((value < 0) | (value > .7)):
            raise ValueError("Published estimates must lie in [0, 0.7] m")
        self.steps += 1
        self.latest[:] = value
        self.window_mean[:] = self.mean.update(value, np.ones(self.size, dtype=bool))

    def reference(self, ball_position: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ready = self.steps >= (1 if self.cfg.strategy == "follow" else self.wait_steps)
        entering = ready & ~self.active
        now = self.steps * self.dt
        self.activation_time[entering] = now[entering]
        self.active |= ready
        if self.cfg.strategy == "follow":
            self.target[ready] = self.latest[ready]
            self.reference_update_time[ready] = now[ready]
        else:
            value = self.latest if self.cfg.freeze_mode == "latest" else self.window_mean
            self.target[entering] = value[entering]
            self.reference_update_time[entering] = now[entering]
        return np.where(self.active, self.target, ball_position), self.active.copy()
