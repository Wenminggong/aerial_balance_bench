"""Episode-level hover diagnostics independent of Isaac and policy control."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class HoverDiagnosticsCfg:
    late_start_s: float = 5.0
    mean_velocity_tolerance: float = 0.003
    height_tolerance: float = 0.06

    def __post_init__(self):
        for key, value in vars(self).items():
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"runner.hover_diagnostics.{key} must be finite and nonnegative")


class HoverDiagnostics:
    """Collect post-action measurements, retaining early and unfinished episodes.

    Episode IDs start at zero per environment. A full episode is a time-limit
    truncation without simultaneous termination. Samples at t >= late_start_s
    enter the late window; timestamps are episode-relative end-of-step times.
    """

    def __init__(self, num_envs: int, step_dt: float, max_velocity: float, cfg: HoverDiagnosticsCfg):
        self.step_dt = step_dt
        self.max_velocity = max_velocity
        self.cfg = cfg
        self.episode_ids = np.zeros(num_envs, dtype=np.int64)
        self._samples: list[list[tuple]] = [[] for _ in range(num_envs)]
        self.rows: list[dict] = []

    def update(self, policy: dict[str, np.ndarray], step: dict[str, np.ndarray],
               terminated: np.ndarray, truncated: np.ndarray):
        for env_id, samples in enumerate(self._samples):
            samples.append((
                policy["ou_theta"][env_id], policy["ou_std"][env_id],
                policy["command_velocity"][env_id], step["vrz"][env_id], step["drz"][env_id],
                policy["velocity_clipped"][env_id], policy["acceleration_clipped"][env_id],
            ))
            if terminated[env_id] or truncated[env_id]:
                self._finish(env_id, bool(terminated[env_id]), bool(truncated[env_id]))

    def finish_uncompleted(self):
        """Flush remaining trajectories when the runner stops (never filter them)."""
        for env_id, samples in enumerate(self._samples):
            if samples:
                self._finish(env_id, False, False)

    def _window_stats(self, data: np.ndarray) -> dict:
        stats = {"samples": len(data), "duration_s": len(data) * self.step_dt}
        for name, col in (("command_velocity", 2), ("actual_velocity", 3)):
            values = data[:, col]
            stats.update({
                name + "_mean": float(np.mean(values)) if len(data) else None,
                name + "_rms": float(np.sqrt(np.mean(values ** 2))) if len(data) else None,
                name + "_abs_p95": float(np.percentile(np.abs(values), 95)) if len(data) else None,
                name + "_abs_max": float(np.max(np.abs(values))) if len(data) else None,
            })
        excess = np.maximum(np.abs(data[:, 3]) - self.max_velocity, 0)
        stats.update({
            "actual_velocity_exceed_count": int(np.count_nonzero(excess > 1e-6)),
            "actual_velocity_exceed_fraction": float(np.mean(excess > 1e-6)) if len(data) else None,
            "actual_velocity_max_excess": float(np.max(excess)) if len(data) else None,
            "height_std": float(np.std(data[:, 4])) if len(data) else None,
            "height_peak_to_peak": float(np.ptp(data[:, 4])) if len(data) else None,
            "height_abs_max": float(np.max(np.abs(data[:, 4]))) if len(data) else None,
            "height_end": float(data[-1, 4]) if len(data) else None,
            "velocity_clip_fraction": float(np.mean(data[:, 5])) if len(data) else None,
            "acceleration_clip_fraction": float(np.mean(data[:, 6])) if len(data) else None,
        })
        return stats

    def _finish(self, env_id: int, terminated: bool, truncated: bool):
        data = np.asarray(self._samples[env_id], dtype=np.float64)
        full = self._window_stats(data)
        times = (np.arange(len(data)) + 1) * self.step_dt
        late = self._window_stats(data[times >= self.cfg.late_start_s - 1e-9])
        mean_pass = (abs(late["actual_velocity_mean"]) <= self.cfg.mean_velocity_tolerance
                     if late["samples"] else None)
        height_pass = full["height_abs_max"] <= self.cfg.height_tolerance
        complete = truncated and not terminated
        self.rows.append({
            "env_id": env_id, "episode_id": int(self.episode_ids[env_id]),
            "ou_theta": float(data[0, 0]), "ou_std": float(data[0, 1]),
            "length_steps": len(data), "duration_s": len(data) * self.step_dt,
            "terminated": terminated, "truncated": truncated, "complete": complete,
            "end_status": "terminated" if terminated else "time_limit" if truncated else "unfinished",
            "late_mean_velocity_pass": mean_pass, "full_height_pass": height_pass,
            "diagnostic_pass": bool(mean_pass and height_pass),
            **{"full_" + key: value for key, value in full.items()},
            **{"late_" + key: value for key, value in late.items()},
        })
        self._samples[env_id].clear()
        self.episode_ids[env_id] += 1

    def summary(self) -> dict:
        complete = [row for row in self.rows if row["complete"]]
        passed = sum(row["diagnostic_pass"] for row in complete)
        rms = [row["late_actual_velocity_rms"] for row in complete if row["late_samples"]]
        median_rms = float(np.median(rms)) if rms else None
        enough = len(complete) >= 10
        diagnostic_pass = enough and passed >= math.ceil(0.9 * len(complete))
        rms_pass = median_rms is not None and 0.015 <= median_rms <= 0.025
        return {
            "recorded_episodes": len(self.rows), "complete_episodes": len(complete),
            "early_terminated_episodes": sum(row["terminated"] for row in self.rows),
            "unfinished_episodes": sum(row["end_status"] == "unfinished" for row in self.rows),
            "diagnostic_pass_episodes": passed, "enough_complete_episodes": enough,
            "late_actual_velocity_rms_median": median_rms,
            "mean_height_acceptance_pass": diagnostic_pass, "rms_target_pass": rms_pass,
            "statistical_acceptance_pass": diagnostic_pass and rms_pass,
            "actual_velocity_exceed_count": sum(row["full_actual_velocity_exceed_count"] for row in self.rows),
            "actual_velocity_max_excess": max((row["full_actual_velocity_max_excess"] for row in self.rows), default=0.0),
        }
