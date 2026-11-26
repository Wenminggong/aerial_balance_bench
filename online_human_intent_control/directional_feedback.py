"""Read-only analysis of directional feedback in archived wait-and-hold trials.

SI units throughout. No Isaac, controller, or estimator imports are needed.
"""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import gzip
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
from typing import Any

import numpy as np
import yaml


METHODS = ("bayes_continuous", "window_average")
STRENGTHS = ("weak", "middle", "strong")
DISTANCE_LABELS = ("0-0.25", "0.25-0.5", "0.5-1", "1-2", "2-5", "5-10", ">=10")
TIME_LABELS = ("0-1", "1-2", "2-5", "5-10", "10-15")
REQUIRED = (
    "sample_valid", "episode_id", "policy_time_s", "policy_control_active",
    "policy_activation_time_s", "policy_robot_target", "terminated", "truncated",
    "step_pb", "step_pg", "step_vb", "step_theta", "step_omega",
    "step_human_vel_z", "step_human_pos_z", "step_human_pos_ref_z",
    "step_human_target_vel_z", "step_human_pid_target_vel_z",
    "step_human_pos_feedback_vel_z", "acados_nmpc_fallback", "acados_nmpc_solver_status",
)


@dataclass(frozen=True)
class AnalysisConfig:
    window_s: float = 0.5
    tracking_limit_m: float = 0.005
    position_range_limit_m: float = 0.005
    speed_limit_m_s: float = 0.02
    angle_limit_deg: float = 2.0
    angular_speed_limit_rad_s: float = 0.1
    response_threshold_m_s: float = 0.002
    distance_edges_m: tuple[float, ...] = (0.0025, 0.005, 0.01, 0.02, 0.05, 0.1)
    elapsed_edges_s: tuple[float, ...] = (1.0, 2.0, 5.0, 10.0, 15.0)
    sensitivity_windows_s: tuple[float, ...] = (0.25, 1.0, 2.0, 5.0)
    sensitivity_response_thresholds_m_s: tuple[float, ...] = (0.0, 0.001, 0.005)
    sensitivity_stability_scales: tuple[float, ...] = (0.5, 2.0)
    bootstrap_samples: int = 2000
    seed: int = 2026
    minimum_answered_episodes_per_side: int = 30

    def __post_init__(self):
        for name in ("window_s", "tracking_limit_m", "position_range_limit_m",
                     "speed_limit_m_s", "angle_limit_deg", "angular_speed_limit_rad_s"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(self.response_threshold_m_s) or self.response_threshold_m_s < 0:
            raise ValueError("response_threshold_m_s must be finite and nonnegative")
        for name in ("bootstrap_samples", "seed", "minimum_answered_episodes_per_side"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < (0 if name == "seed" else 1):
                raise ValueError(f"{name} must be an integer in its valid range")
        # Fixed bin semantics keep the reports and predefined evidence rule comparable.
        if tuple(self.distance_edges_m) != AnalysisConfig.__dataclass_fields__["distance_edges_m"].default:
            raise ValueError("Distance bins are fixed by this analysis protocol")
        if tuple(self.elapsed_edges_s) != AnalysisConfig.__dataclass_fields__["elapsed_edges_s"].default:
            raise ValueError("Elapsed-time bins are fixed by this analysis protocol")
        for name in ("sensitivity_windows_s", "sensitivity_response_thresholds_m_s",
                     "sensitivity_stability_scales"):
            values = getattr(self, name)
            if any(not math.isfinite(x) or x < 0 or (x == 0 and "threshold" not in name) for x in values):
                raise ValueError(f"Invalid {name}")

    @classmethod
    def read(cls, path: Path | None) -> AnalysisConfig:
        values = yaml.safe_load(path.read_text()) if path else {}
        if values is None:
            values = {}
        if not isinstance(values, dict):
            raise ValueError("Analysis config must be a mapping")
        return cls(**values)


def write_rows(path: Path, rows: list[dict]) -> None:
    """Write union-schema CSVs, representing undefined quantities as NaN."""
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fingerprint(path: Path) -> dict:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path.resolve()), "size_bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def distance_bin(error: float, cfg: AnalysisConfig) -> int:
    # [0, .0025), [.0025, .005), ...; exact zero has no directional label.
    return int(np.searchsorted(cfg.distance_edges_m, abs(error), side="right"))


def time_bin(elapsed: float, cfg: AnalysisConfig) -> int:
    return int(np.searchsorted(cfg.elapsed_edges_s, elapsed - 1e-8, side="left"))


def stability_mask(columns: dict[str, np.ndarray], cfg: AnalysisConfig, scale: float = 1.0) -> np.ndarray:
    """Causal gate: no goal-derived quantities are used here."""
    return (
        columns["state_finite"].astype(bool)
        & (columns["tracking_max_m"] <= cfg.tracking_limit_m * scale)
        & (columns["position_range_m"] <= cfg.position_range_limit_m * scale)
        & (columns["speed_max_m_s"] <= cfg.speed_limit_m_s * scale)
        & (columns["angle_max_rad"] <= np.deg2rad(cfg.angle_limit_deg) * scale)
        & (columns["angular_speed_max_rad_s"] <= cfg.angular_speed_limit_rad_s * scale)
    )


def annotate(rows: list[dict], cfg: AnalysisConfig, scale: float = 1.0,
             threshold: float | None = None) -> list[dict]:
    if not rows:
        return []
    columns = columns_from_rows(rows)
    stable = stability_mask(columns, cfg, scale)
    threshold = cfg.response_threshold_m_s if threshold is None else threshold
    result = []
    for index, original in enumerate(rows):
        row = original.copy()
        h = row["human_velocity_mean_m_s"]
        response = bool(np.isfinite(h) and abs(h) > threshold)
        row.update(stable=bool(stable[index]), response=response, answered=bool(stable[index] and response))
        for axis in ("reference", "actual"):
            e = row[axis + "_error_m"]
            row[axis + "_side"] = int(np.sign(e)) if np.isfinite(e) else 0
            row[axis + "_correct"] = float(e * h > 0) if response and np.isfinite(e) and e != 0 else np.nan
        result.append(row)
    return result


def columns_from_rows(rows: list[dict]) -> dict[str, np.ndarray]:
    return {key: np.asarray([row[key] for row in rows]) for key in rows[0]} if rows else {}


def read_run(directory: Path) -> tuple[dict, dict, list[dict], dict]:
    """Validate archives without executing their original reporting code."""
    config = yaml.safe_load((directory / "resolved_config.yaml").read_text())
    status = yaml.safe_load((directory / "run_status.yaml").read_text())
    if status.get("status") != "complete" or config["control"]["strategy"] != "wait_then_hold":
        raise ValueError(f"Expected a complete wait_then_hold run: {directory}")
    dt = float(config["step_dt"])
    horizon = float(config["environment"]["env"]["episode_length_s"])
    if not math.isfinite(dt) or dt <= 0 or not math.isfinite(horizon) or horizon <= 0:
        raise ValueError("Invalid source time base")
    with np.load(directory / "rollout.npz", allow_pickle=False) as archive:
        missing = set(REQUIRED) - set(archive.files)
        if missing:
            raise ValueError(f"Missing required fields in {directory}: {sorted(missing)}")
        data = {key: archive[key] for key in REQUIRED}
    shape = data["episode_id"].shape
    if len(shape) != 2 or any(value.shape != shape for value in data.values()):
        raise ValueError(f"Expected (steps, environments) fields in {directory}")
    if np.any(np.diff(data["episode_id"], axis=0) < 0) or np.any(data["episode_id"][0] != 0):
        raise ValueError("Invalid episode identities")
    method, _, strength = directory.name.split("__")
    episodes = []
    for env in range(shape[1]):
        first = data["episode_id"][:, env] == 0
        selected = first & data["sample_valid"][:, env]
        times = data["policy_time_s"][first, env].astype(float)
        if not np.isfinite(times).all() or not np.allclose(times, np.arange(len(times)) * dt, atol=2e-5, rtol=0):
            raise ValueError(f"Invalid first-episode clock in {directory.name}, env {env}")
        goals = data["step_pg"][first, env]
        if not np.isfinite(goals).all() or np.ptp(goals) > 1e-6:
            raise ValueError("Expected a finite, constant ground truth")
        active = first & data["policy_control_active"][:, env]
        ids = np.flatnonzero(active)
        activation = np.nan
        target = np.nan
        if len(ids):
            if not np.all(np.diff(ids) == 1):
                raise ValueError("Activation must be contiguous in a frozen-reference trial")
            targets = data["policy_robot_target"][active, env]
            recorded = data["policy_activation_time_s"][active, env]
            activation = float(recorded[0])
            if not np.isfinite(targets).all() or np.ptp(targets) > 1e-6:
                raise ValueError("Frozen reference changed or became nonfinite")
            if not np.isfinite(recorded).all() or not np.allclose(recorded, activation, atol=2e-5, rtol=0):
                raise ValueError("Activation timestamp changed")
            if not np.isclose(activation, data["policy_time_s"][ids[0], env], atol=2e-5):
                raise ValueError("Activation does not match its first control decision")
            target = float(targets[0])
        terminated = bool(data["terminated"][first, env].any())
        truncated = bool(data["truncated"][first, env].any())
        duration = len(times) * dt
        full = bool(not terminated and truncated and duration >= horizon - 1.1 * dt)
        last = int(np.flatnonzero(first)[-1])
        if np.any((data["terminated"][:, env] | data["truncated"][:, env])[:last]):
            raise ValueError("A terminal transition must be the final transition of its episode")
        episodes.append({
            "method": method, "strength": strength, "env_id": env, "episode_id": 0,
            "formal_episode": True, "steps": int(first.sum()), "valid_steps": int(selected.sum()),
            "duration_s": duration, "full_horizon": full, "terminated": terminated,
            "truncated": truncated, "activated": bool(len(ids)), "activation_time_s": activation,
            "frozen_reference_m": target, "goal_m": float(goals[0]),
            "reference_error_m": target - float(goals[0]),
            "activation_row": int(ids[0]) if len(ids) else -1,
            "activation_human_offset_m": float(data["step_human_pos_z"][ids[0], env] -
                                                data["step_human_pos_ref_z"][ids[0], env]) if len(ids) else np.nan,
            "last_observed_time_s": duration,
        })
    audit = {
        "method": method, "strength": strength, "formal_episodes": shape[1],
        "full_horizon_episodes": sum(ep["full_horizon"] for ep in episodes),
        "terminated_episodes": sum(ep["terminated"] for ep in episodes),
        "not_activated_episodes": sum(not ep["activated"] for ep in episodes),
        "activated_episodes": sum(ep["activated"] for ep in episodes),
        "autoreset_frames_excluded": int(np.sum(data["episode_id"] != 0)),
        "first_episode_invalid_frames": int(np.sum((data["episode_id"] == 0) & ~data["sample_valid"])),
        "active_fallback_frames": int(np.sum((data["episode_id"] == 0) & data["policy_control_active"]
                                             & np.isfinite(data["acados_nmpc_fallback"]) & (data["acados_nmpc_fallback"] != 0))),
        "dt_s": dt, "horizon_s": horizon,
    }
    return data, config, episodes, audit


def make_windows(data: dict, episodes: list[dict], dt: float, window_s: float,
                 cfg: AnalysisConfig, human_speed_cap: float) -> tuple[list[dict], dict]:
    """Use integer frame offsets: post-step samples lie in (start, end]."""
    steps = int(round(window_s / dt))
    if steps < 1 or not np.isclose(steps * dt, window_s, atol=1e-8):
        raise ValueError(f"Window {window_s} is not an integer number of source steps")
    rows, audit = [], {"incomplete_tail_frames": 0, "invalid_candidate_windows": 0}
    for ep in episodes:
        if not ep["activated"]:
            continue
        env, start = ep["env_id"], ep["activation_row"]
        last = ep["steps"]
        audit["incomplete_tail_frames"] += (last - start) % steps
        for index, first in enumerate(range(start, last - steps + 1, steps)):
            sl = slice(first, first + steps)
            eligible = (data["episode_id"][sl, env] == 0) & data["sample_valid"][sl, env] & data["policy_control_active"][sl, env]
            if not eligible.all():
                audit["invalid_candidate_windows"] += 1
                continue
            def values(key):
                return data[key][sl, env].astype(float)
            p, g, h = values("step_pb"), ep["goal_m"], values("step_human_vel_z")
            q = ep["frozen_reference_m"]
            state_finite = all(np.isfinite(values(k)).all() for k in (
                "step_pb", "step_vb", "step_theta", "step_omega"))
            offset = values("step_human_pos_z") - values("step_human_pos_ref_z")
            status = values("acados_nmpc_solver_status")
            pid, recenter = values("step_human_pid_target_vel_z"), values("step_human_pos_feedback_vel_z")
            elapsed = (index + 1) * steps * dt
            row = {
                "method": ep["method"], "strength": ep["strength"], "env_id": env, "episode_id": 0,
                "window_index": index, "window_s": window_s, "first_row": first,
                "last_row": first + steps - 1, "samples": steps,
                "start_s": ep["activation_time_s"] + index * steps * dt,
                "end_s": ep["activation_time_s"] + elapsed, "elapsed_end_s": elapsed,
                "time_bin": time_bin(elapsed, cfg), "full_horizon": ep["full_horizon"],
                "frozen_reference_m": q, "goal_m": g, "ball_mean_m": float(p.mean()),
                "reference_error_m": q - g, "actual_error_m": float(p.mean() - g),
                "reference_distance_bin": distance_bin(q - g, cfg),
                "actual_distance_bin": distance_bin(float(p.mean() - g), cfg) if state_finite else -1,
                "state_finite": state_finite, "feedback_finite": bool(np.isfinite(h).all()),
                "tracking_max_m": float(np.abs(p - q).max()), "tracking_mean_m": float((p - q).mean()),
                "position_range_m": float(np.ptp(p)), "speed_max_m_s": float(np.abs(values("step_vb")).max()),
                "angle_max_rad": float(np.abs(values("step_theta")).max()),
                "angular_speed_max_rad_s": float(np.abs(values("step_omega")).max()),
                "ball_crosses_goal": bool(np.isfinite(p).all() and p.min() <= g <= p.max()),
                "human_velocity_mean_m_s": float(h.mean()),
                "human_velocity_rms_m_s": float(np.sqrt(np.mean(h**2))),
                "human_offset_mean_m": float(offset.mean()),
                "human_offset_start_m": float(offset[0]), "human_offset_end_m": float(offset[-1]),
                "activation_human_offset_m": ep["activation_human_offset_m"],
                "human_pid_mean_m_s": float(pid.mean()),
                "human_recenter_mean_m_s": float(recenter.mean()),
                "human_command_mean_m_s": float(values("step_human_target_vel_z").mean()),
                "pid_cap_fraction": float(np.mean(np.abs(pid) >= human_speed_cap * 0.999)) if human_speed_cap > 0 else np.nan,
                "human_speed_cap_fraction": float(np.mean(np.abs(h) >= human_speed_cap * 0.999)) if human_speed_cap > 0 else np.nan,
                "fallback_frames": int(np.sum(np.isfinite(values("acados_nmpc_fallback")) & (values("acados_nmpc_fallback") != 0))),
                "fallback_missing_frames": int(np.sum(~np.isfinite(values("acados_nmpc_fallback")))),
                "solver_nonzero_frames": int(np.sum(np.isfinite(status) & (status != 0))),
                "solver_status_missing_frames": int(np.sum(~np.isfinite(status))),
                "mechanism_finite": bool(np.isfinite(offset).all() and np.isfinite(pid).all() and np.isfinite(recenter).all()),
            }
            rows.append(row)
    return annotate(rows, cfg), audit


def episode_queries(rows: list[dict], episodes: list[dict], cfg: AnalysisConfig) -> list[dict]:
    by_env: dict[int, list[dict]] = {}
    for row in rows:
        by_env.setdefault(row["env_id"], []).append(row)
    result = []
    for ep in episodes:
        windows = by_env.get(ep["env_id"], [])
        stable = next((w for w in windows if w["stable"]), None)
        query = next((w for w in windows if w["answered"]), None)
        row = ep.copy()
        row.update(
            complete_windows=len(windows), stable_windows=sum(w["stable"] for w in windows),
            answered_windows=sum(w["answered"] for w in windows),
            reference_distance_bin=distance_bin(ep["reference_error_m"], cfg) if ep["activated"] else -1,
            reference_side=int(np.sign(ep["reference_error_m"])) if ep["activated"] else 0,
            first_stable_elapsed_s=stable["elapsed_end_s"] if stable else np.nan,
            answered=query is not None,
            first_query_elapsed_s=query["elapsed_end_s"] if query else np.nan,
            query_end_s=query["end_s"] if query else np.nan,
            query_window_index=query["window_index"] if query else -1,
            query_reference_correct=query["reference_correct"] if query else np.nan,
            query_actual_correct=query["actual_correct"] if query else np.nan,
            query_actual_error_m=query["actual_error_m"] if query else np.nan,
            query_human_velocity_mean_m_s=query["human_velocity_mean_m_s"] if query else np.nan,
            query_ball_crosses_goal=query["ball_crosses_goal"] if query else False,
            observation_after_activation_s=ep["duration_s"] - ep["activation_time_s"] if ep["activated"] else np.nan,
            no_answer_reason=("answered" if query else "not_activated" if not ep["activated"] else
                              "no_complete_window" if not windows else "never_stable" if stable is None else "no_clear_feedback"),
        )
        result.append(row)
    return result


def wilson(successes: int, total: int) -> tuple[float, float]:
    if not total:
        return np.nan, np.nan
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, center - radius), min(1.0, center + radius)


def finite_mean(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    return float(np.mean(values[np.isfinite(values)])) if np.isfinite(values).any() else np.nan


def ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(numerator, denominator, out=np.full(np.shape(numerator), np.nan), where=denominator > 0)


def bootstrap_episode_means(values: np.ndarray, cfg: AnalysisConfig, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Resample whole episode rows together, including their undefined cells."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return np.full(values.shape[1], np.nan), np.full((2, values.shape[1]), np.nan)
    valid = np.isfinite(values)
    means = ratio(np.nansum(values, axis=0), valid.sum(axis=0))
    indices = rng.integers(0, len(values), size=(cfg.bootstrap_samples, len(values)))
    sampled = values[indices]
    draws = ratio(np.nansum(sampled, axis=1), np.isfinite(sampled).sum(axis=1))
    bounds = np.full((2, values.shape[1]), np.nan)
    for column in range(values.shape[1]):
        finite = draws[:, column][np.isfinite(draws[:, column])]
        if len(finite):
            bounds[:, column] = np.percentile(finite, [2.5, 97.5])
    return means, bounds


def summarize_windows(columns: dict, selected: np.ndarray, axis: str,
                      cfg: AnalysisConfig, rng: np.random.Generator) -> dict:
    """Each accuracy/coverage estimate weights eligible episodes equally."""
    ids = columns["env_id"][selected]
    n = len(ids)
    _, inverse = np.unique(ids, return_inverse=True)
    count = np.bincount(inverse)
    stable = columns["stable"][selected].astype(bool)
    answered = columns["answered"][selected].astype(bool)
    response = columns["response"][selected].astype(bool)
    correct = columns[axis + "_correct"][selected].astype(float)
    side = columns[axis + "_side"][selected]
    scorable = answered & np.isfinite(correct)
    right = scorable & (correct == 1)
    def per_episode(mask):
        return np.bincount(inverse, weights=mask.astype(float), minlength=len(count))
    counts_stable, counts_answers = per_episode(stable), per_episode(answered)
    values = np.column_stack([
        ratio(counts_stable, count),
        ratio(counts_answers, counts_stable),
        ratio(per_episode(right), per_episode(scorable)),
        ratio(per_episode(right), count),
        ratio(per_episode(right & (side < 0)), per_episode(scorable & (side < 0))),
        ratio(per_episode(right & (side > 0)), per_episode(scorable & (side > 0))),
    ])
    # Balanced draws must retain common episode resamples across both sides.
    state = rng.bit_generator.state
    means, bounds = bootstrap_episode_means(values, cfg, rng)
    row = {
        "windows": n, "episodes": len(count), "stable_windows": int(stable.sum()),
        "stable_episodes": len(np.unique(ids[stable])), "answered_windows": int(answered.sum()),
        "answered_episodes": len(np.unique(ids[answered])),
        "scorable_answered_windows": int(scorable.sum()), "correct_windows": int(right.sum()),
        "wrong_windows": int((scorable & ~right).sum()),
        "silent_stable_windows": int((stable & ~response).sum()),
        "undefined_label_answered_windows": int((answered & ~np.isfinite(correct)).sum()),
        "crossing_goal_windows": int(columns["ball_crosses_goal"][selected].sum()),
        "answered_crossing_goal_windows": int((columns["ball_crosses_goal"][selected] & answered).sum()),
        "answered_side_disagreement_windows": int((answered
            & (columns["reference_side"][selected] != columns["actual_side"][selected])
            & (columns["reference_side"][selected] != 0) & (columns["actual_side"][selected] != 0)).sum()),
        "nonfinite_state_windows": int((~columns["state_finite"][selected].astype(bool)).sum()),
        "nonfinite_feedback_windows": int((~columns["feedback_finite"][selected].astype(bool)).sum()),
        "fallback_windows": int((columns["fallback_frames"][selected] > 0).sum()),
        "solver_nonzero_windows": int((columns["solver_nonzero_frames"][selected] > 0).sum()),
        "raw_window_accuracy": float(right.sum() / scorable.sum()) if scorable.any() else np.nan,
        "raw_stable_coverage": float(stable.mean()) if n else np.nan,
        "raw_response_rate": float(answered.sum() / stable.sum()) if stable.any() else np.nan,
        "raw_correct_yield": float(right.sum() / n) if n else np.nan,
        "answered_below_episodes": len(np.unique(ids[scorable & (side < 0)])),
        "answered_above_episodes": len(np.unique(ids[scorable & (side > 0)])),
    }
    for index, key in enumerate(("stable_coverage", "response_rate", "accuracy", "correct_yield")):
        row.update({key: float(means[index]), key + "_ci_low": float(bounds[0, index]),
                    key + "_ci_high": float(bounds[1, index])})
    row["balanced_accuracy"] = float((means[4] + means[5]) / 2)
    row["balanced_accuracy_ci_low"] = row["balanced_accuracy_ci_high"] = np.nan
    if np.isfinite(means[4:]).all() and len(values):
        clone = np.random.default_rng()
        clone.bit_generator.state = state
        idx = clone.integers(0, len(values), size=(cfg.bootstrap_samples, len(values)))
        sampled = values[idx, 4:]
        draws = ratio(np.nansum(sampled, axis=1), np.isfinite(sampled).sum(axis=1)).mean(axis=1)
        finite = draws[np.isfinite(draws)]
        if len(finite):
            row["balanced_accuracy_ci_low"], row["balanced_accuracy_ci_high"] = map(float, np.percentile(finite, [2.5, 97.5]))
    row["accuracy_bootstrap_degenerate"] = bool(np.isfinite(means[2]) and bounds[0, 2] == bounds[1, 2])
    return row


def window_summaries(rows: list[dict], cfg: AnalysisConfig, rng: np.random.Generator,
                     detailed: bool = True) -> list[dict]:
    if not rows:
        return []
    columns = columns_from_rows(rows)
    result = []
    for axis in (("reference", "actual") if detailed else ("reference",)):
        for db in range(-1, len(DISTANCE_LABELS)):
            for tb in (range(-1, len(TIME_LABELS)) if detailed else (-1,)):
                mask = np.ones(len(rows), dtype=bool)
                if db >= 0:
                    mask &= columns[axis + "_distance_bin"] == db
                if tb >= 0:
                    mask &= columns["time_bin"] == tb
                for side in ((0, -1, 1) if detailed else (0,)):
                    selected = mask & ((columns[axis + "_side"] == side) if side else True)
                    result.append({
                        "method": rows[0]["method"], "strength": rows[0]["strength"], "axis": axis,
                        "distance_bin": db, "distance_cm": DISTANCE_LABELS[db] if db >= 0 else "all",
                        "time_bin": tb, "elapsed_s": TIME_LABELS[tb] if tb >= 0 else "all",
                        "side": side, **summarize_windows(columns, selected, axis, cfg, rng),
                    })
    return result


def summarize_queries(queries: list[dict], cfg: AnalysisConfig) -> tuple[list[dict], list[dict]]:
    """One causal query per episode; nonanswers remain in coverage denominators."""
    result, evidence = [], []
    for db in range(-1, len(DISTANCE_LABELS)):
        group = [q for q in queries if db < 0 or q["reference_distance_bin"] == db]
        sides = {}
        for side in (0, -1, 1):
            cohort = [q for q in group if side == 0 or q["reference_side"] == side]
            answered = [q for q in cohort if q["answered"]]
            scored = [q for q in answered if np.isfinite(q["query_reference_correct"])]
            successes = sum(q["query_reference_correct"] == 1 for q in scored)
            low, high = wilson(successes, len(scored))
            delays = [q["first_query_elapsed_s"] for q in answered]
            row = {
                "method": queries[0]["method"], "strength": queries[0]["strength"],
                "distance_bin": db, "distance_cm": DISTANCE_LABELS[db] if db >= 0 else "all",
                "side": side, "formal_episodes": len(cohort),
                "activated_episodes": sum(q["activated"] for q in cohort),
                "answered_episodes": len(answered), "scorable_answers": len(scored),
                "correct_answers": successes, "wrong_answers": len(scored) - successes,
                "query_coverage": len(answered) / len(cohort) if cohort else np.nan,
                "accuracy": successes / len(scored) if scored else np.nan,
                "accuracy_ci_low": low, "accuracy_ci_high": high,
                "correct_yield": successes / len(cohort) if cohort else np.nan,
                "delay_p50_s": float(np.median(delays)) if delays else np.nan,
                "delay_p90_s": float(np.percentile(delays, 90)) if delays else np.nan,
                "crossing_goal_answers": sum(q["query_ball_crosses_goal"] for q in answered),
            }
            result.append(row)
            sides[side] = row
        left, right = sides[-1], sides[1]
        adequate = min(left["scorable_answers"], right["scorable_answers"]) >= cfg.minimum_answered_episodes_per_side
        supported = adequate and min(left["accuracy_ci_low"], right["accuracy_ci_low"]) > 0.5
        contrary = adequate and min(left["accuracy_ci_high"], right["accuracy_ci_high"]) <= 0.5
        evidence.append({
            "method": queries[0]["method"], "strength": queries[0]["strength"],
            "distance_bin": db, "distance_cm": DISTANCE_LABELS[db] if db >= 0 else "all",
            "below_answers": left["scorable_answers"], "above_answers": right["scorable_answers"],
            "below_accuracy": left["accuracy"], "above_accuracy": right["accuracy"],
            "below_ci_low": left["accuracy_ci_low"], "below_ci_high": left["accuracy_ci_high"],
            "above_ci_low": right["accuracy_ci_low"], "above_ci_high": right["accuracy_ci_high"],
            "balanced_accuracy": (left["accuracy"] + right["accuracy"]) / 2,
            "query_coverage": sides[0]["query_coverage"], "delay_p50_s": sides[0]["delay_p50_s"],
            "status": ("favorable_two_sided" if supported else "contrary_to_direction_assumption"
                       if contrary else "insufficient_side_coverage" if not adequate else "not_above_chance_on_both_sides"),
        })
    return result, evidence


def latency_summary(queries: list[dict], cfg: AnalysisConfig) -> list[dict]:
    result = []
    for t in cfg.elapsed_edges_s:
        ready = [q for q in queries if q["answered"] and q["first_query_elapsed_s"] <= t + 1e-8]
        scored = [q for q in ready if np.isfinite(q["query_reference_correct"])]
        success = sum(q["query_reference_correct"] == 1 for q in scored)
        low, high = wilson(success, len(scored))
        result.append({
            "method": queries[0]["method"], "strength": queries[0]["strength"], "elapsed_s": t,
            "formal_episodes": len(queries),
            "observed_to_deadline_episodes": sum(q["activated"] and q["observation_after_activation_s"] >= t - 1e-8 for q in queries),
            "stable_by_deadline_episodes": sum(np.isfinite(q["first_stable_elapsed_s"]) and q["first_stable_elapsed_s"] <= t + 1e-8 for q in queries),
            "answered_by_deadline_episodes": len(ready), "answer_coverage": len(ready) / len(queries),
            "accuracy": success / len(scored) if scored else np.nan,
            "accuracy_ci_low": low, "accuracy_ci_high": high,
        })
    return result


def correlations_and_mechanisms(rows: list[dict], episodes: list[dict]) -> tuple[list[dict], list[dict]]:
    correlation = []
    for ep in episodes:
        seq = [w for w in rows if w["env_id"] == ep["env_id"]]
        pairs, error_pairs, streak, maximum, previous = [], [], 0, 0, None
        for w in seq:
            valid = w["answered"] and np.isfinite(w["reference_correct"])
            adjacent = previous is not None and w["window_index"] == previous["window_index"] + 1
            if not adjacent:
                streak = 0
            wrong = valid and w["reference_correct"] == 0
            streak = streak + 1 if wrong else 0
            maximum = max(maximum, streak)
            if valid and adjacent and previous["answered"] and np.isfinite(previous["reference_correct"]):
                pairs.append([np.sign(previous["human_velocity_mean_m_s"]), np.sign(w["human_velocity_mean_m_s"])])
                error_pairs.append([1 - previous["reference_correct"], 1 - w["reference_correct"]])
            previous = w
        pair_array = np.asarray(pairs).reshape(-1, 2)
        errors = np.asarray(error_pairs).reshape(-1, 2)
        def corr(array):
            if len(array) < 2 or np.any(np.std(array, axis=0) == 0):
                return np.nan
            return float(np.corrcoef(array.T)[0, 1])
        correlation.append({
            "method": ep["method"], "strength": ep["strength"], "env_id": ep["env_id"], "episode_id": 0,
            "adjacent_answer_pairs": len(pairs), "sign_lag1_correlation": corr(pair_array),
            "error_lag1_correlation": corr(errors),
            "same_sign_fraction": float(np.mean(pair_array[:, 0] == pair_array[:, 1])) if pairs else np.nan,
            "longest_wrong_run_windows": maximum,
            "longest_wrong_run_s": maximum * seq[0]["window_s"] if seq else 0.0,
        })
    mechanisms = []
    if not rows:
        return correlation, mechanisms
    c = columns_from_rows(rows)
    labels = {
        "stable_correct": c["answered"] & (c["reference_correct"] == 1),
        "stable_wrong": c["answered"] & (c["reference_correct"] == 0),
        "stable_silent": c["stable"] & ~c["response"],
        "unstable_responding": ~c["stable"] & c["response"],
    }
    for name, mask in labels.items():
        ids = np.unique(c["env_id"][mask])
        row = {"method": rows[0]["method"], "strength": rows[0]["strength"], "category": name,
               "windows": int(mask.sum()), "episodes": len(ids)}
        features = {
            "abs_human_velocity_m_s": np.abs(c["human_velocity_mean_m_s"]),
            "abs_human_offset_m": np.abs(c["human_offset_mean_m"]),
            "abs_activation_human_offset_m": np.abs(c["activation_human_offset_m"]),
            "abs_pid_m_s": np.abs(c["human_pid_mean_m_s"]),
            "abs_recenter_m_s": np.abs(c["human_recenter_mean_m_s"]),
            "pid_cap_fraction": c["pid_cap_fraction"], "human_speed_cap_fraction": c["human_speed_cap_fraction"],
            "goal_crossing_fraction": c["ball_crosses_goal"].astype(float),
            "fallback_fraction": (c["fallback_frames"] > 0).astype(float),
            "pid_opposes_net_feedback_fraction": (c["human_pid_mean_m_s"] * c["human_velocity_mean_m_s"] < 0).astype(float),
            "recenter_opposes_net_feedback_fraction": (c["human_recenter_mean_m_s"] * c["human_velocity_mean_m_s"] > 0).astype(float),
        }
        for key, values in features.items():
            row[key] = finite_mean(np.asarray([finite_mean(values[mask & (c["env_id"] == env)]) for env in ids]))
        mechanisms.append(row)
    return correlation, mechanisms


def scenarios(cfg: AnalysisConfig) -> list[tuple[str, float, float, float, bool]]:
    result = [("primary", cfg.window_s, 1.0, cfg.response_threshold_m_s, False)]
    result += [(f"window_{w:g}s", w, 1.0, cfg.response_threshold_m_s, False)
               for w in cfg.sensitivity_windows_s if w != cfg.window_s]
    result += [(f"response_{v:g}m_s", cfg.window_s, 1.0, v, False)
               for v in cfg.sensitivity_response_thresholds_m_s if v != cfg.response_threshold_m_s]
    result += [(f"stability_x{s:g}", cfg.window_s, s, cfg.response_threshold_m_s, False)
               for s in cfg.sensitivity_stability_scales if s != 1]
    result += [("full_horizon_only", cfg.window_s, 1.0, cfg.response_threshold_m_s, True)]
    return result


def validate_tables(tables: dict) -> dict:
    """Check publication invariants against the primary traceable window table."""
    for audit in tables["cohort_audit"]:
        same_group = lambda row: row["method"] == audit["method"] and row["strength"] == audit["strength"]
        windows = [w for w in tables["windows"] if same_group(w)]
        queries = [q for q in tables["episode_queries"] if same_group(q)]
        if len(windows) != audit["complete_windows"] or len(queries) != audit["formal_episodes"]:
            raise AssertionError("Cohort/window count mismatch")
        if sum(w["stable"] for w in windows) != audit["stable_windows"]:
            raise AssertionError("Stable window count mismatch")
        first_answers = {}
        for w in windows:
            if w["episode_id"] != 0 or w["end_s"] <= w["start_s"]:
                raise AssertionError("Invalid primary window identity or interval")
            if w["answered"]:
                first_answers.setdefault(w["env_id"], w)
        for q in queries:
            answer = first_answers.get(q["env_id"])
            if q["answered"] != (answer is not None):
                raise AssertionError("Query availability mismatch")
            if answer is not None and q["query_window_index"] != answer["window_index"]:
                raise AssertionError("Query was not the first causal eligible answer")
    for row in tables["window_summary"] + tables["sensitivity_summary"]:
        for key in ("stable_coverage", "response_rate", "accuracy", "correct_yield", "balanced_accuracy"):
            if np.isfinite(row[key]) and not -1e-12 <= row[key] <= 1 + 1e-12:
                raise AssertionError(f"Invalid rate: {key}")
        if row["answered_windows"] > row["stable_windows"] or row["stable_windows"] > row["windows"]:
            raise AssertionError("Invalid selection denominators")
    return {"status": "passed", "formal_episodes": len(tables["episode_queries"]),
            "primary_windows": len(tables["windows"]), "group_count": len(tables["cohort_audit"]),
            "checks": ["cohort and window counts", "first-episode identity",
                       "earliest causal query", "rate bounds", "nested selection denominators"]}


def create_analysis(suite: Path, output: Path, cfg: AnalysisConfig,
                    config_path: Path | None = None, command: list[str] | None = None) -> dict:
    """Produce in a temporary sibling directory, then publish only a complete result."""
    import tempfile
    import matplotlib

    suite, output = suite.resolve(), output.resolve()
    if output == suite or suite in output.parents:
        raise ValueError("Output must be outside the source suite")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Refusing to overwrite nonempty output: {output}")
    directories = [suite / "runs" / f"{m}__wait_then_hold__{s}" for m in METHODS for s in STRENGTHS]
    paths = [d / f for d in directories for f in ("rollout.npz", "resolved_config.yaml", "run_status.yaml")]
    if config_path:
        paths.append(config_path.resolve())
    sources = [fingerprint(p) for p in paths]
    output.parent.mkdir(parents=True, exist_ok=True)
    tables: dict[str, list[dict]] = {key: [] for key in (
        "cohort_audit", "windows", "episode_queries", "window_summary", "query_summary",
        "direction_evidence", "latency_summary", "episode_correlations", "mechanism_summary",
        "sensitivity_summary", "sensitivity_queries", "sensitivity_evidence",
        "label_comparison",
    )}
    cfg_dict = json.loads(json.dumps(asdict(cfg)))
    with tempfile.TemporaryDirectory(prefix=".directional-feedback-", dir=output.parent) as temporary:
        staging = Path(temporary) / "result"
        staging.mkdir()
        (staging / "analysis_config.yaml").write_text(yaml.safe_dump(cfg_dict, sort_keys=False), encoding="utf-8")
        for run_index, directory in enumerate(directories):
            print(f"[{run_index+1}/6] Read and analyze {directory.name}", flush=True)
            data, source_config, episodes, audit = read_run(directory)
            dt = float(source_config["step_dt"])
            cap = float(source_config["environment"]["robustness"]["human_vel_max_speed"])
            windows, win_audit = make_windows(data, episodes, dt, cfg.window_s, cfg, cap)
            queries = episode_queries(windows, episodes, cfg)
            audit.update(win_audit)
            audit.update(
                complete_windows=len(windows), stable_windows=sum(w["stable"] for w in windows),
                answered_windows=sum(w["answered"] for w in windows),
                episodes_with_complete_window=sum(q["complete_windows"] > 0 for q in queries),
                episodes_with_stable_window=sum(q["stable_windows"] > 0 for q in queries),
                episodes_with_answer=sum(q["answered"] for q in queries),
                nonfinite_state_windows=sum(not w["state_finite"] for w in windows),
                nonfinite_feedback_windows=sum(not w["feedback_finite"] for w in windows),
                nonfinite_mechanism_windows=sum(not w["mechanism_finite"] for w in windows),
            )
            tables["cohort_audit"].append(audit)
            tables["windows"].extend(windows)
            tables["episode_queries"].extend(queries)
            rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, run_index, 0]))
            primary_summary = window_summaries(windows, cfg, rng)
            tables["window_summary"].extend(primary_summary)
            cols = columns_from_rows(windows)
            lrng = np.random.default_rng(np.random.SeedSequence([cfg.seed, run_index, 100]))
            for db in range(-1, len(DISTANCE_LABELS)):
                selected = np.ones(len(windows), bool) if db == -1 else cols["reference_distance_bin"] == db
                reference = next(r for r in primary_summary if r["axis"] == "reference"
                                 and r["distance_bin"] == db and r["time_bin"] == -1 and r["side"] == 0)
                actual = summarize_windows(cols, selected, "actual", cfg, lrng)
                tables["label_comparison"].append({
                    "method": episodes[0]["method"], "strength": episodes[0]["strength"],
                    "reference_distance_bin": db, "distance_cm": DISTANCE_LABELS[db] if db >= 0 else "all",
                    "windows": reference["windows"], "answered_windows": reference["answered_windows"],
                    "answered_side_disagreement_windows": reference["answered_side_disagreement_windows"],
                    "answered_crossing_goal_windows": reference["answered_crossing_goal_windows"],
                    **{f"{axis}_{k}": row[k] for axis, row in (("reference", reference), ("actual", actual))
                       for k in ("accuracy", "accuracy_ci_low", "accuracy_ci_high", "balanced_accuracy")},
                })
            query_summary, evidence = summarize_queries(queries, cfg)
            tables["query_summary"].extend(query_summary)
            tables["direction_evidence"].extend(evidence)
            tables["latency_summary"].extend(latency_summary(queries, cfg))
            correlation, mechanism = correlations_and_mechanisms(windows, episodes)
            tables["episode_correlations"].extend(correlation)
            tables["mechanism_summary"].extend(mechanism)
            for scenario_index, (name, width, scale, threshold, full_only) in enumerate(scenarios(cfg)):
                raw = windows if width == cfg.window_s else make_windows(data, episodes, dt, width, cfg, cap)[0]
                scenario_windows = annotate(raw, cfg, scale, threshold)
                selected_episodes = [ep for ep in episodes if not full_only or ep["full_horizon"]]
                if full_only:
                    scenario_windows = [w for w in scenario_windows if w["full_horizon"]]
                sq = episode_queries(scenario_windows, selected_episodes, cfg)
                _, se = summarize_queries(sq, cfg) if sq else ([], [])
                metadata = {"scenario": name, "window_s": width, "stability_scale": scale,
                            "response_threshold_m_s": threshold, "full_horizon_only": full_only}
                srng = np.random.default_rng(np.random.SeedSequence([cfg.seed, run_index, scenario_index + 1]))
                summaries = ([r.copy() for r in primary_summary if r["axis"] == "reference" and r["time_bin"] == -1 and r["side"] == 0]
                             if name == "primary" else window_summaries(scenario_windows, cfg, srng, detailed=False))
                q_summary, _ = summarize_queries(sq, cfg) if sq else ([], [])
                for row in summaries:
                    match = next(q for q in q_summary if q["side"] == 0 and q["distance_bin"] == row["distance_bin"])
                    row.update({key: match[key] for key in ("query_coverage", "delay_p50_s", "delay_p90_s")})
                    row.update(first_query_accuracy=match["accuracy"], first_query_ci_low=match["accuracy_ci_low"],
                               first_query_ci_high=match["accuracy_ci_high"], formal_episodes=match["formal_episodes"])
                tables["sensitivity_summary"].extend({**metadata, **row} for row in summaries)
                tables["sensitivity_queries"].extend({**metadata, **row} for row in sq)
                tables["sensitivity_evidence"].extend({**metadata, **row} for row in se)
            del data
        validation = validate_tables(tables)
        (staging / "validation.json").write_text(json.dumps(validation, indent=2) + "\n", encoding="utf-8")
        for key, rows in tables.items():
            write_rows(staging / (key + (".csv.gz" if key == "windows" else ".csv")), rows)
        from .directional_feedback_report import make_figures, write_report
        cases = make_figures(staging, suite, tables, cfg)
        write_rows(staging / "case_selection.csv", cases)
        write_report(staging, suite, tables, cfg)
        # Verify all inputs a second time; analysis never opens them for writing.
        after = [fingerprint(p) for p in paths]
        if after != sources:
            raise RuntimeError("Source inputs changed during analysis; refusing to publish")
        manifest = {
            "status": "complete", "suite": str(suite), "output": str(output),
            "command": command or sys.argv, "python": sys.version, "platform": platform.platform(),
            "packages": {"numpy": np.__version__, "matplotlib": matplotlib.__version__, "PyYAML": yaml.__version__},
            "sources": sources, "source_hashes_verified_after_analysis": True,
            "analysis_sources": [fingerprint(Path(__file__)), fingerprint(Path(__file__).with_name("directional_feedback_report.py")),
                                 fingerprint(Path(__file__).parents[1] / "scripts" / "analyze_human_directional_feedback.py")],
            "table_rows": {key: len(value) for key, value in tables.items()},
            "protocol": {
                "units": "SI; distance labels and figure axes explicitly convert to cm",
                "frames": "Post-step t=decision_time+dt; integer grid windows (start,end], ending at the decision-ready observation",
                "distance_bins": "Left-closed right-open; exact zero is not scored as left or right",
                "time_bins": "Right-closed, grouped by window END time",
                "window_statistics": "Equal episode weights; within each episode count ratios; conditional denominators exclude only undefined rates",
                "bootstrap": "Episode-cluster percentile intervals; 2000 by default; SeedSequence(seed,run_index,scenario_index); pointwise",
                "queries": "Earliest stable window with abs(mean measured human velocity)>threshold; no goal in gate",
                "independence": "One reference per episode; no cross-method seed pairing; windows are not independent queries",
                "fixed_scope": "Six archived simulation wait groups; no new simulations or probability model fitting",
            },
            "artifacts": [str(p.relative_to(staging)) for p in sorted(staging.rglob("*")) if p.is_file()],
        }
        (staging / "source_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if output.exists():
            if any(output.iterdir()):
                raise FileExistsError(f"Output became nonempty during analysis: {output}")
            output.rmdir()
        staging.rename(output)
    print(f"Complete: {output / 'report_zh.md'}", flush=True)
    return manifest
