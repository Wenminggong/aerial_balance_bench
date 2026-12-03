"""First-episode analysis, with terminal boundaries and no reset crossings."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..storage import FROZEN_METHODS, replay_frozen, FIELDS, PREDICTED_FIELDS, load_raw, reconstruct_preview, sine_preview_parameters, write_json


def error_metrics(prediction, truth, mask) -> dict:
    error = np.asarray(prediction, np.float64)[mask] - np.asarray(truth, np.float64)[mask]
    return {"count": int(error.size), "mae": float(np.abs(error).mean()) if error.size else None,
            "rmse": float(np.sqrt(np.square(error).mean())) if error.size else None}


def episode_metrics(raw: dict) -> dict:
    lengths = raw["lengths"]
    steps, n = raw["step_pb"].shape
    k = np.arange(steps)[:, None]
    valid = k < lengths
    if (lengths <= 0).any() or (lengths > steps).any():
        raise ValueError("Invalid episode lengths")
    env = np.arange(n)
    if not (raw["terminated"][lengths-1, env] | raw["truncated"][lengths-1, env]).all():
        raise ValueError("First episode has no terminal transition")
    pg = raw["initial"]["observations"][:, 9]
    error = np.abs(raw["step_pb"].astype(np.float64) - pg)
    max_steps = raw["metadata"]["max_steps"]
    dt = raw["metadata"]["dt"]
    survived = raw["truncated"][lengths-1, env] & ~raw["terminated"][lengths-1, env]
    squared = np.where(valid, error**2, 0).sum(axis=0)
    action = raw["actions"][..., 0].astype(np.float64)
    maintenance = valid & ((k+1)*dt >= 5) & survived[None, :]
    m_count = maintenance.sum(axis=0)
    post_vrz = np.concatenate([raw["observations"][1:, :, 7], np.zeros((1, n), np.float32)])
    post_vrz[lengths-1, env] = raw["terminal_observations"][:, 7]
    result = {
        "mae": np.where(valid, error, 0).sum(axis=0)/lengths,
        "rmse": np.sqrt(squared/lengths),
        "max_error": np.where(valid, error, 0).max(axis=0),
        "survival": survived.astype(float),
        "failure_penalized_rmse": np.sqrt((squared + (max_steps-lengths)*.5**2)/max_steps),
        "target_zone_fraction": ((error <= .01) & valid).sum(axis=0)/max_steps,
        "maintenance_rmse": np.where(m_count > 0, np.sqrt(np.where(maintenance, error**2, 0).sum(axis=0)
                                                         / np.maximum(m_count, 1)), np.nan),
        "action_rms": np.sqrt(np.where(valid, action**2, 0).sum(axis=0)/lengths),
        "action_saturation": ((np.abs(action) >= raw["metadata"]["action_limit"]-1e-7) & valid).sum(axis=0)/lengths,
        "solver_failure": ((raw["solver_status"] != 0) & valid).sum(axis=0)/lengths,
        "solver_fallback": (raw["solver_fallback"] & valid).sum(axis=0)/lengths,
        "human_tracking_rmse": np.sqrt(np.where(valid, (raw["human_vel_z"]-raw["human_target_vel_z"])**2, 0).sum(axis=0)/lengths),
        "human_max_displacement": np.where(valid, np.abs(raw["human_pos_z"]-raw["initial"]["human_pos_z"]), 0).max(axis=0),
        "human_max_abs_velocity": np.where(valid, np.abs(raw["human_vel_z"]), 0).max(axis=0),
        "human_max_abs_acceleration": np.where(valid, np.abs(raw["human_acc_z"]), 0).max(axis=0),
        "drone_response_tracking_rmse": np.sqrt(np.where(valid, (post_vrz-raw["velocity_response_target_z"])**2, 0).sum(axis=0)/lengths),
    }
    for key in ("arj_fallback", "arj_covariance_repaired"):
        if key in raw:
            result[key] = (raw[key] & valid).sum(axis=0)/lengths
    if "termination_reason" in raw:
        reason = raw["termination_reason"][lengths-1, env]
        for name, bit in raw["metadata"]["termination_reason_bits"].items():
            result["ended_"+name] = ((reason & bit) != 0).astype(float)
    return result


def forecasts(raw: dict) -> dict:
    meta, initial, lengths = raw["metadata"], raw["initial"], raw["lengths"]
    steps, n = raw["actual_human_velocity_pre"].shape
    env = np.arange(n)
    # Explicit final boundary preserves pairs landing on the last physical step.
    actual = np.concatenate([raw["actual_human_velocity_pre"], np.zeros((1, n), np.float32)])
    actual[lengths, env] = raw["human_vel_z"][lengths-1, env]
    command = np.concatenate([initial["human_target_vel_z"][None], raw["human_target_vel_z"]])
    state = np.concatenate([raw["observations"], np.zeros((1, n, 11), np.float32)])
    state[lengths, env] = raw["terminal_observations"]
    result = {"human_velocity": {}, "oracle_command": {}, "delay_state": None}
    sine_params = sine_preview_parameters(meta["method"], initial)
    frozen = None
    if meta["method"] in FROZEN_METHODS:
        model = meta["resolved_policy"]["frozen_velocity_model"]
        np.testing.assert_allclose(meta["offsets"], np.arange(len(meta["offsets"]))*model["step_dt"],
                                   rtol=0, atol=1e-7)
        frozen = replay_frozen(meta["method"], raw["human_measurement"], raw["frozen_preview_state"],
                               model, len(meta["offsets"])-1)
    for lead, offset in enumerate(meta["offsets"]):
        if lead > steps:
            result["human_velocity"][str(lead)] = {"count": 0, "mae": None, "rmse": None}
            if meta["method"] == "oracle_sine":
                result["oracle_command"][str(lead)] = dict(result["human_velocity"][str(lead)])
            continue
        count = min(steps, steps + 1 - lead)
        k = np.arange(count)[:, None]
        mask = (k < lengths) & (k + lead <= lengths)
        if frozen is not None:
            prediction = next(frozen)[:count]
        else:
            prediction = reconstruct_preview(
                meta["method"], raw["human_measurement"][:count], np.array([offset]),
                arj_state=raw.get("arj_state", None)[:count] if "arj_state" in raw else None,
                **sine_params, lambda_j=meta["lambda_j"],
                time_s=k * meta["decimation"] * meta["physics_dt"])[..., 0]
        result["human_velocity"][str(lead)] = error_metrics(prediction, actual[lead:lead+count], mask)
        if meta["method"] == "oracle_sine":
            result["oracle_command"][str(lead)] = error_metrics(prediction, command[lead:lead+count], mask)
    d = meta["task"]["condition"]["delay"]
    if d > 0:
        count = max(0, min(steps, steps+1-d))
        k = np.arange(count)[:, None]
        mask = (k < lengths) & (k+d <= lengths)
        result["delay_state"] = {name: error_metrics(raw["predicted_"+name][:count], state[d:d+count, :, FIELDS.index(name)], mask)
                                 for name in PREDICTED_FIELDS}
    result["offsets_s"] = meta["offsets"]
    result["delay_endpoint"] = d
    result["terminal_endpoint"] = len(meta["offsets"])-1
    return result


def analyze_run(directory: Path) -> dict:
    if not (directory / "rollout.h5").exists():
        # Keep historical field names and established analysis behavior intact.
        from scripts.analyze_human_motion_rollouts import analyze_run as analyze_legacy
        return analyze_legacy(directory)
    raw = load_raw(directory / "rollout.h5")
    metrics = episode_metrics(raw)
    with np.load(directory / "benchmark_episodes.npz", allow_pickle=False) as f:
        for k in ("mae", "rmse", "max_error"):
            np.testing.assert_allclose(metrics[k], f[k], atol=1e-6, rtol=1e-5)
        metrics.update({k: f[k].copy() for k in f.files})  # exact benchmark definitions
    np.savez_compressed(directory / "episode_metrics.npz", **metrics)
    prediction = forecasts(raw)
    write_json(directory / "forecast.json", prediction)
    runtime = json.loads((directory / "runtime.json").read_text())
    summary = {k: float(v[np.isfinite(v)].mean()) if np.isfinite(v).any() else None for k, v in metrics.items()}
    if raw["metadata"].get("protocol", {}).get("human_behavior", "sine") != "sine":
        velocity = raw["human_vel_z"]
        valid = np.arange(len(velocity))[:, None] < raw["lengths"]
        speed = np.abs(velocity[valid])
        summary.update(hand_speed_p95=float(np.percentile(speed, 95)), hand_speed_max=float(speed.max()))
    control = raw["policy_wall_s"].max(axis=1)  # batch time repeated only on active envs
    env_time = raw["env_wall_s"].max(axis=1)
    summary.update(episodes=len(raw["lengths"]), control_batch_mean_s=float(control.mean()),
                   control_batch_p95_s=float(np.percentile(control, 95)),
                   control_batch_deadline_miss_rate=float((control > raw["metadata"]["dt"]).mean()),
                   simulation_batch_mean_s=float(env_time.mean()),
                   rollout_wall_s=runtime["rollout_wall_s"],
                   preview_max_abs_error=runtime["preview_max_abs_error"],
                   benchmark=runtime["benchmark"], raw_bytes=(directory / "rollout.h5").stat().st_size)
    write_json(directory / "summary.json", summary)
    return summary


def bootstrap_mean(values: np.ndarray, samples=5000, seed=666) -> tuple[float | None, float | None, float | None]:
    v = np.asarray(values, np.float64)
    v = v[np.isfinite(v)]
    if not len(v):
        return None, None, None
    rng = np.random.default_rng(seed)
    means = np.concatenate([v[rng.integers(0, len(v), (min(250, samples-start), len(v)))].mean(axis=1)
                            for start in range(0, samples, 250)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)
