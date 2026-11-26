"""Read-only, causal adapter for C++ zero-action real-world recordings."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .core import Episode, sha256

OBSERVABLE_FIELDS = ("obs_pb", "obs_vb", "obs_theta", "human_vel_z")
REQUIRED_FIELDS = ("t_trial", *OBSERVABLE_FIELDS, "obs_pg", "human_estimate_valid",
                   "human_measurement_age_s")
ALIGNMENT = (
    "Native rows, no resampling/interpolation: row k-1 pb/vb/theta -> row k human_vel_z; "
    "current/window use row k pb. Frozen estimators use nominal 1/60 s dt; metrics use actual "
    "sample_time_s=t_trial[k]-t_trial[0]. First row initializes history; no extrapolated endpoint."
)


def validate_timestamps(timestamps: np.ndarray, dt: float, max_gap: float, max_deviation: float) -> np.ndarray:
    """Audit the fixed-period approximation without modifying native observations."""
    t = np.asarray(timestamps, dtype=np.float64)
    if (t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or t[0] < 0
            or np.any(np.diff(t) <= 0)):
        raise ValueError("t_trial must be finite, nonnegative, strictly increasing, with >=2 rows")
    if not np.isfinite(dt) or dt <= 0 or not np.isfinite(max_gap) or max_gap < dt:
        raise ValueError("Require finite 0 < dt <= max_gap")
    if np.max(np.diff(t)) > max_gap:
        raise ValueError("Recording contains an excessive timestamp gap; no silent filtering")
    if not np.isfinite(max_deviation) or not 0 < max_deviation < dt:
        raise ValueError("Require 0 < max timestamp deviation < dt")
    relative = t-t[0]
    if np.max(np.abs(relative-np.arange(len(t))*dt)) > max_deviation:
        raise ValueError("Timestamp drift exceeds the configured fixed-period approximation tolerance")
    return relative


def load_real_dataset(directory: Path, *, sample_rate: float = 60., max_gap: float = .1,
                      max_deviation: float = .005, goal_bounds=(0., .7)
                      ) -> tuple[list[Episode], dict, list[dict]]:
    """Each samples.npz is an independent trial; goal labels stay outside model inputs."""
    if not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    files = sorted(directory.rglob("samples.npz"))
    if not files:
        raise ValueError(f"No samples.npz in {directory}")
    episodes, trials, alignment = [], [], []
    dt = 1. / sample_rate
    for trial_id, path in enumerate(files):
        meta_path = path.with_name("metadata.json")
        meta = json.loads(meta_path.read_text())
        with np.load(path, allow_pickle=False) as source:
            missing = set(REQUIRED_FIELDS) - set(source.files)
            if missing:
                raise ValueError(f"{path}: missing {sorted(missing)}")
            arrays = {k: np.asarray(source[k], dtype=np.float64) for k in REQUIRED_FIELDS}
        t = arrays["t_trial"]
        for key, value in arrays.items():
            if value.ndim != 1 or value.shape != t.shape or not np.isfinite(value).all():
                raise ValueError(f"{path}: invalid shape or nonfinite {key}")
        if meta["num_samples"] != len(t):
            raise ValueError(f"{path}: sample count mismatch")
        if not np.all(arrays["human_estimate_valid"] == 1):
            raise ValueError(f"{path}: invalid online human estimate; no silent removal")
        if meta["coordinate_convention"]["internal_vertical"] != "up-positive":
            raise ValueError(f"{path}: unsupported vertical convention")
        if meta["coordinate_convention"]["beam_theta"] != "negative Vicon pitch":
            raise ValueError(f"{path}: unsupported beam angle convention")
        if meta["human_motion"]["estimator"] != "position_velocity_kalman":
            raise ValueError(f"{path}: unsupported human velocity source")
        if not np.isclose(meta["parameters"]["deployment.control_rate_hz"], sample_rate):
            raise ValueError(f"{path}: nominal control rate mismatch")
        age = arrays["human_measurement_age_s"]
        if np.any(age < 0) or np.any(age > meta["parameters"]["human_motion.max_measurement_age_s"]):
            raise ValueError(f"{path}: stale or negative human measurement age")
        goal = float(arrays["obs_pg"][0])
        if (meta["reference"]["type"] != "constant"
                or not goal_bounds[0] <= goal <= goal_bounds[1]
                or not np.allclose(arrays["obs_pg"], goal, rtol=0, atol=1e-7)
                or not np.isclose(meta["reference"]["goal"], goal, rtol=0, atol=1e-7)):
            raise ValueError(f"{path}: inconsistent or nonconstant goal")
        relative = validate_timestamps(t, dt, max_gap, max_deviation)
        observed = np.column_stack([arrays[k] for k in OBSERVABLE_FIELDS])
        values = np.column_stack((observed[:-1, :3], observed[1:, 0], observed[1:, 3]))
        ending = str(meta["end_reason"])
        episodes.append(Episode(trial_id, 0, values, goal, dt, ending))
        alignment.append({
            "sample_time_s": relative[1:], "pre_source_index": np.arange(len(t)-1),
            "post_source_index": np.arange(1, len(t)), "pre_source_t_trial": t[:-1],
            "post_source_t_trial": t[1:],
        })
        trials.append({
            "env_id": trial_id, "episode_id": 0, "trial_path": str(path.parent.relative_to(directory)),
            "goal_m": goal, "ending": ending, "raw_samples": len(t), "evaluation_steps": len(values),
            "t_trial_first": float(t[0]), "t_trial_last": float(t[-1]),
            "evaluation_duration_s": float(relative[-1]), "nominal_evaluation_duration_s": len(values)*dt,
            "nominal_duration_s": meta["reference"]["tracking_duration_s"],
            "dt_median_s": float(np.median(np.diff(t))), "dt_min_s": float(np.min(np.diff(t))),
            "dt_max_s": float(np.max(np.diff(t))),
            "max_timestamp_deviation_s": float(np.max(np.abs(relative-np.arange(len(t))*dt))),
            "raw_rows_not_selected": 0,
            "initial_ball_position_m": float(observed[0, 0]),
            "human_measurement_age_max_s": float(age.max()),
            "sha256": {p.name: sha256(p) for p in (path, meta_path)},
        })
    audit = {"directory": str(directory), "episodes": len(episodes), "dt": dt,
             "alignment": ALIGNMENT, "observable_fields": list(OBSERVABLE_FIELDS),
             "label_field": "obs_pg", "velocity_source": "recorded online position_velocity_kalman",
             "endings": {e: sum(x.ending == e for x in episodes) for e in sorted({x.ending for x in episodes})},
             "trials": trials}
    return episodes, audit, alignment


def alignment_payload(alignment: list[dict], total_steps: int) -> dict:
    """Pad timing provenance using NaN/-1, matching prediction batch layout."""
    result = {}
    for key in alignment[0]:
        integer = key.endswith("index")
        values = np.full((total_steps, len(alignment)), -1 if integer else np.nan,
                         dtype=np.int64 if integer else np.float64)
        for i, item in enumerate(alignment):
            values[:len(item[key]), i] = item[key]
        result[key] = values
    return result
