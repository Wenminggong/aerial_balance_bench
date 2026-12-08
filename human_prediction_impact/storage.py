"""Lossless, bounded-memory first-episode storage and run integrity helpers."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil

import h5py
import numpy as np

from .protocol import Condition, sha256
try:
    from ..utils.human_velocity_preview import FROZEN_METHODS, replay_frozen
except ImportError:
    from utils.human_velocity_preview import FROZEN_METHODS, replay_frozen

GIB = 1024**3
FIELDS = ("pb", "vb", "ab", "theta", "omega", "alpha", "drz", "vrz", "arz", "pg", "a_prev")
HUMAN_FIELDS = ("human_pos_z", "human_vel_z", "human_acc_z", "human_target_vel_z")
COMMAND_FIELDS = ("command_z", "executed_command_z", "velocity_response_input_z", "velocity_response_target_z")
PREDICTED_FIELDS = ("pb", "vb", "theta", "omega", "vrz")
PHYSICS_FAILURE = 32
POST_FIELDS = frozenset(("step_pb", "rewards", *HUMAN_FIELDS, *COMMAND_FIELDS))
REQUIRED_ARTIFACTS = {"rollout.h5", "summary.json", "episode_metrics.npz", "forecast.json", "resolved_run.yaml"}
PLANT_PAIR_FIELDS = ("delay_step", "velocity_response_tau_s", "velocity_response_gain", "velocity_response_bias", "pg")
PAIR_FIELDS = ("human_sine_velocity_amplitude", "human_sine_period_s", "human_sine_phase_rad", *PLANT_PAIR_FIELDS)
OU_FIELD = "human_ou_drift_vel_z"


def pairing_fields(mode: str) -> tuple[str, ...]:
    if mode == "sine":
        return PAIR_FIELDS
    return (*PLANT_PAIR_FIELDS, "human_behavior_type_id", "human_enabled", "human_behavior_wc", "human_behavior_wd",
            "human_ou_theta", "human_ou_sigma", "human_pos_k_base", "human_pos_deadzone", "human_pos_corr_tau",
            "human_pos_ref_z", "human_vel_max_acc", "human_angle_kp", "human_angle_ti", "human_angle_td",
            "human_angle_max_theta_change", "human_vel_kp", "human_vel_ti", "human_vel_td")


def json_value(value):
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(json_value(value), indent=2, ensure_ascii=False, allow_nan=False))
    os.replace(tmp, path)


def tree_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


class SpaceBudget:
    def __init__(self, root: Path, limit_bytes: int, reserve_bytes: int):
        self.root, self.limit, self.reserve = root, int(limit_bytes), int(reserve_bytes)

    def check(self, additional: int = 0) -> None:
        used = tree_bytes(self.root)
        free = shutil.disk_usage(self.root).free
        if used + additional > self.limit or free - additional < self.reserve:
            raise OSError(f"Storage budget reached: used={used/GIB:.3f} GiB, free={free/GIB:.3f} GiB, "
                          f"limit={self.limit/GIB:.3f} GiB, reserve={self.reserve/GIB:.3f} GiB. Data retained.")


def complete_artifacts(path: Path, identity: str) -> bool:
    marker = path / "complete.json"
    if not marker.exists() or (path / "failure.json").exists():
        return False
    try:
        data = json.loads(marker.read_text())
        return (data["identity"] == identity and REQUIRED_ARTIFACTS <= data["files"].keys()
                and all((path / f).is_file() and sha256(path / f) == digest
                        for f, digest in data["files"].items()))
    except (OSError, ValueError, KeyError):
        return False


def mark_complete(path: Path, identity: str) -> None:
    if (path / "failure.json").exists():
        raise ValueError(f"Failed rollout: {path / 'failure.json'}")
    files = {p.name: sha256(p) for p in sorted(path.iterdir()) if p.is_file() and p.name != "complete.json"}
    files.update({str(p.relative_to(path)): sha256(p) for p in sorted((path / "physics_failures").glob("*.json"))})
    for required in REQUIRED_ARTIFACTS:
        if required not in files:
            raise ValueError(f"Cannot complete run without {required}")
    write_json(path / "complete.json", {"identity": identity, "files": files})


def verify_pairing(first: Path, second: Path, mode: str = "sine", *,
                   centers: tuple[Condition, Condition] | None = None) -> None:
    """Compare first episodes; across grid cells compare offsets from their nominal plant."""
    with h5py.File(first / "rollout.h5") as a, h5py.File(second / "rollout.h5") as b:
        for name in ("observations", *pairing_fields(mode)):
            x, y = a[f"initial/{name}"][:], b[f"initial/{name}"][:]
            if x.shape != y.shape:
                raise ValueError(f"Pairing mismatch: {name} shape {x.shape} vs {y.shape}")
            if centers and name == "velocity_response_tau_s":
                x = x.astype(np.float64) - centers[0].tau_ms / 1000
                y = y.astype(np.float64) - centers[1].tau_ms / 1000
                same = np.isclose(x, y, atol=1e-7, rtol=0)
            elif centers and name == "delay_step":
                same = (x - centers[0].delay) == (y - centers[1].delay)
            else:
                same = x == y
            if not np.all(same):
                idx = np.argwhere(~same)[0, 0]
                raise ValueError(f"Pairing mismatch: {name} env={idx}: {first} vs {second}")
        if mode != "sine":
            left, right = (json.loads(file.attrs["metadata"]) for file in (a, b))
            if any(meta["protocol"]["human_behavior"] != mode for meta in (left, right)):
                raise ValueError("Pairing mismatch: human_behavior")
            for key in ("ou_seed", "ou_stream_version"):
                if left[key] != right[key]:
                    raise ValueError(f"Pairing mismatch: {key}")
            common = np.minimum(a["lengths"][:], b["lengths"][:])
            for start in range(0, int(common.max()), 120):
                end = min(start + 120, int(common.max()))
                valid = np.arange(start, end)[:, None] < common
                mismatch = (a[f"data/{OU_FIELD}"][start:end] != b[f"data/{OU_FIELD}"][start:end]) & valid
                if mismatch.any():
                    step, env = np.argwhere(mismatch)[0]
                    raise ValueError(f"Pairing mismatch: {OU_FIELD} env={env} step={start+step+1}: {first} vs {second}")


def sine_preview_parameters(method: str, initial: dict) -> dict:
    if method != "oracle_sine":
        return {}
    return {"amplitude": initial["human_sine_velocity_amplitude"], "period": initial["human_sine_period_s"],
            "phase": initial["human_sine_phase_rad"]}


class DiagnosticStats:
    """Componentwise finite moments; inactive episodes never contribute."""
    def __init__(self):
        self.fields = {}

    def update(self, name: str, value: np.ndarray, active: np.ndarray) -> None:
        v = np.asarray(value, dtype=np.float64)
        mask = np.isfinite(v) & active.reshape((-1,) + (1,) * (v.ndim - 1))
        if name not in self.fields:
            self.fields[name] = dict(count=np.zeros(v.shape, np.int64), mean=np.zeros_like(v),
                                     m2=np.zeros_like(v), minimum=np.full_like(v, np.inf),
                                     maximum=np.full_like(v, -np.inf))
        s = self.fields[name]
        s["count"] += mask
        delta = np.where(mask, v - s["mean"], 0)
        s["mean"] += delta / np.maximum(s["count"], 1)
        s["m2"] += np.where(mask, delta * (v - s["mean"]), 0)
        s["minimum"] = np.minimum(s["minimum"], np.where(mask, v, np.inf))
        s["maximum"] = np.maximum(s["maximum"], np.where(mask, v, -np.inf))

    def result(self) -> dict:
        return {k: {"count": v["count"], "mean": np.where(v["count"] > 0, v["mean"], np.nan),
                    "std": np.sqrt(np.maximum(v["m2"], 0) / np.maximum(v["count"], 1)),
                    "min": v["minimum"], "max": v["maximum"]} for k, v in self.fields.items()}


class CompactWriter:
    """Time-major datasets; invalid rows after each first done are zero-filled."""
    def __init__(self, directory: Path, initial: dict, metadata: dict, *, chunk_steps=120, budget=None):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / "rollout.partial.h5"
        self.file = h5py.File(self.path, "x")
        self.file.attrs["schema_version"] = 1
        self.file.attrs["metadata"] = json.dumps(json_value(metadata))
        self.file.attrs["observation_fields"] = json.dumps(FIELDS)
        for key, v in initial.items():
            self.file.create_dataset("initial/" + key, data=np.asarray(v))
        self.n = len(initial["observations"])
        self.active = np.ones(self.n, bool)
        self.lengths = np.zeros(self.n, np.int32)
        self.terminal = np.zeros((self.n, 11), np.float32)
        self.chunk_steps, self.budget = chunk_steps, budget
        self.buffer = {}
        self.rows = 0
        self.pending = 0
        self.stats = DiagnosticStats()
        self.snapshots = []
        self.snapshot_counts = np.zeros(self.n, np.int32)
        self.keys = None

    def append(self, values: dict, terminal_observation: np.ndarray, diagnostics: dict | None = None) -> np.ndarray:
        if self.keys is None:
            self.keys = set(values)
        if set(values) != self.keys:
            raise ValueError("Raw field schema changed during rollout")
        if not self.active.any():
            raise ValueError("All first episodes have already ended")
        term, trunc = values["terminated"], values["truncated"]
        ended = self.active & (term | trunc)
        fault = (values.get("termination_reason", np.zeros_like(term, dtype=np.uint8)) & PHYSICS_FAILURE) != 0
        if np.any(self.active & fault & (~term | trunc)):
            raise ValueError("A physics failure must terminate its episode")
        valid_post = self.active & ~fault
        if terminal_observation.shape != (self.n, 11):
            raise ValueError("Missing pre-autoreset observation")
        if not np.isfinite(terminal_observation[valid_post]).all():
            raise ValueError("Non-finite transition observation")
        for key, v in values.items():
            v = np.array(v, copy=True)
            if v.shape[0] != self.n:
                raise ValueError(f"Invalid environment axis for {key}")
            checked = valid_post if key in POST_FIELDS else self.active
            if np.issubdtype(v.dtype, np.floating) and not np.isfinite(v[checked]).all():
                raise ValueError(f"Non-finite raw data: {key}")
            if key in POST_FIELDS:
                v[fault] = np.nan
            v[~self.active] = 0
            self.buffer.setdefault(key, []).append(v)
        diagnostics = diagnostics or {}
        for key, v in diagnostics.items():
            self.stats.update(key, v, self.active)
        anomaly = np.zeros(self.n, bool)
        for key in ("solver_fallback", "arj_fallback", "arj_covariance_repaired"):
            if key in values:
                anomaly |= values[key].astype(bool)
        if "solver_status" in values:
            anomaly |= values["solver_status"] != 0
        for i in np.flatnonzero(anomaly & self.active & (self.snapshot_counts < 10)):
            self.snapshots.append({"env": int(i), "step": self.rows + self.pending,
                                   "diagnostics": {k: v[i].copy() for k, v in diagnostics.items()}})
            self.snapshot_counts[i] += 1
        self.terminal[ended] = terminal_observation[ended]
        self.terminal[ended & fault] = np.nan
        self.lengths += self.active
        self.active[ended] = False
        self.pending += 1
        if self.pending >= self.chunk_steps:
            self.flush()
        return ended

    def flush(self) -> None:
        if not self.pending:
            return
        if self.budget:
            # Conservative uncompressed next-write bound, including HDF5 overhead.
            self.budget.check(sum(v.nbytes for seq in self.buffer.values() for v in seq) + 1024**2)
        for key, seq in self.buffer.items():
            arr = np.stack(seq)
            name = "data/" + key
            if name not in self.file:
                self.file.create_dataset(name, shape=(0, *arr.shape[1:]), maxshape=(None, *arr.shape[1:]),
                                         dtype=arr.dtype, chunks=(self.chunk_steps, min(self.n, 32), *arr.shape[2:]),
                                         compression="gzip", compression_opts=4, shuffle=True)
            ds = self.file[name]
            ds.resize(self.rows + self.pending, axis=0)
            ds[self.rows:self.rows+self.pending] = arr
        self.rows += self.pending
        self.pending = 0
        self.buffer.clear()
        self.file.attrs["committed_rows"] = self.rows
        self.file.flush()

    def close(self, complete=False) -> None:
        try:
            self.flush()
            self.file.create_dataset("lengths", data=self.lengths)
            self.file.create_dataset("terminal_observations", data=self.terminal)
            self.file.attrs["complete"] = bool(complete and not self.active.any())
            write_json(self.directory / "diagnostics.json", {"statistics": self.stats.result(), "snapshots": self.snapshots})
        finally:
            self.file.close()
        if complete:
            if self.active.any():
                raise ValueError("Cannot finish: first episodes still active")
            os.replace(self.path, self.directory / "rollout.h5")


def reconstruct_preview(method: str, measurement: np.ndarray, offsets: np.ndarray,
                        *, arj_state=None, amplitude=None, period=None, phase=None, time_s=None,
                        lambda_j=1.0, frozen_model=None, frozen_state=None) -> np.ndarray:
    """CPU reconstruction, float64 arithmetic then float32 just like execution."""
    offsets = np.asarray(offsets, dtype=np.float64)
    base = np.asarray(measurement)
    if method in FROZEN_METHODS:
        if frozen_model is None or frozen_state is None:
            raise ValueError("Frozen preview requires model and compact state")
        indices = np.rint(offsets / frozen_model["step_dt"]).astype(int)
        if (indices.ndim != 1 or not indices.size or np.any(indices < 0)
                or not np.allclose(indices * frozen_model["step_dt"], offsets, rtol=0, atol=1e-7)):
            raise ValueError("Frozen preview requires control-step offsets")
        samples = list(replay_frozen(method, base, frozen_state, frozen_model, int(indices.max())))
        return np.stack([samples[i] for i in indices], axis=-1)
    if method == "reactive":
        return np.zeros((*base.shape, len(offsets)), np.float32)
    if method == "measured_velocity":
        return np.broadcast_to(base[..., None], (*base.shape, len(offsets))).astype(np.float32)
    if method == "oracle_sine":
        t = np.asarray(time_s, np.float64)[..., None] + offsets
        return (np.asarray(amplitude, np.float64)[..., None] * np.sin(
            2 * np.pi * t / np.asarray(period, np.float64)[..., None]
            + np.asarray(phase, np.float64)[..., None])).astype(np.float32)
    if method != "augment_random_jerk" or arj_state is None:
        raise ValueError(f"Unsupported preview source {method}")
    z = lambda_j * offsets
    small = np.abs(z) < 1e-3
    safe = np.where(small, 1, z)
    coefficient = np.where(small, .5-z/6+z*z/24-z**3/120+z**4/720, (safe+np.expm1(-safe))/safe**2)
    x = np.asarray(arj_state, np.float64)
    return (x[..., 0, None] + x[..., 1, None]*offsets
            + x[..., 2, None]*offsets**2*coefficient).astype(np.float32)


def load_raw(path: Path) -> dict:
    """Read compact data or retain the original keys of historical NPZ logs."""
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as f:
            return {k: f[k].copy() for k in f.files}
    with h5py.File(path) as f:
        if not f.attrs.get("complete", False):
            raise ValueError("Incomplete HDF5 run")
        return {"metadata": json.loads(f.attrs["metadata"]),
                "initial": {k: v[:] for k, v in f["initial"].items()},
                "lengths": f["lengths"][:], "terminal_observations": f["terminal_observations"][:],
                **{k: v[:] for k, v in f["data"].items()}}
