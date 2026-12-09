"""Terminal-safe first-episode indexing and full-field archive checks."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from offline_sbi_with_flow_matching.protocol import dump_json
from refine_offline_human_intent_estimation.data.core import sha256
from .protocol import DT, OBS, npz_schema

EXTRA = ("human_feedback_ramped_z", "human_feedback_delayed_z", "human_feedback_filtered_z",
         "vb", "theta", "termination_theta", "termination_ball", "termination_task")
FILES = ("rollout.npz", "input_config.yaml", "resolved_config.yaml", "resolved_run.yaml",
         "summary.csv", "hover_episodes.csv", "hover_summary.yaml", "episodes.csv")


class FieldWriter:
    """Stream fields into NPY arrays and compress one field at a time on publication."""
    def __init__(self, scratch: Path, steps: int):
        self.scratch = scratch
        self.steps = steps
        self.arrays = {}

    def put(self, k, name, value):
        array = np.asarray(value)
        if k == 0:
            self.arrays[name] = np.lib.format.open_memmap(
                self.scratch / (name + ".npy"), mode="w+", dtype=array.dtype,
                shape=(self.steps, *array.shape))
        self.arrays[name][k] = array

    def save(self, out: Path):
        np.savez_compressed(out / "rollout.npz", **self.arrays, observation_fields=np.asarray(OBS))


def first_lengths(ids, term, timeout):
    if term.dtype != bool or timeout.dtype != bool or ids.dtype.kind not in "iu":
        raise ValueError("Invalid episode flag dtypes")
    done = term | timeout
    if (ids.shape != done.shape or np.any(ids[0] != 0) or not done.any(axis=0).all()
            or not np.array_equal(ids[1:], ids[:-1] + done[:-1])):
        raise ValueError("Invalid first terminal or autoreset boundary")
    return done.argmax(axis=0) + 1


def check_schema(path: Path, expected: dict, nt: int, n: int):
    schema = npz_schema(path)
    for key, spec in expected.items():
        shape = list(spec["shape"])
        if key != "observation_fields":
            shape[0] = nt
            if len(shape) >= 2:
                shape[1] = n
        if schema.get(key) != {"shape": shape, "dtype": spec["dtype"]}:
            raise ValueError(f"{key} expected {shape} {spec['dtype']}, got {schema.get(key)}")
    for name in EXTRA:
        if schema.get("step_" + name, {}).get("shape") != [nt, n]:
            raise ValueError(f"Missing terminal-safe {name}")


def episode_index(raw, rows, nt: int) -> pd.DataFrame:
    obs = raw["observations"]
    ids, term, trunc = (raw[k] for k in ("episode_id", "terminated", "truncated"))
    lengths = first_lengths(ids, term, trunc)
    if obs.shape != (nt, len(rows), 11) or not np.isfinite(obs).all():
        raise ValueError("Invalid observations")
    if not np.allclose(obs[0, :, 9], rows.goal_m, atol=1e-7, rtol=0):
        raise ValueError("Initial target differs from manifest")
    if not np.allclose(obs[0, :, 0], rows.initial_pb_m, atol=1e-4, rtol=0):
        raise ValueError("Initial ball position differs from manifest")
    goal = raw["step_pg"]
    if (not np.array_equal(goal, obs[:, :, 9]) or not np.allclose(goal[ids == 0],
            np.broadcast_to(rows.goal_m.to_numpy(), ids.shape)[ids == 0], atol=1e-7, rtol=0)):
        raise ValueError("Goal changed inside a formal episode")
    ball = raw["step_pb"]
    hand = raw["step_human_vel_z"]
    valid_next = ids[1:] == ids[:-1]
    if not np.allclose(obs[1:, :, 0][valid_next], ball[:-1][valid_next], rtol=0, atol=1e-6):
        raise ValueError("Pre/post ball measurements misaligned")
    for k in ("actions", "step_human_target_vel_z", "step_human_vel_z", "step_pb", "step_vb", "step_theta",
              "step_human_feedback_ramped_z", "step_human_feedback_delayed_z", "step_human_feedback_filtered_z"):
        if not np.isfinite(raw[k]).all():
            raise ValueError(f"Nonfinite {k}")
    if np.max(np.abs(raw["actions"])) > .5*DT+1e-6 or np.max(np.abs(raw["policy_command_velocity"])) > .10+1e-6:
        raise ValueError("Random hover command limits exceeded")
    if not np.all(raw["step_human_behavior_type_id"] == 3):
        raise ValueError("Human controller ID mismatch")
    i = np.arange(len(rows))
    last = lengths - 1
    flags = {key: raw["step_termination_"+key] for key in ("theta", "ball", "task")}
    if not np.array_equal(term, flags["theta"] | flags["ball"] | flags["task"]):
        raise ValueError("Physical termination flags disagree")
    index = rows.copy().reset_index(drop=True)
    index["actual_goal_m"], index["actual_initial_pb_m"] = obs[0, :, 9], obs[0, :, 0]
    index["episode_id"], index["start_step"], index["stop_step_exclusive"] = 0, 0, lengths
    index["length_steps"], index["duration_s"] = lengths, lengths * DT
    index["terminated"], index["truncated"] = term[last, i], trunc[last, i]
    for key, flags_array in flags.items():
        index["termination_"+key] = flags_array[last, i]
    index["ending"] = np.where(index.terminated, "terminated", "timeout")
    index["late_bias_m"], index["late_mae_m"] = np.nan, np.nan
    if nt >= 1800:
        full = lengths == 1800
        err = ball[1200:1800, full] - goal[1200:1800, full]
        index.loc[full, "late_bias_m"] = err.mean(axis=0, dtype="float64")
        index.loc[full, "late_mae_m"] = np.abs(err).mean(axis=0, dtype="float64")
    # Action summaries use complete early windows only; onset is right-censored.
    early = min(300, nt)
    h = hand[5:early]
    full = lengths >= early
    index["early_hand_rms_m_s"], index["early_reversals"] = np.nan, np.nan
    index["onset_s"], index["onset_censored"] = np.nan, False
    if len(h) >= 6:
        index.loc[full, "early_hand_rms_m_s"] = np.sqrt(np.mean(h[:, full]**2, axis=0))
        for col in np.flatnonzero(full):
            sig = h[:, col]
            directed = np.sign(sig[np.abs(sig) >= .01])
            index.loc[col, "early_reversals"] = np.count_nonzero(np.diff(directed))
            wins = np.convolve((np.abs(sig) > .02).astype(int), np.ones(6, int), mode="valid")
            hits = np.flatnonzero(wins == 6)
            index.loc[col, "onset_s"] = (6+hits[0])*DT if len(hits) else early*DT
            index.loc[col, "onset_censored"] = not len(hits)
    return index


def seal(out: Path, manifest: dict, **metadata):
    dump_json(out / "complete.json", {**metadata, "signature": manifest["signature"],
              "files": {f: sha256(out / f) for f in FILES}})


def verified(path: Path, manifest: dict):
    m = json.loads((path / "complete.json").read_text())
    if (m["signature"] != manifest["signature"] or set(m["files"]) != set(FILES)
            or any(sha256(path/f) != m["files"][f] for f in FILES)):
        raise ValueError(f"Incomplete or altered collection: {path}")
    return m
