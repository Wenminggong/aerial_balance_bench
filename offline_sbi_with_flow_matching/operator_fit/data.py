"""Real-trial inputs, fixed participant splits and provenance."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json

import numpy as np

from refine_offline_human_intent_estimation.data.real import load_real_dataset
from ..behavior_gap import height_velocity
from ..protocol import REAL_GROUPS, REPO

GOALS = (0.25, 0.35, 0.45)
REPEATS = dict(zip(REAL_GROUPS, (4, 3)))
SOURCES = ("logged", "position_difference")
DATA = REPO / "logs/real_world/acados_nmpc_cpp/human_collaboration"


@dataclass(frozen=True)
class Record:
    group: str
    trial: int
    repeat: int
    goal: float
    initial_pb: float
    states: np.ndarray
    height: np.ndarray
    time: np.ndarray
    init_time: float
    initial: np.ndarray
    velocity: np.ndarray


def fingerprint(payload: object) -> str:
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def load_operator(group: str) -> tuple[list[Record], dict]:
    directory = DATA / group
    episodes, audit, timing = load_real_dataset(directory)
    records = []
    for ep, info, clock in zip(episodes, audit["trials"], timing):
        path = directory / info["trial_path"]
        meta = json.loads((path / "metadata.json").read_text())
        if (meta["control_mode"], meta["controller_type"]) != ("position_hold", "zero_action"):
            raise ValueError(f"Unexpected robot policy in {path}")
        time = np.r_[0.0, clock["sample_time_s"]]
        with np.load(path / "samples.npz", allow_pickle=False) as raw:
            height = raw["human_pos_z"].astype(float)
            logged = raw["human_vel_z"].astype(float)
        if height.shape != time.shape or not np.isfinite(height).all():
            raise ValueError(f"Invalid hand position in {path}")
        velocity = np.column_stack((logged, height_velocity(height, time)))
        if not np.isfinite(velocity[6:]).all() or not np.allclose(logged[1:], ep.values[:, 4]):
            raise ValueError(f"Invalid hand velocity alignment in {path}")
        rep = int(meta["trial_index"])
        info["repeat"] = rep
        goal = round(ep.goal, 6)
        records.append(
            Record(
                group,
                ep.env_id,
                rep,
                goal,
                float(ep.values[0, 0]),
                ep.values[6:, :3],
                height[6:-1] - height[6],
                time[7:],
                float(time[6]),
                velocity[6],
                velocity[7:],
            )
        )
    expected = Counter((goal, r) for goal in GOALS for r in range(1, REPEATS[group] + 1))
    if Counter((r.goal, r.repeat) for r in records) != expected:
        raise ValueError(f"Missing or duplicate goal/repetition in {group}")
    return records, audit


def operator_goals(records: list[Record]) -> np.ndarray:
    if len({r.group for r in records}) != 1:
        raise ValueError("A fit must contain exactly one operator")
    return np.array([r.goal for r in records])


def splits(records: list[Record]) -> dict[str, dict]:
    operator_goals(records)
    return {
        f"fold_{rep}": {
            "train": [i for i, r in enumerate(records) if r.repeat != rep],
            "test": [i for i, r in enumerate(records) if r.repeat == rep],
        }
        for rep in sorted({r.repeat for r in records})
    }


def goal_weights(goals: np.ndarray) -> np.ndarray:
    keys, inverse, counts = np.unique(goals, return_inverse=True, return_counts=True)
    if not np.array_equal(keys, GOALS):
        raise ValueError("A training or scoring split lost a goal")
    return 1.0 / (len(keys) * counts[inverse])
