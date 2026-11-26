"""Read-only rollout adapter; labels never occur in ObservableStep."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib

import numpy as np
import yaml


@dataclass(frozen=True)
class ObservableStep:
    pb: np.ndarray
    vb: np.ndarray
    theta: np.ndarray
    pb_after: np.ndarray
    human_velocity: np.ndarray
    active: np.ndarray


@dataclass
class Episode:
    env_id: int
    episode_id: int
    values: np.ndarray  # time x [pb_before, vb_before, theta_before, pb_after, human_velocity_after]
    goal: float
    dt: float
    ending: str


@dataclass
class Batch:
    values: np.ndarray
    active: np.ndarray
    episodes: list[Episode]
    dt: float

    def step(self, k: int) -> ObservableStep:
        a = self.values[k]
        return ObservableStep(*(a[:, i] for i in range(5)), self.active[k])


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_dataset(directory: Path) -> tuple[list[Episode], dict]:
    """Keep terminal measurements; reject missing boundaries and changing goals."""
    meta = yaml.safe_load((directory / "resolved_run.yaml").read_text())
    dt = float(meta["step_dt"])
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("step_dt must be finite and positive")
    with np.load(directory / "rollout.npz", allow_pickle=False) as data:
        fields = data["observation_fields"].tolist()
        if len(fields) != len(set(fields)):
            raise ValueError("Duplicate observation fields")
        indices = [fields.index(key) for key in ("pb", "vb", "theta", "pg")]
        obs = data["observations"]
        if obs.ndim != 3 or obs.shape[2] != len(fields) or min(obs.shape[:2]) < 1:
            raise ValueError("Invalid observations shape")
        shape = obs.shape[:2]
        arrays = {key: data[key] for key in (
            "step_pb", "step_pg", "step_human_vel_z", "episode_id", "terminated", "truncated"
        )}
        for key, value in arrays.items():
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid {key} shape or values")
        if arrays["episode_id"].dtype.kind not in "iu" or np.any(arrays["episode_id"] < 0):
            raise ValueError("episode_id must contain nonnegative integers")
        for key in ("terminated", "truncated"):
            if arrays[key].dtype.kind != "b":
                raise ValueError(f"{key} must be boolean")
        observed = obs[:, :, indices[:3]]
        goals = obs[:, :, indices[3]]
        if not np.isfinite(observed).all() or not np.isfinite(goals).all():
            raise ValueError("Nonfinite observable or goal")
        if not np.allclose(goals, arrays["step_pg"], rtol=0, atol=1e-7):
            raise ValueError("Goal changed within a step; only constant goals are supported")
        values = np.concatenate((observed, arrays["step_pb"][..., None],
                                 arrays["step_human_vel_z"][..., None]), axis=2).astype(np.float64)
        ids, terminated, truncated = (arrays[k] for k in ("episode_id", "terminated", "truncated"))
        done = terminated | truncated
        if shape[0] > 1 and not np.array_equal(ids[1:] != ids[:-1], done[:-1]):
            raise ValueError("Episode IDs and terminal boundaries disagree")
        episodes = []
        for env_id in range(shape[1]):
            edges = np.r_[0, np.flatnonzero(done[:-1, env_id]) + 1, shape[0]]
            seen = set()
            for start, stop in zip(edges[:-1], edges[1:]):
                episode_id = int(ids[start, env_id])
                if episode_id in seen:
                    raise ValueError("Repeated episode ID in an environment")
                seen.add(episode_id)
                goal = float(goals[start, env_id])
                if not np.allclose(goals[start:stop, env_id], goal, rtol=0, atol=1e-7):
                    raise ValueError("Target must be constant within each episode")
                ending = ("terminated" if terminated[stop-1, env_id] else
                          "timeout" if truncated[stop-1, env_id] else "unfinished")
                episodes.append(Episode(env_id, episode_id, values[start:stop, env_id], goal, dt, ending))
    audit = {
        "directory": str(directory), "step_dt": dt, "num_envs": shape[1],
        "episodes": len(episodes), "length_steps_min": min(len(e.values) for e in episodes),
        "length_steps_max": max(len(e.values) for e in episodes),
        "endings": {key: sum(e.ending == key for e in episodes)
                    for key in ("timeout", "terminated", "unfinished")},
        "goal_min": min(e.goal for e in episodes), "goal_max": max(e.goal for e in episodes),
        "files": {name: sha256(directory / name) for name in
                  ("rollout.npz", "input_config.yaml", "resolved_config.yaml", "resolved_run.yaml")
                  if (directory / name).exists()},
    }
    return episodes, audit


def make_batch(episodes: list[Episode], seconds: float | None = None) -> Batch:
    if not episodes or any(e.dt != episodes[0].dt for e in episodes):
        raise ValueError("A nonempty batch must have a shared step_dt")
    dt = episodes[0].dt
    lengths = [len(e.values) for e in episodes]
    if seconds is not None:
        lengths = [min(n, int(np.floor(seconds / dt + 1e-9))) for n in lengths]
    if min(lengths) < 1:
        raise ValueError("Empty episode or time window")
    values = np.zeros((max(lengths), len(episodes), 5), dtype=np.float64)
    active = np.zeros(values.shape[:2], dtype=bool)
    for i, (episode, n) in enumerate(zip(episodes, lengths)):
        values[:n, i] = episode.values[:n]
        active[:n, i] = True
    return Batch(values, active, episodes, dt)


def split_ids(num_envs: int, seed: int, fraction: float) -> dict[str, list[int]]:
    n = int(num_envs * fraction)
    if not 0 < n < num_envs:
        raise ValueError("Both calibration and test partitions must be nonempty")
    ids = np.random.default_rng(seed).permutation(num_envs)
    return {"calibration": sorted(ids[:n].tolist()), "test": sorted(ids[n:].tolist())}


def select(episodes: list[Episode], ids: list[int]) -> list[Episode]:
    wanted = set(ids)
    return [e for e in episodes if e.env_id in wanted]
