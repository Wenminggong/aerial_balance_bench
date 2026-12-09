"""Audit and pin the three paired _03 rollouts; load real trials only for formal replay."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from refine_offline_human_intent_estimation.data.core import load_dataset, sha256
from refine_offline_human_intent_estimation.data.real import load_real_dataset

from .protocol import (DT, FEATURES, GROUPS, N_ENVS, N_STEPS, REAL_GROUPS, REPO,
                       SPLIT_SEED, dump_json, publish_directory)


@dataclass(frozen=True)
class Trial:
    domain: str
    group: str
    trial_id: int
    values: np.ndarray
    times: np.ndarray
    goal: float


def split_ids(goals: np.ndarray, seed: int) -> dict[str, list[int]]:
    """Sort by continuous goal, randomize 8/1/1 assignments within each block of ten."""
    blocks = np.argsort(goals, kind="stable").reshape(-1, 10)
    rng = np.random.default_rng(seed)
    assignments = np.stack([rng.permutation(block) for block in blocks])
    return {name: np.sort(part.ravel()).tolist() for name, part in (
        ("train", assignments[:, :8]), ("validation", assignments[:, 8]), ("test", assignments[:, 9]))}


def train_scaler(features: np.ndarray, ids: list[int]) -> dict:
    sums = np.zeros(len(FEATURES), dtype=np.float64)
    squares = np.zeros_like(sums)
    n = 0
    for group in features:
        for start in range(0, len(ids), 64):
            block = group[ids[start:start + 64]].reshape(-1, len(FEATURES)).astype(np.float64)
            sums += block.sum(axis=0)
            squares += np.square(block).sum(axis=0)
            n += len(block)
    mean = sums / n
    std = np.sqrt(np.maximum(squares / n - mean ** 2, 1e-12))
    return {"mean": mean.tolist(), "std": std.tolist(), "training_frames": n}


def _source(group: str) -> Path:
    return REPO / "logs/human_behavior" / f"{group}_cooperative_human_random_target_03"


def _fingerprint(audit: dict) -> str:
    content = {k: v for k, v in audit.items() if k != "fingerprint"}
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def _cache_rollout(group: str, destination: np.ndarray) -> tuple[np.ndarray, dict]:
    source = _source(group)
    episodes, audit = load_dataset(source)
    if (audit["num_envs"] != N_ENVS or len(episodes) != N_ENVS
            or not np.isclose(audit["step_dt"], DT)
            or audit["endings"]["timeout"] != N_ENVS):
        raise ValueError(f"{source}: expected {N_ENVS} complete 30 s _03 episodes")
    goals = np.empty(N_ENVS, dtype=np.float32)
    for i, episode in enumerate(episodes):
        if (episode.env_id != i or episode.episode_id != 0
                or episode.values.shape != (N_STEPS, len(FEATURES))):
            raise ValueError(f"{source}: unexpected episode boundary or shape at {i}")
        destination[i] = episode.values
        goals[i] = episode.goal
    if goals.min() < 0.10 - 1e-6 or goals.max() > 0.60 + 1e-6:
        raise ValueError(f"{source}: unexpected goal sampling bounds")
    with (source / "hover_episodes.csv").open() as stream:
        diagnostics = list(csv.DictReader(stream))
    if (sorted(int(r["env_id"]) for r in diagnostics) != list(range(N_ENVS))
            or any(int(r["episode_id"]) != 0 or int(r["length_steps"]) != N_STEPS
                   or r["end_status"] != "time_limit" for r in diagnostics)):
        raise ValueError(f"{source}: diagnostic CSV disagrees with the rollout")
    passed = sum(r["diagnostic_pass"].lower() == "true" for r in diagnostics)
    summary = yaml.safe_load((source / "hover_summary.yaml").read_text())
    expected = {"recorded_episodes": N_ENVS, "complete_episodes": N_ENVS,
                "early_terminated_episodes": 0, "unfinished_episodes": 0,
                "diagnostic_pass_episodes": passed}
    if any(summary[key] != value for key, value in expected.items()):
        raise ValueError(f"{source}: hover_summary disagrees with the rollout/CSV")
    for name in ("hover_episodes.csv", "hover_summary.yaml"):
        audit["files"][name] = sha256(source / name)
    audit["directory"] = str(source.relative_to(REPO))
    audit["hover_diagnostics"] = expected
    return goals, audit


def prepare(run: Path) -> dict:
    target = run / "prepared"
    if target.exists():
        return Prepared.open(run).audit
    with publish_directory(target) as work:
        features = np.lib.format.open_memmap(work / "features.npy", mode="w+", dtype=np.float32,
                                             shape=(len(GROUPS), N_ENVS, N_STEPS, len(FEATURES)))
        audits = {}
        goals = None
        for j, group in enumerate(GROUPS):
            current, audits[group] = _cache_rollout(group, features[j])
            if j == 0:
                goals = current
            elif (not np.array_equal(goals, current)
                  or not np.array_equal(features[0, :, 0, 0], features[j, :, 0, 0])):
                raise ValueError(f"{group}: initial goals/positions differ between paired IDs")
        features.flush()
        ids = split_ids(goals, SPLIT_SEED)
        dump_json(work / "splits.json", ids)
        np.save(work / "goals.npy", goals, allow_pickle=False)
        initial = features[0, :, 0, 0]
        counts = {}
        for part, selected in ids.items():
            counts[part] = {
                "ids": len(selected), "episodes": len(GROUPS) * len(selected),
                "goal_hist_0p1_to_0p6": np.histogram(goals[selected], bins=10, range=(0.1, 0.6))[0].tolist(),
                "initial_pb_hist_0p05_to_0p65": np.histogram(initial[selected], bins=10, range=(0.05, 0.65))[0].tolist(),
                "goal_minmax_m": [float(goals[selected].min()), float(goals[selected].max())],
                "initial_pb_minmax_m": [float(initial[selected].min()), float(initial[selected].max())]}
        audit = {"schema": 1, "groups": audits, "features": list(FEATURES), "seed": SPLIT_SEED,
                 "dt": DT, "shape": list(features.shape), "partitions": counts,
                 "initial_conditions_paired": True, "normalizer": train_scaler(features, ids["train"]),
                 "cache_sha256": {name: sha256(work / name) for name in
                                  ("features.npy", "goals.npy", "splits.json")}}
        del features
        audit["fingerprint"] = _fingerprint(audit)
        dump_json(work / "audit.json", audit)
    return audit


@dataclass
class Prepared:
    features: np.ndarray
    goals: np.ndarray
    ids: dict[str, list[int]]
    audit: dict

    groups = GROUPS

    @property
    def paired_env_count(self) -> int | None:
        """The _03 recordings share an environment/goal axis across strengths."""
        return len(self.goals)

    def read_batch(self, keys: np.ndarray, stop: int) -> tuple[np.ndarray, np.ndarray]:
        group, env = np.divmod(keys, len(self.goals))
        return self.features[group, env, :stop], self.goals[env]

    @classmethod
    def open(cls, run: Path) -> Prepared:
        path = run / "prepared"
        audit = json.loads((path / "audit.json").read_text())
        if audit["fingerprint"] != _fingerprint(audit):
            raise ValueError("Prepared data manifest has changed")
        if (audit["schema"] != 1 or audit["features"] != list(FEATURES)
                or audit["shape"] != [len(GROUPS), N_ENVS, N_STEPS, len(FEATURES)]
                or set(audit["groups"]) != set(GROUPS) or audit["seed"] != SPLIT_SEED):
            raise ValueError("Prepared snapshot does not match the _03 feature and split protocol")
        for group, record in audit["groups"].items():
            for name, expected in record["files"].items():
                if sha256(_source(group) / name) != expected:
                    raise ValueError(f"Source {group}/{name} changed; prepare a new run ID")
        for name, expected in audit["cache_sha256"].items():
            if sha256(path / name) != expected:
                raise ValueError(f"Prepared {name} changed; prepare a new run ID")
        return cls(np.load(path / "features.npy", mmap_mode="r"),
                   np.load(path / "goals.npy", allow_pickle=False),
                   json.loads((path / "splits.json").read_text()), audit)

    def trials(self, part: str) -> list[Trial]:
        times = (np.arange(self.features.shape[2]) + 1) * DT
        return [Trial("simulation", group, i, self.features[j, i], times, float(self.goals[i]))
                for j, group in enumerate(GROUPS) for i in self.ids[part]]


def real_trials() -> tuple[list[Trial], dict]:
    trials, audits = [], {}
    root = REPO / "logs/real_world/acados_nmpc_cpp/human_collaboration"
    for group, replicates in zip(REAL_GROUPS, (4, 3)):
        episodes, audits[group], timing = load_real_dataset(root / group)
        counts = Counter(round(e.goal, 6) for e in episodes)
        if counts != {goal: replicates for goal in (0.25, 0.35, 0.45)}:
            raise ValueError(f"Unexpected real goal counts in {group}: {counts}")
        trials.extend(Trial("real", group, e.env_id, e.values.astype(np.float32),
                            timing[i]["sample_time_s"], e.goal) for i, e in enumerate(episodes))
    return trials, audits
