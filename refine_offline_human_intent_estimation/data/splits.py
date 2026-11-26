"""Deterministic whole-episode folds."""
from __future__ import annotations
import numpy as np

def stratified_folds(datasets: dict, folds: int, seed: int) -> list[dict]:
    """Balance participant/goal strata; never split samples of the same trial."""
    if isinstance(folds, bool) or not isinstance(folds, int) or folds < 2:
        raise ValueError("At least two folds are required")
    rng = np.random.default_rng(seed)
    assignments = {}
    for group, episodes in datasets.items():
        ids = [e.env_id for e in episodes]
        if len(set(ids)) != len(ids):
            raise ValueError("Real trial IDs must be unique within each participant")
        strata = {}
        for episode in episodes:
            strata.setdefault(round(episode.goal, 7), []).append(episode.env_id)
        assignment, offset = {}, 0
        for goal in sorted(strata):
            if len(strata[goal]) < folds:
                raise ValueError("Each participant/goal stratum must cover all folds")
            for i, trial in enumerate(rng.permutation(sorted(strata[goal])).tolist()):
                assignment[trial] = (i + offset) % folds
            offset = (offset + len(strata[goal])) % folds
        assignments[group] = assignment
    return [{"fold": fold, "groups": {
        group: {"train": sorted(i for i, f in by_id.items() if f != fold),
                "test": sorted(i for i, f in by_id.items() if f == fold)}
        for group, by_id in assignments.items()}} for fold in range(folds)]


def calibration_folds(datasets: dict, seed: int) -> list[dict]:
    """Two folds balanced in adjacent goal ranks, matched across strength groups.

    Only calibration episodes may be supplied. Never stratify unique continuous
    goals as separate categories. Shared environment IDs retain common seeds.
    """
    first = next(iter(datasets.values()))
    if len(first) < 4 or len({e.env_id for e in first}) != len(first):
        raise ValueError("Need at least four unique calibration environments")
    goals = {e.env_id: e.goal for e in first}
    for episodes in datasets.values():
        if {e.env_id: e.goal for e in episodes} != goals:
            raise ValueError("Simulation groups must have matching calibration targets/IDs")
    ordered = sorted(goals, key=lambda i: (goals[i], i))
    rng = np.random.default_rng(seed)
    assignment = {}
    for start in range(0, len(ordered), 2):
        for fold, eid in enumerate(rng.permutation(ordered[start:start+2]).tolist()):
            assignment[eid] = fold
    return [{"fold": fold, "groups": {group: {
        "train": sorted(i for i, f in assignment.items() if f != fold),
        "test": sorted(i for i, f in assignment.items() if f == fold)} for group in datasets}}
        for fold in (0, 1)]

