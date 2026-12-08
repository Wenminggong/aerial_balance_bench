"""Freeze joint parameter sets, paired disturbances and numerical replay checks."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import yaml

from baselines.random_policy import RandomPolicy, RandomPolicyCfg
from environments.robustness.human_behavior import StartupFeedback
from refine_offline_human_intent_estimation.data.core import sha256
from ..operator_fit.data import GOALS, fingerprint, load_operator
from ..operator_fit.models import predict
from ..protocol import DT, N_STEPS, REAL_GROUPS, REPO, ROOT, dump_json, publish_directory

DEFAULT_RUN = "human_model_closed_loop_v1"
ARCHIVE = REPO / "logs/human_behavior/middle_cooperative_human_random_target_03"
FIT = ROOT / "results/human_model_by_operator_v1/analysis"
PARAMS = ("kp", "kv", "ktheta", "bias", "delay_frames", "tau_s", "startup_s")
SEED = 2026
N_DISTURBANCES = 12
GATES = dict(side_mae_m=0.05, center_mae_m=0.03, min_disturbances=10, min_neighbors=4)


def select_profiles() -> dict:
    representatives = pd.read_csv(FIT / "personal_refits.csv", float_precision="round_trip")
    bank = pd.read_csv(FIT / "near_optimal_parameters.csv.gz", float_precision="round_trip")
    profiles = {}
    for person, group in zip(("A", "B"), REAL_GROUPS):
        def subset(frame):
            return frame.query("group == @group and source == 'logged' and model == 'feedback_startup'",
                               local_dict={"group": group})

        rep = subset(representatives)
        if len(rep) != 1:
            raise ValueError(f"Expected one logged full refit for {group}")
        rows = subset(bank).sort_values("inner_rmse", kind="stable").drop_duplicates(subset=list(PARAMS))
        best = rep.iloc[0]
        values = rows[list(PARAMS)].to_numpy(float)
        center = best[list(PARAMS)].to_numpy(float)
        matches = np.flatnonzero(np.all(values == center, axis=1))
        if len(matches) != 1:
            raise ValueError(f"Representative row is missing from the near-optimal grid for {person}")
        selected = [int(matches[0])]
        remaining = np.ones(len(rows), bool)
        remaining[selected] = False
        spread = np.ptp(values, axis=0)
        scaled = values / np.where(spread > 0, spread, 1.)
        for sign in (1, -1):
            index = int(np.argmin(np.where(remaining, sign * values[:, 0], np.inf)))
            selected.append(index)
            remaining[index] = False
        while len(selected) < 7:
            distance = np.min(np.sum((scaled[:, None] - scaled[selected]) ** 2, axis=2), axis=1)
            index = int(np.argmax(np.where(remaining, distance, -1.)))
            selected.append(index)
            remaining[index] = False
        for rank, index in enumerate(selected):
            row = rows.iloc[index]
            name = person if rank == 0 else f"{person}_near{rank}"
            profiles[name] = dict(person=person, group=group, mode="feedback_startup",
                                  selection=("representative", "min_kp", "max_kp")[rank] if rank < 3 else "maximin",
                                  archive_row=int(row.name), inner_rmse=float(row.inner_rmse),
                                  **{k: int(row[k]) if k == "delay_frames" else float(row[k]) for k in PARAMS})
    profiles["middle_pid"] = dict(mode="cooperative")
    profiles["zero"] = dict(mode="disabled")
    return profiles


def feedback_replay(profiles: dict) -> dict:
    audit = {}
    for person in ("A", "B"):
        profile = profiles[person]
        records, _ = load_operator(profile["group"])
        r = next(r for r in records if r.goal == .35 and r.repeat == 1)
        cfg = SimpleNamespace(**{"human_feedback_" + k: profile[k] for k in PARAMS})
        model = StartupFeedback(cfg, 1, torch.device("cpu"))
        model.filtered.fill_(float(r.initial[0]))
        fitted = {**profile, "core": "feedback", "mode": "goal",
                  "timing": {k: profile[k] for k in ("startup_s", "tau_s", "delay_frames")}}
        expected = predict(r, fitted, 0)
        result = np.empty(len(r.time))
        for i, (p, v, theta) in enumerate(torch.as_tensor(r.states, dtype=torch.float32)):
            result[i] = model.step(p - r.goal, v, theta, DT).item()
        error = float(np.max(np.abs(result - expected)))
        if not error < 1e-5:
            raise ValueError(f"{person} hand-speed replay error {error} m/s")
        audit[person] = dict(trial=r.trial, steps=len(result), max_error_m_s=error)
    return audit


def read_manifest(root: Path) -> dict:
    p = root / "prepared"
    manifest = json.loads((p / "manifest.json").read_text())
    payload = {k: v for k, v in manifest.items() if k != "signature"}
    if (manifest["signature"] != fingerprint(payload) or
            sha256(p / "disturbances.npz") != manifest["disturbances_sha256"]):
        raise ValueError("Prepared input signature mismatch")
    return manifest


def prepare(root: Path):
    source_paths = [ARCHIVE / "rollout.npz", ARCHIVE / "resolved_config.yaml",
                    FIT / "personal_refits.csv", FIT / "near_optimal_parameters.csv.gz",
                    FIT / "trials.csv"]
    sources = {str(p.relative_to(REPO)): sha256(p) for p in source_paths}
    fit_files = json.loads((FIT / "complete.json").read_text())["files"]
    if any(sources[str(p.relative_to(REPO))] != fit_files[p.name] for p in source_paths if p.parent == FIT):
        raise ValueError("Operator fit archive digest mismatch")
    if (root / "prepared").exists():
        if read_manifest(root)["sources"] != sources:
            raise ValueError("Inputs changed; use a fresh run ID")
        return
    config = yaml.safe_load(source_paths[1].read_text())
    profiles = select_profiles()
    with np.load(source_paths[0], allow_pickle=False) as src:
        done, timeout = src["terminated"], src["truncated"]
        eligible = np.flatnonzero(~done.any(0) & ~timeout[:-1].any(0) & timeout[-1])
        ids = np.sort(np.random.default_rng(SEED).choice(eligible, N_DISTURBANCES, replace=False))
        ou = src["policy_ou_noise"][:, ids]
        heights = src["observations"][:, ids, 6]
        actions = src["actions"][:, ids, 0]
        if ou.shape != (N_STEPS, N_DISTURBANCES) or not np.isfinite(ou).all():
            raise ValueError("Invalid archived disturbance series")
        pid = {k: src["step_human_" + k][0, ids] for k in
               ("angle_kp", "angle_ti", "angle_td", "vel_kp", "ou_theta", "ou_sigma")}
        ou_params = {k: src["policy_" + k][0, ids] for k in ("ou_theta", "ou_std")}
    hover = RandomPolicy(RandomPolicyCfg.from_dict(config["random_policy"]), len(ids), "cpu", DT)
    obs = torch.zeros(len(ids), 11)
    reconstructed = np.empty_like(actions)
    for i in range(len(ou)):
        obs[:, 6] = torch.from_numpy(heights[i])
        reconstructed[i] = hover.act(obs, ou_velocity=torch.from_numpy(ou[i]))[:, 0]
    error = float(np.max(np.abs(reconstructed - actions)))
    if not error < 1e-6:
        raise ValueError(f"Archived hover action replay failed: {error}")
    audit = feedback_replay(profiles)
    with publish_directory(root / "prepared") as out:
        np.savez_compressed(out / "disturbances.npz", ou=ou, ids=ids, **ou_params,
                            **{"pid_" + k: v for k, v in pid.items()})
        manifest = dict(version=1, sources=sources, config=config, profiles=profiles, goals=list(GOALS),
                        disturbance_ids=ids.tolist(), seed=SEED, dt=DT, steps=N_STEPS, p0=.35,
                        rotor_initialization="midpoints of velocity-interface reset ranges", gates=GATES,
                        hover_replay_max_error=error, feedback_replay=audit,
                        disturbances_sha256=sha256(out / "disturbances.npz"))
        dump_json(out / "manifest.json", dict(manifest, signature=fingerprint(manifest)))
    print(f"Prepared {len(profiles)} profiles, disturbance IDs {ids.tolist()}, replay errors {error:g}, {audit}")
