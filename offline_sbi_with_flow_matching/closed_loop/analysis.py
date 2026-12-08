"""Terminal-safe trajectory scoring and whole-disturbance paired comparisons."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ..operator_fit.data import load_operator
from ..operator_fit.metrics import action_shape
from ..operator_fit.models import Timing, timing_response
from ..protocol import DT
from .protocol import FIT
from .simulation import FIELDS, case_dir, checked_case

I = {key: i for i, key in enumerate(FIELDS)}
SHAPE = ("onset_s", "censored", "quiet", "sustained_quiet", "reversals", "hand_rms")


def hand_shape(time, velocity, goal, p0, init_time):
    if len(time) == 0 or time[-1] < 5 - DT:
        return dict.fromkeys(SHAPE, np.nan)
    record = SimpleNamespace(time=time, init_time=init_time, initial_pb=p0, goal=goal)
    shape = action_shape(record, velocity)
    shape["hand_rms"] = float(np.sqrt(np.mean(velocity[time <= 5] ** 2)))
    return {k: shape[k] for k in SHAPE}


def score(trace, initial_hand, goal, profile, m):
    t = np.arange(1, len(trace) + 1) * DT
    get = lambda name: trace[:, I[name]].astype(float)
    p, cmd, hand = get("pb"), get("human_target_vel_z"), get("human_vel_z")
    p0 = float(get("pb_before")[0])
    terminated, timeout = bool(get("terminated")[-1]), bool(get("truncated")[-1])
    if not (terminated or timeout):
        raise ValueError("Physical trial lacks a terminal transition")
    completed = (not terminated) and timeout and len(t) == m["steps"]
    causes = [key for key in ("ball", "theta", "task") if get("termination_" + key)[-1]]
    if terminated != bool(causes):
        raise ValueError("Termination reason disagrees with terminal flag")
    if not np.array_equal(get("pb_before")[1:], p[:-1]):
        raise ValueError("Pre-/post-step ball states are misaligned")

    replay_error = np.nan
    if profile["mode"] == "feedback_startup":
        raw = (profile["kp"] * (get("pb_before") - goal) + profile["kv"] * get("vb_before")
               + profile["ktheta"] * get("theta_before") + profile["bias"])
        timing = Timing(**{k: profile[k] for k in ("tau_s", "startup_s", "delay_frames")})
        response, weight = timing_response(raw[:, None], timing)
        expected = response[:, 0] + weight * initial_hand
        replay_error = float(np.max(np.abs(expected - cmd)))
        if replay_error >= 1e-5:
            raise ValueError(f"Closed-loop command differs from independent offline replay by {replay_error}")

    e = p - goal
    early, late = t <= 5., t > 20.
    late_mae = np.mean(np.abs(e[late])) if completed else np.nan
    shape = hand_shape(t[6:], hand[6:], goal, p0, 6 * DT)
    gate = m["gates"]["center_mae_m" if goal == m["p0"] else "side_mae_m"]
    return dict(steps=len(t), end_s=t[-1], complete=completed, reason="+".join(causes) or "timeout",
                pb0_m=p0, initial_hand_m_s=initial_hand,
                early_mae_m=np.mean(np.abs(e[early])) if t[-1] >= 5 else np.nan, late_mae_m=late_mae,
                late_signed_m=np.mean(e[late]) if completed else np.nan, max_abs_error_m=np.max(np.abs(e)),
                late_improvement_m=abs(p0 - goal) - late_mae, final_error_m=e[-1],
                servo_rmse_m_s=np.sqrt(np.mean((cmd - hand) ** 2)), replay_max_m_s=replay_error,
                goal_pass=bool(completed and late_mae <= gate), **shape)


def read_cases(root, m):
    rows, balls, representatives = [], {}, {}
    with np.load(root / "prepared/disturbances.npz") as archive:
        disturbances = archive["ou"]
    for name, profile in m["profiles"].items():
        for goal in m["goals"]:
            path = case_dir(root, "primary", name, goal)
            meta = checked_case(path, m["signature"])
            if (meta["profile"], meta["goal"]) != (name, goal):
                raise ValueError(f"Mislabeled case {path}")
            with np.load(path / "trajectory.npz") as saved:
                trace = saved["trace"]
                lengths, initial_hand = saved["lengths"], saved["initial_hand"]
                if (tuple(saved["fields"]) != FIELDS or saved["ids"].tolist() != m["disturbance_ids"]
                        or trace.shape != (m["steps"], len(m["disturbance_ids"]), len(FIELDS))):
                    raise ValueError(f"Invalid trace schema or disturbance pairing in {path}")
                for col, (length, ou_id) in enumerate(zip(lengths, m["disturbance_ids"])):
                    trial = trace[:length, col]
                    if not np.array_equal(trial[:, I["ou"]], disturbances[:length, col]):
                        raise ValueError(f"Exogenous OU path mismatch for {name}, goal {goal}, id {ou_id}")
                    if not np.isfinite(trial).all() or not np.isnan(trace[length:, col]).all():
                        raise ValueError("Invalid terminal masking")
                    rows.append(dict(profile=name, goal=goal, ou_id=ou_id,
                                     **score(trial, initial_hand[col], goal, profile, m)))
                balls[name, goal] = trace[:, :, I["pb"]].copy()
                if name in ("A", "B", "middle_pid", "zero"):
                    representatives[name, goal] = trace
    return pd.DataFrame(rows), balls, representatives


def whole_disturbance_gates(trials, m):
    rows = []
    for (name, ou_id), part in trials.groupby(["profile", "ou_id"], sort=False):
        if sorted(part.goal) != m["goals"]:
            raise ValueError("A paired disturbance must include three different goals")
        failed = part.loc[~part.goal_pass, "goal"]
        rows.append(dict(profile=name, ou_id=ou_id, passed=failed.empty,
                         failed_goals=",".join(f"{g:.2f}" for g in failed), complete=part.complete.all()))
    pairs = pd.DataFrame(rows)
    profiles = pairs.groupby("profile", sort=False).agg(
        disturbances=("ou_id", "count"), passes=("passed", "sum"), all_three_complete=("complete", "sum")
    ).reset_index()
    profiles["profile_pass"] = profiles.passes >= m["gates"]["min_disturbances"]
    return pairs, profiles


def paired_comparisons(trials, m):
    rows = []
    for metric in ("early_mae_m", "late_mae_m", "goal_pass"):
        pivot = trials.pivot(index=["ou_id", "goal"], columns="profile", values=metric).astype(float)
        for name in ("A", "B"):
            for reference in ("zero", "middle_pid"):
                wide = (pivot[name] - pivot[reference]).unstack("goal")[m["goals"]]
                levels = [(str(g), wide[g].dropna()) for g in m["goals"]]
                levels.append(("all", wide.dropna().mean(axis=1)))
                for level, paired in levels:
                    d = paired.to_numpy()
                    lo = hi = mean = np.nan
                    if len(d):
                        rng = np.random.default_rng(m["seed"])
                        sample = d[rng.integers(len(d), size=(5000, len(d)))]
                        lo, hi = np.quantile(sample.mean(1), [.025, .975])
                        mean = d.mean()
                    rows.append(dict(profile=name, reference=reference, metric=metric, goal=level,
                                     paired_n=len(d), difference=mean, lower=lo, upper=hi))
    return pd.DataFrame(rows)


def separations(balls, m):
    rows = []
    for name in m["profiles"]:
        delta = balls[name, .45] - balls[name, .25]
        for col, ou_id in enumerate(m["disturbance_ids"]):
            d = delta[:, col]
            rows.append(dict(profile=name, ou_id=ou_id,
                             **{f"at_{s}s_m": d[round(s / DT) - 1] for s in (1, 3, 5)},
                             late_m=np.mean(d[1200:]), max_abs_m=np.nanmax(abs(d))))
    return pd.DataFrame(rows)


def real_shapes():
    rows = []
    fitted = json.loads((FIT.parent / "manifest.json").read_text())["operators"]
    for person, group in (("A", "zero_action"), ("B", "zero_action_mj")):
        records, audit = load_operator(group)
        def hashes(trials):
            return {r["trial_path"]: r["sha256"] for r in trials}
        if hashes(audit["trials"]) != hashes(fitted[group]["audit"]["trials"]):
            raise ValueError(f"Real operator inputs changed since the archived fit: {group}")
        for r in records:
            rows.append(dict(person=person, goal=r.goal, trial=r.trial,
                             **hand_shape(r.time, r.velocity[:, 0], r.goal, r.initial_pb, r.init_time)))
    return pd.DataFrame(rows)
