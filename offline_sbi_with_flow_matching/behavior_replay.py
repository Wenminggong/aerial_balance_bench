"""Identify effective human-velocity dynamics on held-out real trajectories."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import math

import numpy as np
import pandas as pd
from scipy.signal import lfilter
import yaml

from .protocol import DT, GROUPS, REAL_GROUPS, REPO


@dataclass
class Motion:
    group: str
    trial: int
    goal: float
    states: np.ndarray  # measured pb, vb, theta before each action
    height_pre: np.ndarray  # relative to first observed hand height
    time: np.ndarray  # post-action physical time since beginning of recording
    initial_velocity: float
    velocity: np.ndarray  # post-action endpoint response


def pid_command(
    states,
    goal,
    height,
    *,
    angle_kp,
    velocity_kp,
    ti=2.0,
    td=0.75,
    warm_velocity=None,
    drift=None,
    angle_limit=None,
):
    """Deterministic _03 incremental controller, optionally driven by archived OU realizations."""
    error = states[:, 0] - goal
    e1 = e2 = float(error[0])
    target_angle = 0.0 if warm_velocity is None else float(states[0, 2])
    ctrl = command = 0.0 if warm_velocity is None else warm_velocity
    correction = q1 = 0.0
    max_angle = math.radians(0.1)
    max_dv = 0.5 * DT
    drift = np.zeros(len(error)) if drift is None else drift
    out = np.empty(len(error))
    for k, (e, theta, pos, noise) in enumerate(zip(error, states[:, 2], height, drift)):
        dtheta = angle_kp * ((e - e1) + DT / ti * e + td / DT * (e - 2 * e1 + e2))
        target_angle += min(max_angle, max(-max_angle, dtheta))
        if angle_limit is not None:
            target_angle = min(angle_limit, max(-angle_limit, target_angle))
        q = target_angle - theta
        ctrl += min(max_dv, max(-max_dv, velocity_kp * (q - q1 + DT / 1000.0 * q)))
        displaced = math.copysign(max(0.0, abs(pos) - 0.2), pos)
        correction += DT / (0.01 + DT) * (math.tanh(3.0 * displaced) - correction)
        desired = ctrl - correction + noise
        command += min(max_dv, max(-max_dv, desired - command))
        out[k] = command
        e2, e1, q1 = e1, e, q
    return out


DELAY_FRAMES = (0, 4, 8, 12, 18, 24, 36, 48)
TIME_CONSTANTS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2)
ANGLE_LIMITS = (0.02, 0.04, 0.08)


@lru_cache(maxsize=1)
def strength_profiles():
    profiles = []
    for group in GROUPS:
        file = (
            REPO / "logs/human_behavior" / f"{group}_cooperative_human_random_target_03/resolved_config.yaml"
        )
        cfg = yaml.safe_load(file.read_text())["robustness"]
        profiles.append(
            tuple(
                (cfg[f"human_{key}_min"] + cfg[f"human_{key}_max"]) / 2
                for key in ("angle_kp", "vel_kp", "angle_ti", "angle_td")
            )
        )
    return profiles


# "both" includes zero on either axis, so simpler candidates remain available.
METHODS = {
    "zero": ("zero", "static"),
    "pid": ("pid", "static"),
    "pid_tau03": ("pid", "fixed"),
    "pid_lag": ("pid", "lag"),
    "pid_delay": ("pid", "delay"),
    "pid_both": ("pid", "both"),
    "pid_warm_both": ("warm_pid", "both"),
    "pid_scaled_both": ("scaled_pid", "both"),
    "pid_bounded": ("bounded_pid", "static"),
    "pid_bounded_both": ("bounded_pid", "both"),
    "feedback": ("feedback", "static"),
    "feedback_lag": ("feedback", "lag"),
    "feedback_delay": ("feedback", "delay"),
    "feedback_both": ("feedback", "both"),
    "without_goal": ("blind", "both"),
    "without_angle": ("ball_only", "both"),
    "feedback_memory": ("memory", "both"),
    "memory_without_goal": ("blind_memory", "both"),
    "feedback_startup": ("startup", "both"),
}


@dataclass(frozen=True)
class Candidate:
    family: str
    strength: int
    delay: int
    tau: float


def choices(family, temporal):
    strengths = range(3) if "pid" in family else (-1,)
    if family == "bounded_pid":
        strengths = range(3 * len(ANGLE_LIMITS))
    delays = DELAY_FRAMES if temporal in ("delay", "both") else (0,)
    taus = TIME_CONSTANTS if temporal in ("lag", "both") else (0.3,) if temporal == "fixed" else (0.0,)
    return [Candidate(family, j, d, t) for j, d, t in product(strengths, delays, taus)]


def controller_inputs(record):
    inputs = {}
    p, v, angle = record.states.T
    for name, target, memory_name in (("feedback", record.goal, "memory"), ("blind", 0.35, "blind_memory")):
        x = np.column_stack(((p - target) / 0.2, v / 0.1, angle / 0.04, np.ones(len(p))))
        inputs[name, -1] = x
        decay = np.exp(-DT / 2.0)
        past_error = lfilter([1.0 - decay], [1.0, -decay], np.clip(p - target, -0.2, 0.2)) / 0.2
        inputs[memory_name, -1] = np.column_stack((x[:, :3], past_error, x[:, 3]))
    # One-second engagement ramp after replay initialization; entirely driven by the clock.
    inputs["startup", -1] = inputs["feedback", -1] * (1.0 - np.exp(-DT * np.arange(len(p))))[:, None]
    inputs["ball_only", -1] = inputs["feedback", -1][:, [0, 1, 3]]
    for j, (kp, kv, ti, td) in enumerate(strength_profiles()):
        for family, warm in (("pid", None), ("warm_pid", record.initial_velocity)):
            command = pid_command(
                record.states,
                record.goal,
                record.height_pre,
                angle_kp=kp,
                velocity_kp=kv,
                ti=ti,
                td=td,
                warm_velocity=warm,
            )
            inputs[family, j] = command[:, None]
        inputs["scaled_pid", j] = np.column_stack((inputs["pid", j][:, 0], np.ones(len(p))))
        for k, limit in enumerate(ANGLE_LIMITS):
            inputs["bounded_pid", j * len(ANGLE_LIMITS) + k] = pid_command(
                record.states,
                record.goal,
                record.height_pre,
                angle_kp=kp,
                velocity_kp=kv,
                ti=ti,
                td=td,
                angle_limit=limit,
            )[:, None]
    return inputs


def design(record, inputs, candidate):
    """Linear-in-gains response, integrating predicted velocity without subsequent hand-velocity inputs."""
    n = len(record.time)
    if candidate.family == "zero":
        return np.zeros(n), np.empty((n, 0))
    command = inputs[candidate.family, candidate.strength]
    if candidate.delay:
        command = command[np.maximum(np.arange(n) - candidate.delay, 0)]
    initial = np.zeros(n)
    if candidate.tau:
        rho = np.exp(-DT / candidate.tau)
        command = lfilter([1.0 - rho], [1.0, -rho], command, axis=0)
        initial = record.initial_velocity * rho ** np.arange(1, n + 1)
    if candidate.family in ("pid", "warm_pid", "bounded_pid"):
        return initial + command[:, 0], np.empty((n, 0))
    return initial, command


def weights(records, ids):
    groups = np.array([records[i].group for i in ids])
    return np.array([1.0 / (len(REAL_GROUPS) * np.sum(groups == g)) for g in groups])


def moments(records, inputs, candidate):
    blocks = []
    for record, x in zip(records, inputs):
        offset, matrix = design(record, x, candidate)
        joint = np.column_stack((matrix, record.velocity - offset))
        blocks.append(joint.T @ joint / len(joint))
    return np.stack(blocks)


def coefficients(training_moments, weight, family):
    m = np.average(training_moments, axis=0, weights=weight)
    dim = len(m) - 1
    if not dim:
        return np.empty(0)
    penalty = np.full(dim, 1e-6)
    penalty[-1] = 1e-10
    beta = np.linalg.solve(m[:-1, :-1] + np.diag(penalty), m[:-1, -1])
    if family == "scaled_pid" and beta[0] < 0:
        beta = np.array([0.0, m[1, -1] / (m[1, 1] + penalty[1])])
    return beta


def paired_splits(records, source):
    idx = {(r.group, r.trial): i for i, r in enumerate(records)}

    def indices(split, key):
        return [idx[g, i] for g in REAL_GROUPS for i in split["groups"][g][key]]

    folds = []
    for split in source:
        train, test = indices(split, "train"), indices(split, "test")
        inner = [(indices(s, "train"), indices(s, "test")) for s in split["inner"]]
        if (
            len(train) != 14
            or len(test) != 7
            or set(train) & set(test)
            or any(set(a) | set(b) != set(train) or set(a) & set(b) for a, b in inner)
        ):
            raise ValueError("Real trial split mismatch")
        folds.append((split["fold"], train, test, inner))
    if sorted(i for _, _, test, _ in folds for i in test) != list(range(len(records))):
        raise ValueError("Outer holdouts do not partition the real trials")
    return folds


def evaluated_motion(record, predicted, candidate):
    y = record.velocity
    err = predicted - y
    horizon = 30
    rho_h = np.exp(-DT * horizon / candidate.tau) if candidate.tau else 0.0
    # Conditioning on the intermediate recorded ball/beam states; only hand velocity is held out.
    half = predicted[horizon:] + rho_h * (y[:-horizon] - predicted[:-horizon])
    diff = half - y[horizon:]
    res = {
        "half_s_rmse": float(np.sqrt(np.mean(diff**2))),
        "half_s_hold_rmse": float(np.sqrt(np.mean((y[:-horizon] - y[horizon:]) ** 2))),
        "predicted_rms": float(np.sqrt(np.mean(predicted**2))),
        "observed_rms": float(np.sqrt(np.mean(y**2))),
        "residual_mean": float(np.mean(-err)),
        "residual_acf_250ms": float(np.corrcoef(err[15:], err[:-15])[0, 1]),
    }
    for name, mask in (
        ("full", np.ones(len(y), bool)),
        ("early", record.time <= 5),
        ("late", record.time > 20),
    ):
        res[name + "_rmse"] = float(np.sqrt(np.mean(err[mask] ** 2)))
        res[name + "_mae"] = float(np.mean(np.abs(err[mask])))
    return res


def fit_replays(records, source_splits):
    opts = {name: choices(*spec) for name, spec in METHODS.items()}
    inputs = [controller_inputs(r) for r in records]
    bank = {c: moments(records, inputs, c) for c in dict.fromkeys(c for a in opts.values() for c in a)}
    rows, settings, profiles = [], [], []
    for fold, train, test, inner in paired_splits(records, source_splits):
        scores = {}
        for c, mat in bank.items():
            risk = []
            for fit, val in inner:
                beta = coefficients(mat[fit], weights(records, fit), c.family)
                vector = np.r_[beta, -1.0]
                rmse = np.sqrt(np.maximum(np.einsum("i,nij,j->n", vector, mat[val], vector), 0.0))
                risk.append(np.average(rmse, weights=weights(records, val)))
            scores[c] = np.mean(risk)
            profiles.append(
                dict(
                    fold=fold,
                    family=c.family,
                    strength=c.strength,
                    delay_s=c.delay * DT,
                    tau_s=c.tau,
                    inner_rmse=scores[c],
                )
            )
        for method, candidates in opts.items():
            c = min(candidates, key=lambda x: scores[x])
            beta = coefficients(bank[c][train], weights(records, train), c.family)
            item = dict(
                fold=fold,
                method=method,
                strength=c.strength,
                delay_s=c.delay * DT,
                tau_s=c.tau,
                inner_rmse=scores[c],
            )
            if c.family == "bounded_pid":
                strength, limit = divmod(c.strength, len(ANGLE_LIMITS))
                item.update(strength=strength, angle_limit_rad=ANGLE_LIMITS[limit])
            if c.family == "ball_only":
                item.update(zip(("kp_s_inv", "kv", "bias_mps"), beta / [0.2, 0.1, 1.0]))
            if c.family in ("feedback", "blind", "startup"):
                item.update(
                    zip(("kp_s_inv", "kv", "ktheta_mps_per_rad", "bias_mps"), beta / [0.2, 0.1, 0.04, 1.0])
                )
            if c.family in ("memory", "blind_memory"):
                item.update(
                    zip(
                        ("kp_s_inv", "kv", "ktheta_mps_per_rad", "memory_gain_s_inv", "bias_mps"),
                        beta / [0.2, 0.1, 0.04, 0.2, 1.0],
                    )
                )
            if c.family == "scaled_pid":
                item.update(scale=beta[0], bias_mps=beta[1])
            settings.append(item)
            for i in test:
                r = records[i]
                offset, x = design(r, inputs[i], c)
                rows.append(
                    dict(
                        fold=fold,
                        group=r.group,
                        trial=r.trial,
                        goal=r.goal,
                        method=method,
                        **evaluated_motion(r, offset + x @ beta, c),
                    )
                )
    return tuple(map(pd.DataFrame, (rows, settings, profiles)))
