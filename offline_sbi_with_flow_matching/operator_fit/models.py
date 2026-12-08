"""Shared timing response and the finite, reproducible controller search space."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
import math

import numpy as np
from scipy.signal import lfilter
from scipy.stats import qmc

from ..behavior_replay import DELAY_FRAMES, TIME_CONSTANTS, pid_command, strength_profiles
from ..protocol import DT
from .data import Record

CORES = ("pid", "bounded_pid", "feedback")
VARIANTS = ("instant", "delay", "lag", "delay_lag", "startup")
MODES = ("goal", "blind")
STARTUP = (0.0, 0.25, 0.5, 1.0, 2.0, 3.0)
LIMITS = (0.01, 0.02, 0.04, 0.08, 0.16)
RIDGES = (1e-6, 1e-4, 1e-2)
SCALES = np.array([0.2, 0.1, 0.04, 1.0])
SEED = 2026


@dataclass(frozen=True)
class Timing:
    startup_s: float
    tau_s: float
    delay_frames: int

    def accepts(self, variant: str) -> bool:
        if variant == "startup":
            return self.startup_s > 0
        if self.startup_s:
            return False
        return {
            "instant": self.delay_frames == 0 and self.tau_s == 0,
            "delay": self.tau_s == 0,
            "lag": self.delay_frames == 0,
            "delay_lag": True,
        }[variant]


TIMINGS = tuple(Timing(*v) for v in product(STARTUP, TIME_CONSTANTS, DELAY_FRAMES))


@dataclass(frozen=True)
class Gains:
    angle_kp: float
    velocity_kp: float
    integral_rate: float
    td: float
    angle_limit: float | None

    def command(self, r: Record, goal: float) -> np.ndarray:
        return pid_command(
            r.states,
            goal,
            r.height,
            angle_kp=self.angle_kp,
            velocity_kp=self.velocity_kp,
            ti=1 / self.integral_rate if self.integral_rate else math.inf,
            td=self.td,
            angle_limit=self.angle_limit,
        )


def gain_bank(bounded: bool) -> list[Gains]:
    points = qmc.Sobol(5, scramble=True, seed=SEED).random_base2(9)
    candidates = [
        Gains(
            0.01 * 100**a, 0.1 * 100**b, 2 * i, 1.5 * d, LIMITS[int(len(LIMITS) * limit)] if bounded else None
        )
        for a, b, i, d, limit in points
    ]
    for kp, kv, ti, td in strength_profiles():
        for rate, derivative, cap in product((0.0, 1 / ti), (0.0, td), LIMITS if bounded else (None,)):
            candidates.append(Gains(kp, kv, rate, derivative, cap))
    return list(dict.fromkeys(candidates))


def protocol_spec() -> dict:
    return {
        "version": 1,
        "seed": SEED,
        "dt": DT,
        "init_frame": 6,
        "cores": CORES,
        "variants": VARIANTS,
        "modes": MODES,
        "ridges": RIDGES,
        "timings": [asdict(t) for t in TIMINGS],
        "limits_rad": LIMITS,
        "pid": [asdict(g) for g in gain_bank(False)],
        "bounded_pid": [asdict(g) for g in gain_bank(True)],
        "legacy_profiles": strength_profiles(),
        "bootstrap_draws": 5000,
    }


def ramp(n: int, startup_s: float) -> np.ndarray:
    if not startup_s:
        return np.ones(n)
    return -np.expm1(-np.arange(n) * DT / startup_s)


def timing_response(commands: np.ndarray, timing: Timing) -> tuple[np.ndarray, np.ndarray]:
    """Zero-initial linear response, plus coefficient of observed initial velocity."""
    n = len(commands)
    x = commands * ramp(n, timing.startup_s)[:, None]
    x = x[np.maximum(np.arange(n) - timing.delay_frames, 0)]
    if not timing.tau_s:
        return x, np.zeros(n)
    rho = math.exp(-DT / timing.tau_s)
    return lfilter([1 - rho], [1.0, -rho], x, axis=0), rho ** np.arange(1, n + 1)


def feedback_inputs(r: Record, goal: float) -> np.ndarray:
    p, v, angle = r.states.T
    return np.column_stack((p - goal, v, angle, np.ones(len(p)))) / SCALES


def predict(r: Record, config: dict, source: int, goal: float | None = None) -> np.ndarray:
    """Replay a fitted configuration using only pre-step state and initial hand speed."""
    if config["core"] == "zero":
        return np.zeros(len(r.time))
    if goal is None:
        goal = r.goal if config["mode"] == "goal" else 0.35
    timing = Timing(**config["timing"])
    if config["core"] == "feedback":
        weights = [config[k] for k in ("kp", "kv", "ktheta", "bias")]
        u = feedback_inputs(r, goal) @ (SCALES * weights)
    else:
        u = Gains(**config["gains"]).command(r, goal) + config["bias"]
    y, initial = timing_response(u[:, None], timing)
    return y[:, 0] + initial * r.initial[source]


def pid_commands(r: Record, goal: float, gains: list[Gains]) -> np.ndarray:
    """Vectorize the archived discrete controller over parameter choices (rows)."""
    kp, kv, rate, td, cap = np.array(
        [
            (
                g.angle_kp,
                g.velocity_kp,
                g.integral_rate,
                g.td,
                np.inf if g.angle_limit is None else g.angle_limit,
            )
            for g in gains
        ]
    ).T
    error = r.states[:, 0] - goal
    d1 = np.diff(error, prepend=error[0])
    d2 = np.diff(d1, prepend=0.0)
    max_angle, max_dv = math.radians(0.1), 0.5 * DT
    increments = np.clip(
        kp[:, None] * (d1 + (DT * rate)[:, None] * error + (td / DT)[:, None] * d2), -max_angle, max_angle
    )
    target = np.cumsum(increments, axis=1)
    if np.isfinite(cap).any():
        prev = np.zeros(len(gains))
        for k, inc in enumerate(increments.T):
            prev = np.clip(prev + inc, -cap, cap)
            target[:, k] = prev
    err_angle = target - r.states[:, 2]
    delta = np.diff(err_angle, axis=1, prepend=np.zeros((len(gains), 1)))
    control = np.cumsum(np.clip(kv[:, None] * (delta + DT / 1000.0 * err_angle), -max_dv, max_dv), axis=1)
    displaced = np.sign(r.height) * np.maximum(np.abs(r.height) - 0.2, 0.0)
    alpha = DT / (0.01 + DT)
    correction = lfilter([alpha], [1.0, -(1 - alpha)], np.tanh(3 * displaced))
    desired = control - correction
    prev = np.zeros(len(gains))
    for k, col in enumerate(desired.T):
        prev = prev + np.clip(col - prev, -max_dv, max_dv)
        control[:, k] = prev
    return control
