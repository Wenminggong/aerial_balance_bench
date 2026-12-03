"""Portable parameters and compact preview formulas for the two frozen 60 Hz models."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import yaml

BEHAVIOR_PREDICTORS = {"random-walk": "ou_recenter", "cooperative": "cooperative_feedback_history"}
FROZEN_METHODS = frozenset(BEHAVIOR_PREDICTORS.values())
BUNDLE_PATH = Path(__file__).resolve().parents[1] / "baselines/configs/frozen_human_velocity.yaml"


def load_frozen_model(method: str) -> dict:
    bundle = yaml.safe_load(BUNDLE_PATH.read_text())
    spec = bundle.pop("models")[method]
    return {**bundle, "method": method, "spec": spec}


def ou_samples(velocity, position, drift, model, last_step, xp):
    """Generate left-boundary velocity samples with NumPy or Torch arithmetic."""
    dt, spec = model["step_dt"], model["spec"]
    decay = math.exp(-spec["rate"] * dt)
    yield velocity
    for _ in range(last_step):
        drift = decay * drift
        restoring = xp.tanh(
            spec["gain"] * xp.sign(position) * xp.clip(xp.abs(position) - spec["deadzone"], 0, None)
        )
        delta = xp.clip(drift - restoring - velocity, -0.5 * dt, 0.5 * dt)
        position = position + dt * (velocity + 0.5 * delta)
        velocity = velocity + delta
        yield velocity


def knot_interpolation(knots, last_step):
    leads = np.arange(last_step + 1)
    right = np.maximum(1, np.searchsorted(knots, leads))
    left = right - 1
    return left, right, (leads - knots[left]) / (knots[right] - knots[left])


def replay_frozen(method, measurement, state, model, last_step):
    """Yield each lead for a single frame or a time-major batch of recorded frames."""
    if model is None or model["method"] != method or not 0 <= last_step <= model["max_lead_steps"]:
        raise ValueError("Incompatible frozen velocity preview metadata")
    v = np.asarray(measurement, dtype=np.float64)
    state = np.asarray(state)
    if state.shape[:-1] != v.shape:
        raise ValueError("Frozen preview state and measurement shapes differ")
    if method == "ou_recenter":
        if state.shape[-1] != 2:
            raise ValueError("OU preview requires displacement and drift")
        for pred in ou_samples(v, state[..., 0], state[..., 1], model, last_step, np):
            yield pred.astype(np.float32)
    else:
        knots = np.asarray(model["spec"]["knots"])
        left, right, fraction = knot_interpolation(knots, last_step)
        if state.shape[-1] < right[-1]:
            raise ValueError("Missing cooperative preview knots")
        # Only nonzero-knot velocity increments were saved. Lead zero is measured.
        for a, b, f in zip(left, right, fraction):
            lo = state[..., a - 1] if a else 0.0
            hi = state[..., b - 1]
            yield (v + (1 - f) * lo + f * hi).astype(np.float32)
