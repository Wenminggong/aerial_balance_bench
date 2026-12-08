"""Batched causal human velocity forecasts. Preview offsets are integer control steps."""

from __future__ import annotations

import math
import numpy as np
from numba import njit, prange

from baselines.base_policy import ObservationIndex as O
from utils.human_velocity_preview import acceleration_limited_samples, hand_velocity_step_limit

DT = 1 / 60
KNOTS = np.array([0, 1, 3, 6, 12, 18, 24, 30, 36, 42, 48, 54, 60])
LAGS = (1, 3, 6, 12, 18)
FEATURES = {
    "pd": ("pb_minus_pg", "vb", "vh"),
    "state": ("theta", "omega", "vrz", "hand_displacement"),
}
FEATURES["state"] = FEATURES["pd"] + FEATURES["state"]
FEATURES["history"] = FEATURES["state"] + tuple(
    f"delta_{name}_{lag}" for lag in LAGS for name in ("vh", "pb_minus_pg", "theta")
)


def leads_array(leads):
    steps = np.asarray(leads)
    if (
        steps.ndim != 1
        or not steps.size
        or steps.dtype.kind not in "iu"
        or np.any((steps < 0) | (steps > 60))
    ):
        raise ValueError("preview requires a nonempty vector of integer control steps in [0, 60]")
    return steps.astype(np.int64, copy=False)


def feedback(q, gain, deadzone):
    return np.tanh(gain * np.sign(q) * np.maximum(np.abs(q) - deadzone, 0.0))


@njit(parallel=True)
def _forward_recenter(v, q, drift, sorted_leads, gain, deadzone, decay):
    result = np.empty((len(v), len(sorted_leads)))
    for i in prange(len(v)):
        speed, position, latent = v[i], q[i], drift[i]
        step = 0
        for col, end in enumerate(sorted_leads):
            while step < end:
                latent *= decay
                correction = 0.0
                if abs(position) > deadzone:
                    correction = math.tanh(gain * (position - math.copysign(deadzone, position)))
                change = min(max(latent - correction - speed, -0.5 * DT), 0.5 * DT)
                position += DT * (speed + 0.5 * change)
                speed += change
                step += 1
            result[i, col] = speed
    return result


def forecast(spec, v, q, drift, features, leads):
    """Same forecast for a live batch and for already accumulated causal inputs."""
    leads = leads_array(leads)
    if spec["kind"] == "ou":
        return v[..., None] * np.exp(-spec["rate"] * DT * leads)
    if spec["kind"] == "recenter":
        ordered, index = np.unique(leads, return_inverse=True)
        pred = _forward_recenter(
            v.ravel(),
            q.ravel(),
            drift.ravel(),
            ordered,
            spec["gain"],
            spec["deadzone"],
            math.exp(-spec["rate"] * DT),
        )
        return pred[:, index].reshape((*v.shape, len(leads)))
    if spec["kind"] != "feedback":
        raise ValueError(f"Unknown predictor {spec['kind']}")
    # Each row contains an intercept and coefficients for standardized features.
    weights = np.asarray(spec["weights"])
    constrained = "max_acceleration_m_s2" in spec
    steps = np.arange(leads.max() + 1) if constrained else leads
    right = np.maximum(1, np.searchsorted(KNOTS, steps))
    left = right - 1
    frac = ((steps - KNOTS[left]) / (KNOTS[right] - KNOTS[left]))[:, None]
    coefficients = weights[left] + frac * (weights[right] - weights[left])
    standardized = (features - spec["mean"]) / spec["scale"]
    targets = v[..., None] + coefficients[:, 0] + standardized @ coefficients[:, 1:].T
    if constrained:
        change = hand_velocity_step_limit(spec["max_acceleration_m_s2"], DT)
        samples = acceleration_limited_samples(v, np.moveaxis(targets[..., 1:], -1, 0), change, np)
        return np.stack(tuple(samples), axis=-1)[..., leads]
    return targets


class CausalHistory:
    """Observations at the action boundary, relative displacement and causal lag features."""

    def __init__(self, num_envs):
        self.v = np.zeros(num_envs)
        self.q = np.zeros(num_envs)
        self.fresh = np.ones(num_envs, dtype=bool)
        self.history = np.zeros((num_envs, max(LAGS) + 1, 3))
        self.state = np.zeros((num_envs, len(FEATURES["state"])))

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.fresh[ids] = True
        self.q[ids] = self.v[ids] = 0
        self.history[ids] = self.state[ids] = 0

    def update(self, observation, velocity):
        obs = np.asarray(observation, dtype=np.float64)
        v = np.asarray(velocity, dtype=np.float64)
        if obs.shape != (len(self.v), 11) or v.shape != self.v.shape:
            raise ValueError("Expected observations [num_envs, 11] and velocity [num_envs]")
        if not np.isfinite(obs).all() or not np.isfinite(v).all():
            raise ValueError("Inputs must be finite")
        self.q += np.where(self.fresh, 0, (v + self.v) * (0.5 * DT))
        self.v[:] = v
        error = obs[:, O.PB] - obs[:, O.PG]
        history_row = np.column_stack((v, error, obs[:, O.THETA]))
        self.history[self.fresh] = history_row[self.fresh, None, :]
        self.history[:, 1:] = self.history[:, :-1]
        self.history[:, 0] = history_row
        self.state[:] = np.column_stack(
            (error, obs[:, O.VB], v, obs[:, O.THETA], obs[:, O.OMEGA], obs[:, O.VRZ], self.q)
        )
        self.fresh.fill(False)

    def features(self, variant):
        if variant == "history":
            delta = self.history[:, :1] - self.history[:, LAGS]
            return np.column_stack((self.state, delta.reshape(len(self.v), -1)))
        return self.state[:, : len(FEATURES[variant])]


class VelocityPredictor:
    """CPU NumPy implementation; each reset row needs one update before a batch preview."""

    def __init__(self, spec, num_envs):
        if num_envs < 1 or spec["kind"] not in ("ou", "recenter", "feedback"):
            raise ValueError("Invalid predictor configuration")
        self.spec = spec
        self.inputs = CausalHistory(num_envs)
        self.drift = np.zeros(num_envs)

    def reset(self, env_ids=None):
        self.inputs.reset(env_ids)
        self.drift[slice(None) if env_ids is None else env_ids] = 0

    def update(self, observation, velocity):
        history = self.inputs
        fresh = history.fresh.copy()
        history.update(observation, velocity)
        if self.spec["kind"] == "recenter":
            raw = history.v + feedback(history.q, self.spec["gain"], self.spec["deadzone"])
            self.drift[:] = np.where(fresh, raw, self.drift + self.spec["alpha"] * (raw - self.drift))

    def preview(self, lead_steps):
        if self.inputs.fresh.any():
            raise RuntimeError("A measurement is required after reset")
        s = self.spec
        features = self.inputs.features(s["variant"]) if s["kind"] == "feedback" else None
        return forecast(s, self.inputs.v, self.inputs.q, self.drift, features, lead_steps)
