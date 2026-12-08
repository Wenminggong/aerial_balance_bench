"""Device-resident implementation of the two promoted full hand velocity forecasts."""

from __future__ import annotations

import math

import numpy as np
import torch

from .base_policy import ObservationIndex as O

try:
    from ..utils.human_velocity_preview import (
        FROZEN_METHODS,
        acceleration_limited_samples,
        hand_velocity_step_limit,
        load_frozen_model,
        knot_interpolation,
        ou_samples,
    )
except ImportError:
    from utils.human_velocity_preview import (
        FROZEN_METHODS,
        acceleration_limited_samples,
        hand_velocity_step_limit,
        load_frozen_model,
        knot_interpolation,
        ou_samples,
    )


class FrozenHumanPredictor(torch.nn.Module):
    """Consume one control-boundary observation per act; reset only requested rows."""

    def __init__(
        self, method: str, num_envs: int, device: torch.device | str, step_dt: float, last_step: int,
        *, human_vel_max_acc: float | None = None,
    ):
        super().__init__()
        self.model = load_frozen_model(method)
        self.dt = self.model["step_dt"]
        if (
            not math.isclose(step_dt, self.dt, abs_tol=1e-9, rel_tol=0)
            or not 1 <= last_step <= self.model["max_lead_steps"]
        ):
            raise ValueError("Frozen human predictors require 60 Hz and D+N in [1,60]")
        self.last_step = last_step
        self.spec = self.model["spec"]
        self.register_buffer("fresh", torch.ones(num_envs, dtype=torch.bool))
        self.register_buffer("v", torch.zeros(num_envs, dtype=torch.float64))
        self.register_buffer("q", torch.zeros_like(self.v))
        if method == "ou_recenter":
            width = 2
        else:
            if human_vel_max_acc is not None:
                self.spec["max_acceleration_m_s2"] = float(human_vel_max_acc)
            self.max_change = hand_velocity_step_limit(self.spec["max_acceleration_m_s2"], self.dt)
            knots = np.asarray(self.spec["knots"])
            left, right, fraction = knot_interpolation(knots, last_step)
            width = int(right[-1])
            self.register_buffer("left", torch.as_tensor(left))
            self.register_buffer("right", torch.as_tensor(right))
            self.register_buffer("fraction", torch.as_tensor(fraction))
            self.register_buffer(
                "weights", torch.as_tensor(self.spec["weights"][1 : width + 1], dtype=torch.float64)
            )
            self.register_buffer("mean", torch.as_tensor(self.spec["mean"], dtype=torch.float64))
            self.register_buffer("scale", torch.as_tensor(self.spec["scale"], dtype=torch.float64))
            self.register_buffer("lags", torch.tensor(self.spec["lags"], dtype=torch.long))
            self.register_buffer(
                "history", torch.zeros(num_envs, max(self.spec["lags"]) + 1, 3, dtype=torch.float64)
            )
        self.register_buffer("compact", torch.zeros(num_envs, width, dtype=torch.float64))
        self.to(device)

    def reset(self, ids=slice(None)) -> None:
        self.fresh[ids] = True
        self.q[ids] = self.v[ids] = 0
        self.compact[ids] = 0
        if self.model["method"] == "cooperative_feedback_history":
            self.history[ids] = 0

    def update(self, obs: torch.Tensor, velocity: torch.Tensor) -> None:
        v = velocity.to(torch.float64)
        self.q.add_(torch.where(self.fresh, 0.0, (self.v + v) * (0.5 * self.dt)))
        self.v.copy_(v)
        if self.model["method"] == "ou_recenter":
            self.compact[:, 0] = self.q
            correction = torch.tanh(
                self.spec["gain"] * self.q.sign() * (self.q.abs() - self.spec["deadzone"]).clamp_min(0)
            )
            raw = v + correction
            previous = self.compact[:, 1]
            previous.copy_(
                torch.where(self.fresh, raw, previous + self.spec["alpha"] * (raw - previous))
            )
        else:
            obs = obs.to(torch.float64)
            position_error = obs[:, O.PB] - obs[:, O.PG]
            current = torch.stack((v, position_error, obs[:, O.THETA]), dim=-1)
            # Pad a newly reset row with its first observation for every missing lag.
            self.history[:, 1:] = torch.where(
                self.fresh[:, None, None], current[:, None, :], self.history[:, :-1]
            )
            self.history[:, 0] = current
            delta = current[:, None, :] - self.history.index_select(1, self.lags)
            basic = torch.stack(
                (
                    position_error,
                    obs[:, O.VB],
                    v,
                    obs[:, O.THETA],
                    obs[:, O.OMEGA],
                    obs[:, O.VRZ],
                    self.q,
                ),
                dim=1,
            )
            features = torch.cat((basic, delta.flatten(1)), dim=1)
            self.compact.copy_(
                self.weights[:, 0] + ((features - self.mean) / self.scale) @ self.weights[:, 1:].T
            )
        self.fresh.fill_(False)

    def preview(self) -> torch.Tensor:
        if self.model["method"] == "ou_recenter":
            samples = ou_samples(self.v, self.q, self.compact[:, 1], self.model, self.last_step, torch)
        else:
            increments = torch.cat((torch.zeros_like(self.v[:, None]), self.compact), dim=1)
            targets = self.v[:, None] + torch.lerp(
                increments.index_select(1, self.left),
                increments.index_select(1, self.right),
                self.fraction,
            )
            samples = acceleration_limited_samples(self.v, targets[:, 1:].unbind(1), self.max_change, torch)
        return torch.stack(tuple(samples), dim=1).to(torch.float32)
