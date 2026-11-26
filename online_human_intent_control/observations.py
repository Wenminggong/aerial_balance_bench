"""Explicit measurement boundary and pre/post transition alignment."""

from __future__ import annotations

import numpy as np
import torch

try:
    from ..refine_offline_human_intent_estimation.data import ObservableStep
except ImportError:
    from refine_offline_human_intent_estimation.data import ObservableStep


def numpy_copy(value: torch.Tensor) -> np.ndarray:
    return value.detach().cpu().numpy().copy()


class ObservationAdapter:
    def __init__(self, fields: tuple[str, ...]):
        self.fields = tuple(fields)
        if len(set(fields)) != len(fields):
            raise ValueError("Observation fields must be unique")
        self.index = {name: self.fields.index(name) for name in ("pb", "vb", "theta")}
        self.positions = [i for i, name in enumerate(fields) if name == "pg" or name.startswith("pg_")]
        self.velocities = [i for i, name in enumerate(fields) if name == "vg" or name.startswith("vg_")]
        if not self.positions:
            raise ValueError("Missing reference fields")

    def robot_observation(self, raw: torch.Tensor, target=None) -> torch.Tensor:
        """Replace ALL label/reference slots, even if the hidden labels are NaN."""
        if raw.ndim != 2 or raw.shape[1] != len(self.fields):
            raise ValueError("Invalid observation shape")
        safe = raw.clone()
        if target is None:
            reference = safe[:, self.index["pb"]]
        else:
            reference = torch.as_tensor(target, device=raw.device, dtype=raw.dtype)
        if reference.shape != (raw.shape[0],):
            raise ValueError("Reference must have shape (num_envs,)")
        safe[:, self.positions] = reference[:, None]
        safe[:, self.velocities] = 0.0
        if not torch.isfinite(safe).all():
            raise ValueError("Nonfinite robot-visible observation")
        return safe

    def before(self, observation: torch.Tensor) -> np.ndarray:
        return numpy_copy(observation[:, [self.index[name] for name in ("pb", "vb", "theta")]]).astype(np.float64)

    def transition(self, before: np.ndarray, pb_after: torch.Tensor,
                   human_velocity_after: torch.Tensor) -> ObservableStep:
        size = len(before)
        p = numpy_copy(pb_after).astype(np.float64).reshape(-1)
        h = numpy_copy(human_velocity_after).astype(np.float64).reshape(-1)
        if before.shape != (size, 3) or p.shape != (size,) or h.shape != (size,):
            raise ValueError("Transition measurements have incompatible batch shapes")
        if not all(np.isfinite(x).all() for x in (before, p, h)):
            raise ValueError("Nonfinite transition measurement")
        return ObservableStep(before[:, 0], before[:, 1], before[:, 2], p, h,
                              np.ones(size, dtype=bool))


def current_human_extras(velocity: torch.Tensor) -> dict:
    """The only extras handed to the controller; callers supply a current measurement."""
    return {"human_motion": {"velocity_z": velocity.detach().clone()}}
