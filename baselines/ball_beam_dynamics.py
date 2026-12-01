"""Torch ball/beam geometry shared by delay prediction and human estimation."""

from __future__ import annotations

import torch


def beta_torch(theta: torch.Tensor, model) -> torch.Tensor:
    sin_beta = (model.plank_length / model.rope_length) * (1.0 - torch.cos(theta))
    return torch.asin(torch.clamp(sin_beta, min=-1.0 + model.epsilon, max=1.0 - model.epsilon))


def safe_denominator_torch(value: torch.Tensor, epsilon: float) -> torch.Tensor:
    sign = torch.where(value >= 0.0, torch.ones_like(value), -torch.ones_like(value))
    return torch.where(torch.abs(value) < epsilon, sign * epsilon, value)


def derivatives_torch(
    pb: torch.Tensor,
    vb: torch.Tensor,
    theta: torch.Tensor,
    vrz: torch.Tensor,
    human_velocity_z: torch.Tensor | float,
    model,
) -> torch.Tensor:
    """Return [vb, ab, omega], allowing arbitrary broadcast batch dimensions.

    Keep the predictor's operation order, including its ball-coordinate offset.
    ``model`` supplies the resolved physical parameters and geometry epsilon.
    """
    beta = beta_torch(theta, model)
    denominator = model.plank_length * safe_denominator_torch(torch.cos(beta - theta), model.epsilon)
    omega = (human_velocity_z - vrz) * torch.cos(beta) / denominator
    ball_inertia = model.ball_inertia_ratio * model.ball_mass * model.ball_radius**2
    effective_mass = ball_inertia / model.ball_radius**2 + model.ball_mass
    ab = model.ball_mass * (pb + model.ball_position_offset - model.plank_length) * omega.square()
    ab -= model.ball_mass * model.gravity * torch.sin(theta)
    ab = ab / effective_mass
    return torch.stack((vb, ab, omega), dim=-1)
