"""Causal batched augmented random-jerk UKF and deterministic velocity preview."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
from collections.abc import Sequence

import torch

from .ball_beam_dynamics import derivatives_torch
from .base_policy import ObservationIndex as O


@dataclass
class AugmentRandomJerkCfg:
    """60 Hz simulation defaults; Q/P0: [pb,vb,theta,vh,ah,jh], R: [pb,vb,theta,omega,vh].

    Covariances are variances, not standard deviations. Q is per update and is
    not rescaled with step_dt. See docs/arj_parameter_calibration.md for evidence
    and the legacy values; real sensors and other rates require calibration.
    """

    lambda_j: float = 1.0
    alpha: float = 1e-3
    beta: float = 2.0
    kappa: float = 0.0
    # Small independent v/a noise makes observed velocity changes inform a/j.
    process_covariance_diag: tuple[float, ...] = (1e-5, 1e-3, 1e-5, 1e-8, 1e-6, 1e-2)
    # Omega includes geometric model discrepancy; direct joint velocity is precise.
    measurement_covariance_diag: tuple[float, ...] = (1e-6, 1e-4, 1e-6, 1e-2, 1e-6)
    initial_covariance_diag: tuple[float, ...] = (1e-5, 1e-3, 1e-5, 1e-6, 1e-1, 1e-1)


class AugmentRandomJerkEstimator:
    """One UKF update per observation; previews never change the posterior.

    Filter arithmetic is float64, including on CUDA. Only velocity previews are
    float32. No RNG is used. Model parameters must be resolved before construction.
    """

    def __init__(self, cfg: AugmentRandomJerkCfg, model, num_envs: int,
                 device: str | torch.device, step_dt: float):
        self.cfg = deepcopy(cfg)
        self.model = deepcopy(model)
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.step_dt = float(step_dt)
        if self.num_envs <= 0 or not math.isfinite(self.step_dt) or self.step_dt <= 0:
            raise ValueError("ARJ requires positive num_envs and finite positive step_dt.")
        for name in ("lambda_j", "alpha", "beta", "kappa"):
            if not math.isfinite(float(getattr(cfg, name))):
                raise ValueError(f"ARJ {name} must be finite.")
        if cfg.lambda_j < 0 or cfg.alpha <= 0 or cfg.beta < 0 or 6 + cfg.kappa <= 0:
            raise ValueError("ARJ requires lambda_j>=0, alpha>0, beta>=0, 6+kappa>0.")
        try:
            self.sigma_scale = float(cfg.alpha) ** 2 * (6 + float(cfg.kappa))
        except OverflowError as error:
            raise ValueError("ARJ sigma-point scale must be finite and positive.") from error
        if not math.isfinite(self.sigma_scale) or self.sigma_scale <= 0:
            raise ValueError("ARJ sigma-point scale must be finite and positive.")
        for name in ("plank_length", "rope_length", "ball_mass", "ball_radius", "epsilon"):
            value = float(getattr(model, name))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"ARJ model.{name} must be finite and positive.")
        for name in ("ball_position_offset", "gravity", "ball_inertia_ratio"):
            if not math.isfinite(float(getattr(model, name))):
                raise ValueError(f"ARJ model.{name} must be finite.")

        self.q = self._diagonal(cfg.process_covariance_diag, 6, "process_covariance_diag", allow_zero=True)
        self.r = self._diagonal(cfg.measurement_covariance_diag, 5, "measurement_covariance_diag")
        self.p0 = self._diagonal(cfg.initial_covariance_diag, 6, "initial_covariance_diag")
        self.mean_weights = torch.full((13,), 1 / (2 * self.sigma_scale), device=self.device, dtype=torch.float64)
        self.mean_weights[0] = (self.sigma_scale - 6) / self.sigma_scale
        self.covariance_weights = self.mean_weights.clone()
        self.covariance_weights[0] += 1 - cfg.alpha**2 + cfg.beta
        if not torch.isfinite(self.covariance_weights).all():
            raise ValueError("ARJ sigma-point weights must be finite.")
        self.state = torch.zeros((self.num_envs, 6), device=self.device, dtype=torch.float64)
        self.covariance = self.p0.expand(self.num_envs, -1, -1).clone()
        self.previous_drone_velocity = torch.zeros(self.num_envs, device=self.device, dtype=torch.float64)
        self.initialized = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.fallback = torch.zeros_like(self.initialized)
        self.covariance_repaired = torch.zeros_like(self.initialized)
        self.fallback_count = torch.zeros(self.num_envs, device=self.device, dtype=torch.int64)
        self.update_count = torch.zeros_like(self.fallback_count)
        self.innovation = torch.zeros((self.num_envs, 5), device=self.device, dtype=torch.float64)

    def _diagonal(self, values, length: int, name: str, allow_zero: bool = False) -> torch.Tensor:
        value = torch.as_tensor(values, device=self.device, dtype=torch.float64)
        if value.shape != (length,) or not torch.isfinite(value).all():
            raise ValueError(f"ARJ {name} must contain {length} finite values.")
        if torch.any(value < 0 if allow_zero else value <= 0):
            raise ValueError(f"ARJ {name} must be {'nonnegative' if allow_zero else 'positive'}.")
        return torch.diag(value)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        ids = slice(None) if env_ids is None else torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        self.state[ids] = 0
        self.covariance[ids] = self.p0
        self.previous_drone_velocity[ids] = 0
        self.initialized[ids] = False
        self.fallback[ids] = False
        self.covariance_repaired[ids] = False
        self.fallback_count[ids] = 0
        self.update_count[ids] = 0
        self.innovation[ids] = 0

    @staticmethod
    def _factor(covariance: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Repair finite ill-conditioned rows without sacrificing healthy rows."""
        covariance = 0.5 * (covariance + covariance.transpose(-1, -2))
        finite = torch.isfinite(covariance).all(dim=(-1, -2))
        eye = torch.eye(covariance.shape[-1], device=covariance.device, dtype=covariance.dtype)
        safe = torch.where(finite[:, None, None], covariance, eye)
        factor, info = torch.linalg.cholesky_ex(safe)
        good = finite & (info == 0) & torch.isfinite(factor).all(dim=(-1, -2))
        repaired = finite & ~good
        for jitter in (1e-12, 1e-10, 1e-8, 1e-6):
            if bool(torch.all(good | ~finite)):
                break
            candidate, status = torch.linalg.cholesky_ex(safe + jitter * eye)
            accepted = finite & ~good & (status == 0) & torch.isfinite(candidate).all(dim=(-1, -2))
            factor = torch.where(accepted[:, None, None], candidate, factor)
            good |= accepted
        remaining = finite & ~good
        if bool(remaining.any()):
            try:
                values, vectors = torch.linalg.eigh(safe[remaining])
                fixed = (vectors * values.clamp_min(1e-12).unsqueeze(-2)) @ vectors.transpose(-1, -2)
                candidate, status = torch.linalg.cholesky_ex(fixed + 1e-12 * eye)
                accepted = (status == 0) & torch.isfinite(candidate).all(dim=(-1, -2))
                factor[remaining] = candidate
                good[remaining] = accepted
            except RuntimeError:
                # Only rows that already failed Cholesky are affected.
                pass
        factor = torch.where(good[:, None, None], factor, eye)
        return factor, good, repaired

    def _sigma_points(self, state: torch.Tensor, covariance: torch.Tensor):
        factor, good, repaired = self._factor(covariance)
        good &= torch.isfinite(state).all(dim=-1)
        center = torch.where(good[:, None], state, torch.zeros_like(state))
        offsets = math.sqrt(self.sigma_scale) * factor.transpose(-1, -2)
        points = torch.cat((center[:, None], center[:, None] + offsets, center[:, None] - offsets), dim=1)
        return points, factor @ factor.transpose(-1, -2), good, repaired

    def _dynamics(self, state: torch.Tensor, drone_velocity: torch.Tensor) -> torch.Tensor:
        physical = derivatives_torch(state[..., 0], state[..., 1], state[..., 2],
                                     drone_velocity, state[..., 3], self.model)
        human = torch.stack((state[..., 4], state[..., 5], -self.cfg.lambda_j * state[..., 5]), dim=-1)
        return torch.cat((physical, human), dim=-1)

    def _propagate(self, state: torch.Tensor, previous_vr: torch.Tensor, current_vr: torch.Tensor) -> torch.Tensor:
        dt = self.step_dt
        middle_vr = 0.5 * (previous_vr + current_vr)
        k1 = self._dynamics(state, previous_vr)
        k2 = self._dynamics(state + 0.5 * dt * k1, middle_vr)
        k3 = self._dynamics(state + 0.5 * dt * k2, middle_vr)
        k4 = self._dynamics(state + dt * k3, current_vr)
        return state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    def _measurement(self, state: torch.Tensor, drone_velocity: torch.Tensor) -> torch.Tensor:
        omega = derivatives_torch(state[..., 0], state[..., 1], state[..., 2],
                                  drone_velocity, state[..., 3], self.model)[..., 2]
        return torch.stack((state[..., 0], state[..., 1], state[..., 2], omega, state[..., 3]), dim=-1)

    def _moments(self, points: torch.Tensor):
        mean = torch.einsum("s,nsd->nd", self.mean_weights, points)
        difference = points - mean[:, None]
        covariance = torch.einsum("s,nsi,nsj->nij", self.covariance_weights, difference, difference)
        return mean, covariance

    @torch.no_grad()
    def update(self, observation: torch.Tensor, human_velocity_z: torch.Tensor) -> None:
        """Consume one current raw 11-D observation and one current human measurement."""
        if not isinstance(observation, torch.Tensor) or observation.shape != (self.num_envs, 11):
            raise ValueError("ARJ observation must have shape (num_envs, 11).")
        if not isinstance(human_velocity_z, torch.Tensor) or human_velocity_z.shape not in ((self.num_envs,), (self.num_envs, 1)):
            raise ValueError("ARJ human_velocity_z must have shape (num_envs,) or (num_envs, 1).")
        if observation.is_complex() or human_velocity_z.is_complex():
            raise ValueError("ARJ inputs must be real and finite.")
        observation = observation.to(device=self.device, dtype=torch.float64)
        human_velocity_z = human_velocity_z.to(device=self.device, dtype=torch.float64).reshape(self.num_envs)
        if not torch.isfinite(observation).all() or not torch.isfinite(human_velocity_z).all():
            raise ValueError("ARJ inputs must be finite.")
        measurement = torch.cat((observation[:, [O.PB, O.VB, O.THETA, O.OMEGA]], human_velocity_z[:, None]), dim=-1)
        current_vr = observation[:, O.VRZ]
        initial = torch.zeros_like(self.state)
        initial[:, :3] = measurement[:, :3]
        initial[:, 3] = human_velocity_z
        fresh = ~self.initialized
        active = ~fresh
        self.fallback.zero_()
        self.covariance_repaired.zero_()
        self.innovation.zero_()
        self.state[fresh] = initial[fresh]
        self.covariance[fresh] = self.p0
        if bool(active.any()):
            sigma, _, valid, repaired = self._sigma_points(self.state[active], self.covariance[active])
            propagated = self._propagate(sigma, self.previous_drone_velocity[active, None], current_vr[active, None])
            predicted, covariance = self._moments(propagated)
            covariance = covariance + self.q
            # Re-sample AFTER Q: additive process noise also affects measurement moments.
            sigma, covariance, ok, fixed = self._sigma_points(predicted, covariance)
            valid &= ok
            repaired |= fixed
            measurements = self._measurement(sigma, current_vr[active, None])
            predicted_y, innovation_covariance = self._moments(measurements)
            innovation_covariance = innovation_covariance + self.r
            factor, ok, fixed = self._factor(innovation_covariance)
            valid &= ok
            repaired |= fixed
            innovation_covariance = factor @ factor.transpose(-1, -2)
            cross = torch.einsum("s,nsi,nsj->nij", self.covariance_weights,
                                 sigma - predicted[:, None], measurements - predicted_y[:, None])
            gain = torch.cholesky_solve(cross.transpose(-1, -2), factor).transpose(-1, -2)
            innovation = measurement[active] - predicted_y
            posterior = predicted + (gain @ innovation[..., None]).squeeze(-1)
            posterior_covariance = covariance - gain @ innovation_covariance @ gain.transpose(-1, -2)
            factor, ok, fixed = self._factor(posterior_covariance)
            valid &= ok & torch.isfinite(posterior).all(dim=-1)
            repaired |= fixed
            self.state[active] = torch.where(valid[:, None], posterior, initial[active])
            self.covariance[active] = torch.where(valid[:, None, None], factor @ factor.transpose(-1, -2), self.p0)
            self.fallback[active] = ~valid
            self.covariance_repaired[active] = repaired
            self.innovation[active] = torch.where(valid[:, None], innovation, torch.zeros_like(innovation))
        self.initialized.fill_(True)
        self.previous_drone_velocity.copy_(current_vr)
        self.update_count += 1
        self.fallback_count += self.fallback.to(torch.int64)

    def preview_velocity(self, offsets_s: torch.Tensor) -> torch.Tensor:
        """Return conditional mean velocity, with shape (num_envs, num_offsets)."""
        if not isinstance(offsets_s, torch.Tensor) or offsets_s.ndim != 1 or offsets_s.numel() == 0 or offsets_s.is_complex():
            raise ValueError("ARJ offsets_s must be a nonempty real 1-D tensor.")
        offsets = offsets_s.to(device=self.device, dtype=torch.float64)
        if not torch.isfinite(offsets).all() or torch.any(offsets < 0):
            raise ValueError("ARJ offsets_s must be finite and nonnegative.")
        if not bool(self.initialized.all()):
            raise RuntimeError("ARJ preview requires a current measurement after reset.")
        z = self.cfg.lambda_j * offsets
        # t^2 * (z + exp(-z) - 1)/z^2, using the Taylor limit near zero.
        small = z.abs() < 1e-3
        safe_z = torch.where(small, torch.ones_like(z), z)
        coefficient = torch.where(small, 0.5 - z / 6 + z.square() / 24 - z**3 / 120 + z**4 / 720,
                                  (safe_z + torch.expm1(-safe_z)) / safe_z.square())
        velocity = self.state[:, 3, None] + self.state[:, 4, None] * offsets + self.state[:, 5, None] * offsets.square() * coefficient
        result = velocity.to(dtype=torch.float32)
        if not torch.isfinite(result).all():
            raise ValueError("ARJ preview is not representable as finite float32 velocity.")
        return result

    def get_state(self) -> dict[str, torch.Tensor]:
        return {
            "policy_arj_human_state": self.state[:, 3:],
            "policy_arj_covariance_diag": self.covariance.diagonal(dim1=-2, dim2=-1),
            "policy_arj_innovation": self.innovation,
            "policy_arj_fallback": self.fallback,
            "policy_arj_fallback_count": self.fallback_count,
            "policy_arj_covariance_repaired": self.covariance_repaired,
            "policy_arj_update_count": self.update_count,
        }

    def to(self, device: str | torch.device):
        self.device = torch.device(device)
        for name, value in vars(self).items():
            if isinstance(value, torch.Tensor):
                setattr(self, name, value.to(self.device))
        return self
