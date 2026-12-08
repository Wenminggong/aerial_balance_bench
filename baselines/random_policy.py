"""Goal-independent hover jitter with episode-wise OU parameter sampling."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from numbers import Integral, Real

import torch

try:
    from .base_policy import BasePolicy, BasePolicyCfg, ObservationIndex
except ImportError:  # Script-style imports.
    from base_policy import BasePolicy, BasePolicyCfg, ObservationIndex


def _finite_number(value, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    value = float(value)
    if value < 0 or (positive and value == 0):
        raise ValueError(f"{name} must be {'positive' if positive else 'nonnegative'}")
    return value


@dataclass
class RandomPolicyCfg(BasePolicyCfg):
    """OU std is stationary velocity std, not diffusion intensity."""

    name: str = "random_hover"
    ou_theta_range: tuple[float, float] = (1.5, 2.5)
    ou_std_range: tuple[float, float] = (0.020, 0.030)
    height_kp: float = 1.0
    max_velocity: float = 0.05
    max_acc: float = 0.5
    seed: int | None = None

    def __post_init__(self):
        for name in ("ou_theta_range", "ou_std_range"):
            interval = getattr(self, name)
            if not isinstance(interval, (list, tuple)) or len(interval) != 2:
                raise ValueError(f"{name} must contain exactly two finite numbers")
            low, high = (_finite_number(v, name, positive=name == "ou_theta_range") for v in interval)
            if low > high:
                raise ValueError(f"{name} lower bound must not exceed upper bound")
            setattr(self, name, (low, high))
        self.height_kp = _finite_number(self.height_kp, "height_kp")
        self.max_velocity = _finite_number(self.max_velocity, "max_velocity", positive=True)
        self.max_acc = _finite_number(self.max_acc, "max_acc", positive=True)
        if self.seed is not None:
            if isinstance(self.seed, bool) or not isinstance(self.seed, Integral) or not 0 <= self.seed < 2**63 - 2:
                raise ValueError("random_policy.seed must be null or an integer in [0, 2**63 - 3]")
            self.seed = int(self.seed)

    @classmethod
    def from_dict(cls, values: Mapping) -> RandomPolicyCfg:
        if not isinstance(values, Mapping):
            raise ValueError("random_policy must be a mapping")
        unknown = set(values) - {field.name for field in fields(cls) if field.name != "name"}
        if unknown:
            raise ValueError(f"Unknown field(s) in random_policy: {', '.join(sorted(unknown))}")
        return cls(**values)


def resolve_random_policy_cfg(
    cfg: RandomPolicyCfg, *, interface_name: str, interface_max_velocity: float,
    interface_max_acc: float, env_seed: int,
) -> RandomPolicyCfg:
    """Resolve shared limits before constructing the environment's action space."""
    if interface_name != "velocity":
        raise ValueError("RandomPolicy only supports the velocity interface")
    velocity = _finite_number(interface_max_velocity, "velocity_interface.max_velocity")
    acceleration = _finite_number(interface_max_acc, "velocity_interface.max_acc", positive=True)
    return replace(
        cfg,
        max_velocity=min(cfg.max_velocity, velocity) if velocity > 0 else cfg.max_velocity,
        max_acc=min(cfg.max_acc, acceleration),
        seed=env_seed if cfg.seed is None else cfg.seed,
    )


class RandomPolicy(BasePolicy):
    """Exact OU innovations and height feedback, returning velocity increments.

    Construct on the target device and call reset alongside environment resets.
    All stochastic state is private; partial resets never advance the noise RNG.
    """

    _DYNAMIC_FIELDS = (
        "ou_noise", "height_error", "height_feedback", "raw_velocity_target",
        "velocity_target", "command_velocity", "velocity_increment", "command_acceleration",
    )

    def __init__(
        self, cfg: RandomPolicyCfg, num_envs: int, device: str | torch.device,
        step_dt: float, *, env_seed: int = 666, interface_name: str = "velocity",
    ):
        if interface_name != "velocity":
            raise ValueError("RandomPolicy only supports the velocity interface")
        cfg = replace(cfg, seed=env_seed if cfg.seed is None else cfg.seed)
        super().__init__(cfg, num_envs, device)
        if self.num_envs < 1:
            raise ValueError("num_envs must be positive")
        self.step_dt = _finite_number(step_dt, "step_dt", positive=True)
        self.delta_velocity_limit = cfg.max_acc * self.step_dt
        self.parameter_generator = torch.Generator(device=self.device).manual_seed(cfg.seed + 1)
        self.noise_generator = torch.Generator(device=self.device).manual_seed(cfg.seed + 2)
        for name in ("ou_theta", "ou_std", "ou_decay", "ou_innovation_std", *self._DYNAMIC_FIELDS):
            setattr(self, name, torch.zeros((self.num_envs, 1), device=self.device, dtype=torch.float32))
        self.velocity_clipped = torch.zeros((self.num_envs, 1), device=self.device, dtype=torch.bool)
        self.acceleration_clipped = torch.zeros_like(self.velocity_clipped)
        self.reset()

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None):
        ids = self._env_ids_tensor(env_ids).reshape(-1)
        if ids.numel() == 0:
            return
        for name in ("ou_theta", "ou_std"):
            low, high = getattr(self.cfg, name + "_range")
            samples = torch.rand((ids.numel(), 1), generator=self.parameter_generator,
                                 device=self.device, dtype=torch.float32)
            getattr(self, name)[ids] = low + (high - low) * samples
        exponent = -self.ou_theta[ids] * self.step_dt
        self.ou_decay[ids] = torch.exp(exponent)
        # expm1 avoids cancellation for small theta * dt.
        self.ou_innovation_std[ids] = self.ou_std[ids] * torch.sqrt(-torch.expm1(2.0 * exponent))
        for name in self._DYNAMIC_FIELDS:
            getattr(self, name)[ids] = 0
        self.velocity_clipped[ids] = False
        self.acceleration_clipped[ids] = False

    @torch.no_grad()
    def act(self, observations: dict[str, torch.Tensor] | torch.Tensor, extras: dict | None = None, *,
            ou_velocity: torch.Tensor | None = None) -> torch.Tensor:
        """Optionally replay the exogenous OU velocity before live height feedback."""
        obs = self._extract_policy_observation(observations)
        if obs.ndim != 2 or obs.shape[0] != self.num_envs or obs.shape[1] <= ObservationIndex.DRZ:
            raise ValueError("Expected a batched policy observation containing drz")
        if ou_velocity is None:
            noise = torch.randn((self.num_envs, 1), generator=self.noise_generator,
                                device=self.device, dtype=torch.float32)
            self.ou_noise.mul_(self.ou_decay).add_(self.ou_innovation_std * noise)
        else:
            if ou_velocity.shape not in ((self.num_envs,), (self.num_envs, 1)):
                raise ValueError("ou_velocity requires one value per environment")
            self.ou_noise.copy_(ou_velocity.reshape(self.num_envs, 1))
        self.height_error.copy_(obs[:, ObservationIndex.DRZ:ObservationIndex.DRZ + 1])
        self.height_feedback.copy_(-self.cfg.height_kp * self.height_error)
        self.raw_velocity_target.copy_(self.ou_noise + self.height_feedback)
        self.velocity_target.copy_(self.raw_velocity_target.clamp(-self.cfg.max_velocity, self.cfg.max_velocity))
        self.velocity_clipped.copy_(self.raw_velocity_target.abs() > self.cfg.max_velocity)
        desired_delta = self.velocity_target - self.command_velocity
        self.acceleration_clipped.copy_(desired_delta.abs() > self.delta_velocity_limit)
        self.velocity_increment.copy_(desired_delta.clamp(-self.delta_velocity_limit, self.delta_velocity_limit))
        self.command_velocity.add_(self.velocity_increment)
        self.command_acceleration.copy_(self.velocity_increment / self.step_dt)
        # Own the returned tensor: reset/next act must not mutate the submitted action.
        return self.velocity_increment.clone()

    def get_state(self) -> dict[str, torch.Tensor]:
        """Live buffers; runners must snapshot before resetting the policy."""
        return {name: getattr(self, name).squeeze(-1) for name in
                ("ou_theta", "ou_std", *self._DYNAMIC_FIELDS, "velocity_clipped", "acceleration_clipped")}

    def to(self, device: str | torch.device):
        if torch.device(device) != self.device:
            raise ValueError("Construct RandomPolicy on the destination device; RNG streams cannot migrate")
        return self
