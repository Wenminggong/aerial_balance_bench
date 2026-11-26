"""Causal, stateful output protection; this never changes the RLS update."""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from .base import RawEstimate, steps


GATE_REASONS = {
    1: "raw_numerically_invalid", 2: "small_or_nonfinite_denominator",
    4: "raw_outside_bounds", 8: "denominator_sign_change",
    16: "warmup", 32: "awaiting_confirmation",
}
GUARD_FIELDS = {
    "gate_reason": np.uint8, "accepted": bool, "holding": bool,
    "startup_fallback": bool, "rate_limited": bool,
    "hold_seconds": np.float64, "has_accepted": bool,
}


@dataclass(frozen=True)
class GuardConfig:
    enabled: bool = True
    denominator_enter: float = 0.04
    denominator_exit: float = 0.02
    confirmation_seconds: float = 0.1
    warmup_seconds: float = 0.25
    smoothing_seconds: float = 0.4
    max_rate: float | None = 0.4

    def __post_init__(self):
        if not isinstance(self.enabled, bool):
            raise ValueError("output_guard.enabled must be boolean")
        values = {k: v for k, v in asdict(self).items() if k != "enabled" and v is not None}
        if any(isinstance(v, bool) or not isinstance(v, (float, int))
               or not np.isfinite(v) for v in values.values()):
            raise ValueError("Output guard parameters must be finite numbers")
        if not 0 < self.denominator_exit <= self.denominator_enter:
            raise ValueError("Require 0 < denominator_exit <= denominator_enter")
        if self.confirmation_seconds <= 0 or (self.max_rate is not None and self.max_rate <= 0):
            raise ValueError("Confirmation duration and max_rate must be positive")
        if self.warmup_seconds < 0 or self.smoothing_seconds < 0:
            raise ValueError("Warmup and smoothing durations cannot be negative")

    @classmethod
    def from_dict(cls, value: dict) -> GuardConfig:
        if not isinstance(value, dict) or set(value) - set(cls.__dataclass_fields__):
            raise ValueError("Unknown output_guard fields or invalid configuration")
        return cls(**value)


class OutputGuard:
    """Reject unreliable ratios, hold, then smooth and slew-limit accepted targets.

    A positive or negative fitted slope can pass after confirmation. Sign changes
    close the gate, but are not interpreted as proof that one sign is physical.
    """
    def __init__(self, batch_size: int, dt: float, bounds, config: GuardConfig):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")
        self.bounds = np.asarray(bounds, dtype=float)
        if (self.bounds.shape != (2,) or not np.isfinite(self.bounds).all()
                or self.bounds[0] >= self.bounds[1]):
            raise ValueError("Invalid output bounds")
        self.config, self.dt = config, dt
        self.confirmation_steps = steps(config.confirmation_seconds, dt)
        self.warmup_steps = int(np.ceil(config.warmup_seconds / dt - 1e-9))
        self.gain = -np.expm1(-dt / config.smoothing_seconds) if config.smoothing_seconds else 1.0
        self.output = np.zeros(batch_size)
        self.initialized = np.zeros(batch_size, dtype=bool)
        self.has_accepted = np.zeros(batch_size, dtype=bool)
        self.open = np.zeros(batch_size, dtype=bool)
        self.previous_sign = np.zeros(batch_size)
        self.streak = np.zeros(batch_size, dtype=np.int64)
        self.count = np.zeros(batch_size, dtype=np.int64)
        self.hold_seconds = np.zeros(batch_size)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        for key in ("output", "initialized", "has_accepted", "open", "previous_sign",
                    "streak", "count", "hold_seconds"):
            getattr(self, key)[ids] = 0

    def update(self, raw: RawEstimate, fallback: np.ndarray, active: np.ndarray) -> dict:
        if raw.denominator is None:
            raise ValueError("Output guard requires a normalized model denominator")
        if not np.isfinite(fallback[active]).all():
            raise ValueError("Active fallback values must be finite")
        initial = active & ~self.initialized
        fallback_bounded = np.clip(fallback, *self.bounds)
        self.output[initial] = fallback_bounded[initial]
        self.initialized[active] = True
        self.count += active
        reason = np.zeros(len(active), dtype=np.uint8)
        finite = np.isfinite(raw.value) & np.isfinite(raw.denominator)
        reason[(raw.reason != 0) | ~finite] |= 1
        threshold = np.where(self.open, self.config.denominator_exit, self.config.denominator_enter)
        reason[(np.abs(raw.denominator) < threshold) | ~np.isfinite(raw.denominator)] |= 2
        reason[(raw.value < self.bounds[0]) | (raw.value > self.bounds[1])] |= 4
        sign = np.where(np.isfinite(raw.denominator), np.sign(raw.denominator), 0)
        flipped = (self.previous_sign != 0) & (sign != self.previous_sign)
        reason[flipped] |= 8
        reason[self.count < self.warmup_steps] |= 16
        eligible = active & (reason == 0)
        self.streak[active] = np.where(eligible[active], self.streak[active] + 1, 0)
        accepted = eligible & (self.open | (self.streak >= self.confirmation_steps))
        reason[eligible & ~accepted] |= 32
        self.open[active] = accepted[active]
        self.previous_sign[active] = sign[active]

        # Before the first accepted model output, use the common causal average.
        # Afterwards, rejected samples hold the actual previous published output.
        startup = active & ~self.has_accepted & ~accepted
        holding = active & self.has_accepted & ~accepted
        target = np.where(accepted, raw.value, np.where(startup, fallback_bounded, self.output))
        delta = self.gain * (target - self.output)
        rate = getattr(self, "rate_override", self.config.max_rate)
        limit = np.inf if rate is None else rate * self.dt
        rate_limited = active & ~initial & (np.abs(delta) > limit)
        candidate = self.output + np.clip(delta, -limit, limit)
        clipped = active & (((candidate < self.bounds[0]) | (candidate > self.bounds[1]))
                            | ((initial | startup) & (fallback_bounded != fallback)))
        moving = active & ~initial
        self.output[moving] = np.clip(candidate[moving], *self.bounds)
        self.has_accepted |= accepted
        self.hold_seconds[active] = np.where(holding[active], self.hold_seconds[active] + self.dt, 0)
        reason[~active] = 0
        return {"estimate": self.output.copy(), "clipped": clipped, "gate_reason": reason,
                "accepted": accepted, "holding": holding, "startup_fallback": startup,
                "rate_limited": rate_limited, "hold_seconds": self.hold_seconds.copy(),
                "has_accepted": self.has_accepted.copy()}

