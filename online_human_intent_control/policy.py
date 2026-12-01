"""Compose unchanged estimators and hover control with reference-sanitized NMPC."""

from __future__ import annotations

from collections.abc import Sequence
import time

import numpy as np
import torch

try:
    from ..baselines.base_policy import BasePolicy, BasePolicyCfg
    from ..refine_offline_human_intent_estimation.methods.position import RollingMean, steps
    from ..refine_offline_human_intent_estimation.registry import create
except ImportError:
    from baselines.base_policy import BasePolicy, BasePolicyCfg
    from refine_offline_human_intent_estimation.methods.position import RollingMean, steps
    from refine_offline_human_intent_estimation.registry import create

from .observations import ObservationAdapter, current_human_extras, numpy_copy
from .scheduling import TargetScheduleCfg, TargetScheduler
from .velocity_weighting import VelocityWeightCfg, VelocityWeightScheduler


class OnlineIntentPolicy(BasePolicy):
    """Call observe_transition exactly once after each act, before partial reset."""

    def __init__(self, nmpc, hover, *, method: str, spec: dict,
                 schedule_cfg: TargetScheduleCfg, raw_observation_fields: Sequence[str], step_dt: float,
                 estimator_workers: int = 1, velocity_weighting: VelocityWeightCfg | None = None):
        super().__init__(BasePolicyCfg(name="online_human_intent"), nmpc.num_envs, nmpc.device)
        self.nmpc, self.hover, self.method = nmpc, hover, method
        if hover.num_envs != self.num_envs or hover.device != self.device:
            raise ValueError("Hover and NMPC must share device and batch size")
        legacy = ("pb", "vb", "ab", "theta", "omega", "alpha", "drz", "vrz", "arz", "pg", "a_prev")
        if tuple(raw_observation_fields[:11]) != legacy:
            raise ValueError("The legacy 11-D observation prefix must remain unchanged")
        self.step_dt = step_dt
        self.adapter = ObservationAdapter(tuple(raw_observation_fields))
        if estimator_workers > 1:
            from .parallel_estimation import ParallelEstimator
            self.estimator = ParallelEstimator(method, self.num_envs, step_dt, spec, estimator_workers)
        else:
            self.estimator = create(method, self.num_envs, step_dt, spec)
        self.scheduler = TargetScheduler(schedule_cfg, self.num_envs, step_dt)
        self.pending_before = None
        self.robot_observation = None
        self.reference = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.act_wall_time = 0.0
        self.weight_scheduler = (VelocityWeightScheduler(velocity_weighting, self.num_envs, step_dt)
                                 if velocity_weighting is not None else None)
        self.window_squares = None
        if method == "window_average" and self.weight_scheduler is not None:
            self.window_squares = RollingMean(steps(spec["seconds"], step_dt), self.num_envs)
        self.audit_enabled = velocity_weighting is not None and velocity_weighting.audit
        self.audit_summary = {"steps": 0, "max_command_error": 0., "max_delay_error": 0.,
                              "history_preserved": True, "enabled": self.audit_enabled}
        self.audit_expected = None

    def reset(self, env_ids=None):
        ids = self._env_ids_tensor(env_ids)
        if self.pending_before is not None:
            raise RuntimeError("Consume the terminal transition before resetting policy state")
        numpy_ids = numpy_copy(ids).astype(np.int64)
        self.nmpc.reset(ids)
        self.hover.reset(ids)
        self.estimator.reset(numpy_ids)
        self.scheduler.reset(numpy_ids)
        self.reference[ids] = 0.
        if self.window_squares is not None:
            self.window_squares.reset(numpy_ids)
        if self.weight_scheduler is not None:
            self.weight_scheduler.reset(numpy_ids)

    @torch.no_grad()
    def act(self, observations, extras=None) -> torch.Tensor:
        if self.pending_before is not None:
            raise RuntimeError("observe_transition is required between actions")
        started = time.perf_counter()
        raw = self._extract_policy_observation(observations)
        # Sanitize again at the policy boundary even if the runner already did so.
        safe = self.adapter.robot_observation(raw)
        before = self.adapter.before(safe)
        target, mask = self.scheduler.reference(before[:, 0])
        self.robot_observation = self.adapter.robot_observation(safe, target)
        self.reference.copy_(torch.as_tensor(target, dtype=torch.float32, device=self.device))
        clean_extras = None
        if self.nmpc.cfg.human_motion.enabled:
            if not isinstance(extras, dict) or "human_motion" not in extras:
                raise ValueError("Current measured human_motion.velocity_z is required")
            clean_extras = current_human_extras(extras["human_motion"]["velocity_z"])
        # Draw the full batch every step; unused hover candidates never enter NMPC history.
        external = self.hover.act(safe)
        weight_args = {}
        if self.weight_scheduler is not None:
            weights = self.weight_scheduler.select(mask)
            weight_args["command_weight"] = torch.as_tensor(weights[:, None], device=self.device, dtype=torch.float32)
        if self.audit_enabled:
            previous = self.nmpc.state_predictor.command_z.clone()
            pending = self.nmpc.state_predictor.get_pending_commands()
        action = self.nmpc.act(self.robot_observation, clean_extras,
            control_mask=torch.as_tensor(mask, dtype=torch.bool, device=self.device),
            external_actions=external, **weight_args)
        if self.audit_enabled:
            predictor = self.nmpc.state_predictor
            expected = previous + action
            if predictor.max_velocity > 0:
                expected = expected.clamp(-predictor.max_velocity, predictor.max_velocity)
            if not torch.allclose(expected, predictor.command_z, atol=1e-6, rtol=0):
                raise RuntimeError("Velocity audit: predictor command differs from submitted action")
            updated = predictor.get_pending_commands()
            if len(pending):
                if not torch.equal(updated[:-1], pending[1:]) or not torch.equal(updated[-1], predictor.command_z):
                    self.audit_summary["history_preserved"] = False
                    raise RuntimeError("Velocity audit: historical commands changed or incorrect enqueue")
                delayed = pending[0]
            else:
                delayed = expected
            self.audit_expected = (expected[:, 0].clone(), delayed[:, 0].clone())
            self.audit_queue_before = pending.permute(1, 0, 2).clone()
            self.audit_queue_after = updated.permute(1, 0, 2).clone()
        self.pending_before = before
        self.act_wall_time = time.perf_counter() - started
        return action

    def observe_transition(self, pb_after: torch.Tensor, human_velocity_after: torch.Tensor) -> dict[str, np.ndarray]:
        """Use pre-action state and pre-autoreset terminal measurements, never next_obs."""
        if self.pending_before is None:
            raise RuntimeError("No pending action to observe")
        started = time.perf_counter()
        sample = self.adapter.transition(self.pending_before, pb_after, human_velocity_after)
        estimate = self.estimator.update(sample)
        if not np.isfinite(estimate.raw).all():
            raise ValueError("Estimator produced nonfinite raw values")
        self.scheduler.publish(estimate.estimate)
        timestamp = self.scheduler.steps * self.step_dt
        window_diagnostics = {}
        if self.window_squares is not None:
            second = self.window_squares.update(sample.pb_after**2, sample.active)
            variance = second - np.square(estimate.raw)
            self.weight_diagnostics = {"window_variance": variance}
            self.weight_scheduler.publish_variance(variance, timestamp)
            window_diagnostics = {
                "window_count": np.minimum(self.window_squares.count, len(self.window_squares.buffer)),
                "window_mean": estimate.raw.copy(), "window_variance": self.weight_scheduler.variance.copy(),
                "window_std": np.sqrt(self.weight_scheduler.variance),
            }
        elif self.weight_scheduler is not None:
            self.weight_diagnostics = estimate.diagnostics
            self.weight_scheduler.publish(estimate.diagnostics, timestamp)
        self.pending_before = None
        elapsed = time.perf_counter() - started
        result = {"estimate": estimate.estimate.copy(), "estimate_raw": estimate.raw.copy(),
                  "estimate_time_s": self.scheduler.steps * self.step_dt,
                  "estimator_wall_time": np.full(self.num_envs, elapsed)}
        result.update(window_diagnostics)
        result.update({"posterior_" + key: np.asarray(value).copy()
                       for key, value in estimate.diagnostics.items()
                       if key in ("quantiles", "statistics", "mean", "covariance")})
        return result

    def audit_transition(self, step):
        """Read pre-autoreset snapshots only; labels never enter the controller."""
        if not self.audit_enabled:
            return
        for key in ("pb", "vb", "theta", "omega", "drz", "vrz", "human_vel_z",
                    "command_z", "delayed_command_z", "executed_command_z"):
            if not torch.isfinite(step[key]).all():
                raise ValueError(f"Velocity audit: nonfinite physical transition {key}")
        for key, expected, name in zip(("command_z", "delayed_command_z"), self.audit_expected,
                                      ("max_command_error", "max_delay_error")):
            error = float(torch.max(torch.abs(step[key].reshape(-1)-expected)))
            self.audit_summary[name] = max(self.audit_summary[name], error)
            if error > 1e-6:
                raise RuntimeError(f"Velocity audit: {key} mismatch {error:g}")
        self.audit_summary["steps"] += 1

    def get_state(self) -> dict[str, torch.Tensor]:
        state = {"policy_robot_target": self.reference,
                 "policy_control_active": torch.as_tensor(self.scheduler.active, device=self.device).clone(),
                 "policy_phase": torch.as_tensor(self.scheduler.active.astype(np.int64), device=self.device),
                 "policy_act_wall_time": torch.full((self.num_envs,), self.act_wall_time, device=self.device),
                 **self.nmpc.get_state(),
                 **{"hover_candidate_" + key: value for key, value in self.hover.get_state().items()}}
        for key, value in {"estimate": self.scheduler.latest,
                           "activation_time_s": self.scheduler.activation_time,
                           "reference_update_time_s": self.scheduler.reference_update_time,
                           "time_s": self.scheduler.steps * self.step_dt}.items():
            state["policy_" + key] = torch.as_tensor(value.copy(), device=self.device, dtype=torch.float32)
        if self.weight_scheduler is not None:
            weight_state = self.weight_scheduler.state()
            if self.window_squares is not None:
                weight_state["window_variance"] = weight_state.pop("goal_variance")
                weight_state["window_std"] = weight_state.pop("goal_std")
                del weight_state["quantiles"], weight_state["width90"]
            state.update({"policy_velocity_weight_" + key: torch.as_tensor(value, device=self.device)
                          for key, value in weight_state.items()})
        if self.audit_enabled and self.audit_expected is not None:
            state["policy_velocity_weight_queue_before"] = self.audit_queue_before
            state["policy_velocity_weight_queue_after"] = self.audit_queue_after
        return state

    def close(self):
        if hasattr(self.estimator, "close"):
            self.estimator.close()
        self.nmpc.close()

    def to(self, device):
        if torch.device(device) != self.device:
            raise ValueError("Construct OnlineIntentPolicy on its destination device")
        return self
