"""NMPC wrapper: target-only substitution and explicit post-action observations."""

from __future__ import annotations

import time

import numpy as np
import torch

try:
    from ...baselines.base_policy import BasePolicy, BasePolicyCfg
except ImportError:
    from baselines.base_policy import BasePolicy, BasePolicyCfg
from ..observations import ObservationAdapter, current_human_extras, numpy_copy
from .state_machine import ActiveStateMachine, Phase


class ActiveDirectionalPolicy(BasePolicy):
    def __init__(self, nmpc, machine: ActiveStateMachine, raw_observation_fields):
        super().__init__(BasePolicyCfg(name="active_directional"), nmpc.num_envs, nmpc.device)
        self.nmpc, self.machine = nmpc, machine
        self.adapter = ObservationAdapter(tuple(raw_observation_fields))
        self.pending_before = None
        self.act_wall_time = 0.
        self.audit_enabled = True
        self.audit_expected = None
        self.audit_summary = {"steps": 0, "history_preserved": True, "max_command_error": 0., "max_delay_error": 0.}
        self.robot_observation = None

    def reset(self, env_ids=None):
        if self.pending_before is not None:
            raise RuntimeError("Consume the physical transition before policy reset")
        ids = self._env_ids_tensor(env_ids)
        self.nmpc.reset(ids)
        self.machine.reset(numpy_copy(ids))

    def act(self, observations, extras=None):
        if self.pending_before is not None:
            raise RuntimeError("Missing post-action feedback")
        started = time.perf_counter()
        raw = self._extract_policy_observation(observations)
        self.machine.prepare(numpy_copy(raw[:, self.adapter.index["pb"]]))
        self.robot_observation = self.adapter.robot_observation(raw, self.machine.query)
        if extras is None or "human_motion" not in extras:
            raise ValueError("Measured human velocity is required")
        clean = current_human_extras(extras["human_motion"]["velocity_z"])
        predictor = self.nmpc.state_predictor
        previous = predictor.command_z.clone()
        pending = predictor.get_pending_commands().clone()
        action = self.nmpc.act(self.robot_observation, clean)
        if action.shape != (self.num_envs, 1) or action.dtype != torch.float32 or action.device != self.device:
            raise RuntimeError("Invalid NMPC action contract")
        expected = previous + action
        if predictor.max_velocity > 0:
            expected = expected.clamp(-predictor.max_velocity, predictor.max_velocity)
        if not torch.allclose(expected, predictor.command_z, atol=1e-6, rtol=0):
            raise RuntimeError("Incremental command discontinuity")
        updated = predictor.get_pending_commands()
        if len(pending) and (not torch.equal(updated[:-1], pending[1:])
                             or not torch.equal(updated[-1], predictor.command_z)):
            self.audit_summary["history_preserved"] = False
            raise RuntimeError("Delay queue changed across target switch")
        delayed = pending[0] if len(pending) else expected
        self.audit_expected = (expected[:, 0].clone(), delayed[:, 0].clone())
        self.pending_before = self.adapter.before(self.robot_observation)
        self.act_wall_time = time.perf_counter() - started
        return action

    def audit_transition(self, step):
        # No task label is read here or passed to the inference boundary.
        for key, expected, metric in zip(("command_z", "delayed_command_z"), self.audit_expected,
                                        ("max_command_error", "max_delay_error")):
            error = float(torch.max(torch.abs(step[key].reshape(-1) - expected)))
            self.audit_summary[metric] = max(error, self.audit_summary[metric])
            if not np.isfinite(error) or error > 1e-6:
                raise RuntimeError(f"Command audit failed: {key}: {error}")
        self.audit_summary["steps"] += 1

    def observe_feedback(self, *, ball_position, ball_velocity, beam_angle, angular_velocity,
                         human_velocity, solver_status, fallback, valid_mask):
        """Only post-step measurements and the corresponding action's status enter here."""
        if self.pending_before is None:
            raise RuntimeError("No pending action")
        started = time.perf_counter()
        samples = np.column_stack([numpy_copy(v).reshape(-1) for v in
            (ball_position, ball_velocity, beam_angle, angular_velocity, human_velocity)]).astype(np.float64)
        valid = (np.asarray(valid_mask, dtype=bool) & (np.asarray(solver_status).reshape(-1) == 0)
                 & (np.asarray(fallback).reshape(-1) == 0))
        if samples.shape != (self.num_envs, 5) or valid.shape != (self.num_envs,):
            raise ValueError("Feedback batch shape mismatch")
        self.machine.observe(samples, valid)
        self.pending_before = None
        summary = self.machine.summaries()
        elapsed = time.perf_counter() - started
        return {"estimate": summary["median"], "estimate_time_s": self.machine.time.copy(),
                "estimator_wall_time": np.full(self.num_envs, elapsed),
                **{"active_" + key: value for key, value in summary.items()},
                "active_localized": self.machine.localized.copy(), "active_phase": self.machine.phase.copy(),
                "active_query_count": self.machine.query_id.copy()}

    def finish_episodes(self, ids, terminated):
        for i in ids:
            self.machine.finish([i], "terminated" if terminated[i] else "horizon")

    def get_state(self):
        def tensor(x):
            return torch.as_tensor(np.asarray(x).copy(), device=self.device)
        return {**self.nmpc.get_state(), "policy_robot_target": tensor(self.machine.query),
                "policy_time_s": tensor(self.machine.time), "policy_phase": tensor(self.machine.phase),
                "policy_control_active": torch.ones(self.num_envs, device=self.device, dtype=torch.bool),
                "policy_act_wall_time": torch.full((self.num_envs,), self.act_wall_time, device=self.device),
                "policy_active_query_id": tensor(self.machine.query_id)}

    def close(self):
        self.nmpc.close()
