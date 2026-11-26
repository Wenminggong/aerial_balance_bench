"""Known-target NMPC reference group, with no intent estimator or hover period."""
from __future__ import annotations

import time
import numpy as np
import torch

try:
    from ..baselines.base_policy import BasePolicy, BasePolicyCfg
except ImportError:
    from baselines.base_policy import BasePolicy, BasePolicyCfg
from .observations import current_human_extras, numpy_copy


class KnownGoalPolicy(BasePolicy):
    knows_goal = True

    def __init__(self, nmpc, *, raw_observation_fields, step_dt):
        super().__init__(BasePolicyCfg(name="known_goal_nmpc"), nmpc.num_envs, nmpc.device)
        self.nmpc, self.step_dt = nmpc, step_dt
        self.fields = tuple(raw_observation_fields)
        self.goal_index = self.fields.index("pg")
        self.episode_steps = np.zeros(self.num_envs, dtype=np.int64)
        self.reference = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.robot_observation = self.pending_before = None
        self.act_wall_time = 0.

    def reset(self, env_ids=None):
        if self.pending_before is not None:
            raise RuntimeError("Consume the terminal transition before reset")
        ids = self._env_ids_tensor(env_ids)
        self.nmpc.reset(ids)
        self.episode_steps[numpy_copy(ids).astype(np.int64)] = 0
        self.reference[ids] = 0.

    @torch.no_grad()
    def act(self, observations, extras=None):
        if self.pending_before is not None:
            raise RuntimeError("Consume the previous transition before acting")
        started = time.perf_counter()
        raw = self._extract_policy_observation(observations)
        if raw.shape != (self.num_envs, len(self.fields)) or not torch.isfinite(raw).all():
            raise ValueError("Invalid known-target observation")
        self.robot_observation = raw.detach().clone()
        self.reference.copy_(raw[:, self.goal_index])
        clean = current_human_extras(extras["human_motion"]["velocity_z"])
        action = self.nmpc.act(self.robot_observation, clean)
        self.pending_before = numpy_copy(raw[:, :11])
        self.act_wall_time = time.perf_counter() - started
        return action

    def observe_transition(self, pb_after, human_velocity_after):
        """Validate the terminal sample and advance clocks; do not infer a goal."""
        if self.pending_before is None:
            raise RuntimeError("No pending action")
        if not torch.isfinite(pb_after).all() or not torch.isfinite(human_velocity_after).all():
            raise ValueError("Nonfinite transition measurement")
        self.episode_steps += 1
        self.pending_before = None
        # Shared archive schema calls this timestamp estimate_time_s. The estimate
        # itself remains missing (NaN), explicitly meaning not applicable here.
        return {"estimate_time_s": self.episode_steps * self.step_dt,
                "estimator_wall_time": np.zeros(self.num_envs)}

    def get_state(self):
        zeros = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        return {**self.nmpc.get_state(), "policy_robot_target": self.reference,
                "policy_control_active": torch.ones(self.num_envs, device=self.device, dtype=torch.bool),
                "policy_activation_time_s": zeros, "policy_reference_update_time_s": zeros.clone(),
                "policy_time_s": torch.as_tensor(self.episode_steps * self.step_dt, device=self.device, dtype=torch.float32),
                "policy_act_wall_time": torch.full((self.num_envs,), self.act_wall_time, device=self.device)}

    def close(self):
        self.nmpc.close()

    def to(self, device):
        if torch.device(device) != self.device:
            raise ValueError("Construct KnownGoalPolicy on its destination device")
        return self
