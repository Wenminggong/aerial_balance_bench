"""First non-finite physics substep, before observations, statistics or autoreset."""
from __future__ import annotations

from collections import deque
from pathlib import Path

import torch

from .storage import write_json


class PhysicsMonitor:
    def __init__(self, directory: Path, mode: str = "raise"):
        if mode not in ("raise", "isolate"):
            raise ValueError("Unknown physics failure mode")
        self.directory = directory
        self.mode = mode
        self.step = 0
        self.event_count = 0
        self.failed_ids: set[int] = set()
        self.recent_commands = deque(maxlen=3)
        self.previous_substep = None
        self.actuation = {}

    def record_actuation(self, throttle, forces, torques):
        self.actuation = {"throttle_command": throttle, "applied_forces_body_N": forces,
                          "applied_torques_body_Nm": torques}

    def begin_step(self, step: int):
        self.step = step
        self.failed_ids.clear()

    def after_episode_reset(self, env_ids):
        if self.previous_substep is not None:
            self.previous_substep[2][env_ids] = torch.nan

    def observe(self, env, substep: int):
        robot = env.drone_rope_plank.data
        fields = {"joint_pos": robot.joint_pos, "joint_vel": robot.joint_vel,
                  "drone_state": robot.body_state_w[:, env.drone_body_ids[0]],
                  "ball_state": env.ball.data.root_state_w}
        snapshot = torch.cat(tuple(fields.values()), dim=1)
        invalid = ~torch.isfinite(snapshot).all(dim=1)
        previous = self.previous_substep
        self.previous_substep = (self.step, substep, snapshot)
        if not invalid.any():
            return
        ids = invalid.nonzero().flatten()
        rows = []
        for i in ids.tolist():
            bad = {name: (~torch.isfinite(value[i])).nonzero().flatten().tolist()
                   for name, value in fields.items() if not torch.isfinite(value[i]).all()}
            previous_state = None
            if previous is not None and torch.isfinite(previous[2][i]).all():
                parts = previous[2][i].split([field.shape[1] for field in fields.values()])
                previous_state = {"control_step": previous[0], "physics_substep": previous[1],
                                  **{key: part.tolist() for key, part in zip(fields, parts)}}
            rows.append({"env_id": i, "invalid_components": bad, "previous_substep": previous_state,
                         "last_boundary_pb": env.pb[i].item(), "last_boundary_theta": env.theta[i].item(),
                         "action": env.control_interface.last_action[i].item(),
                         "executed_velocity": env.control_interface.executed_velocity[i].tolist(),
                         "actuation_before_integration": {key: value[i].tolist() for key, value in self.actuation.items()},
                         "actuation_finite": (all(torch.isfinite(value[i]).all() for value in self.actuation.values())
                                              if self.actuation else None),
                         "previous_commands": [{name: values[i].item() for name, values in frame.items()}
                                               for frame in self.recent_commands],
                         "raw_state": {name: value[i].tolist() for name, value in fields.items()}})
        message = f"Non-finite physics state at control step {self.step}, substep {substep}, envs {ids.tolist()}"
        event = {"error": message, "control_step": self.step, "physics_substep": substep,
                 "joint_names": list(env.drone_rope_plank.joint_names), "rows": rows}
        self.event_count += len(set(ids.tolist()) - self.failed_ids)
        if self.mode == "raise":
            write_json(self.directory / "failure.json", event)
            raise FloatingPointError(message)
        write_json(self.directory / "physics_failures" / f"{self.step:05d}_{substep}.json", event)
        self.failed_ids.update(ids.tolist())
        # Only repair intermediate substeps here. Normal autoreset at the control
        # boundary completes exactly one episode and samples its successor.
        if substep < env.cfg.decimation:
            env._reset_robot_state(ids)
            env.scene.write_data_to_sim()
            env.sim.forward()
            env.set_ball_position_along_beam(ids, env.pb[ids])
            env.control_interface.reset(ids, env=env)
            env.scene.write_data_to_sim()
            env.sim.forward()
            recovered = (robot.joint_pos, robot.joint_vel, robot.body_state_w[:, env.drone_body_ids[0]],
                         env.ball.data.root_state_w)
            if not all(torch.isfinite(value[ids]).all() for value in recovered):
                raise FloatingPointError(f"Local mechanical reset failed: {message}")
