"""Hidden single-step goal schedule for the constant-reference environment."""
from __future__ import annotations

import math

import numpy as np
import torch


def switch_tick(config, dt, horizon, bounds):
    if set(config) != {"seconds", "min_jump_m"}:
        raise ValueError("goal_switch requires seconds and min_jump_m")
    seconds, jump = config["seconds"], config["min_jump_m"]
    if any(isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v)
           for v in (seconds, jump)):
        raise ValueError("goal_switch values must be finite numbers")
    tick = round(seconds / dt)
    if not (0 < tick * dt < horizon and math.isclose(tick * dt, seconds, abs_tol=1e-9, rel_tol=0)):
        raise ValueError("goal_switch.seconds must be an interior control-step boundary")
    if not 0 < jump < (bounds[1] - bounds[0]) / 2:
        raise ValueError("min_jump_m must leave positive sampling mass for every initial goal")
    return tick


def sample_goal(first, bounds, jump, uniform):
    """Inverse CDF for a uniform draw on the union of two admissible intervals."""
    lo, hi = bounds
    left = max(first - jump - lo, 0.)
    right = max(hi - first - jump, 0.)
    offset = uniform * (left + right)
    return lo + offset if offset < left else max(lo, first + jump) + (offset - left)


class HiddenGoalSwitch:
    def __init__(self, resolved, env, episodes):
        config = resolved["experiment"]
        schedule = config["goal_switch"]
        self.bounds = resolved["environment"]["unified_tracking_task"]["constant_goal_range"]
        self.jump = schedule["min_jump_m"]
        self.tick = switch_tick(schedule, resolved["step_dt"],
                                resolved["environment"]["env"]["episode_length_s"], self.bounds)
        self.seed = config["seed"]
        self.group = ("weak", "middle", "strong").index(config["human_group"])
        self.second = torch.empty_like(env.task.center)
        self.switched = torch.zeros_like(env.task.center, dtype=torch.bool)
        self.reset(env, np.arange(env.num_envs), episodes)

    def reset(self, env, ids, episodes):
        ids = np.asarray(ids, dtype=int)
        goals = env.task.center[ids.tolist()].detach().cpu().numpy()
        values = []
        for index, first in zip(ids, goals):
            rng = np.random.default_rng([self.seed, self.group, int(index), int(episodes[index])])
            values.append(sample_goal(float(first), self.bounds, self.jump, rng.random()))
        self.second[ids.tolist()] = self.second.new_tensor(values)
        self.switched[ids.tolist()] = False

    def before_transition(self, env):
        due = (env.episode_length_buf == self.tick) & ~self.switched
        env.task.center.copy_(torch.where(due, self.second, env.task.center))
        self.switched.logical_or_(due)
