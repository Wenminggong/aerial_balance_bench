"""Standalone configuration validation, without legacy estimator fields or Isaac."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..config import ROOT, read_yaml, resolve_path, merge, known, positive, resolve_policy, validate_environment_values, digest
from .feedback import FeedbackConfig
from .numerics import NumericalConfig
from .state_machine import ControlConfig

DEFAULT_CONFIG = ROOT / "online_human_intent_control/configs/active_directional.yaml"
GROUPS = ("weak", "middle", "strong")
STRATEGIES = ("posterior_median", "information_rate")


def derived_seed(seed, stage, group):
    return int(np.random.SeedSequence([int(seed), {"prepare": 0, "smoke": 1, "calibrate": 2, "evaluate": 3}[stage],
                                      GROUPS.index(group)]).generate_state(1)[0])


def load_config(path=DEFAULT_CONFIG):
    cfg = read_yaml(Path(path))
    known(cfg, {"env_config", "policy_config", "human_profiles", "source_manifest", "seed", "env_overrides",
                "policy_overrides", "control", "feedback", "numerics", "experiment"}, "active_directional")
    positive(cfg["seed"], "seed", integer=True, zero=True)
    FeedbackConfig(**cfg["feedback"])
    NumericalConfig(**cfg["numerics"])
    ControlConfig(**cfg["control"])
    required = {"smoke_envs", "smoke_seconds", "calibration_envs", "calibration_train", "formal_envs",
                "horizon", "query_budget", "bootstrap_replicates"}
    known(cfg["experiment"], required, "experiment")
    if set(cfg["experiment"]) != required:
        raise ValueError("Incomplete experiment schedule")
    for name, value in cfg["experiment"].items():
        positive(value, name, integer=name.endswith("envs") or name in ("calibration_train", "bootstrap_replicates"))
    if cfg["experiment"]["calibration_train"] >= cfg["experiment"]["calibration_envs"]:
        raise ValueError("Calibration needs held-out episodes")
    for key in ("env_config", "policy_config", "human_profiles", "source_manifest"):
        if not resolve_path(cfg[key]).is_file():
            raise FileNotFoundError(cfg[key])
    return cfg


def resolve_run(cfg, stage, group, strategy):
    if group not in GROUPS or strategy not in STRATEGIES:
        raise ValueError("Invalid run condition")
    exp = cfg["experiment"]
    horizon = exp["smoke_seconds"] if stage == "smoke" else exp["horizon"]
    n = exp[{"smoke": "smoke_envs", "calibrate": "calibration_envs", "evaluate": "formal_envs"}[stage]]
    sources = {key: resolve_path(cfg[key]) for key in ("env_config", "policy_config", "human_profiles")}
    base = read_yaml(sources["env_config"])
    profiles = read_yaml(sources["human_profiles"])
    base["robustness"] = merge(base["robustness"], profiles[group])
    environment = merge(base, cfg["env_overrides"])
    environment["env"].update(num_envs=n, episode_length_s=horizon, seed=derived_seed(cfg["seed"], stage, group))
    if stage == "smoke":
        environment["unified_tracking_task"].update(constant_initialization_mode="fixed", fixed_initial_ball_position=.1)
    environment["unified_tracking_evaluator"].update(episode_length_s=horizon, num_eval_episodes=n)
    environment.pop("runner", None)
    environment.pop("logging", None)
    if environment["task_name"] != "unified_tracking" or environment["interface_name"] != "velocity":
        raise ValueError("Requires unified_tracking / velocity")
    if environment["unified_tracking_task"]["trajectory_types"] != ["constant"]:
        raise ValueError("Only constant human goals supported")
    robust = environment["robustness"]
    if not robust["enabled"] or not robust["external_disturbance_enabled"] or robust["human_behavior_type"] != "cooperative":
        raise ValueError("Cooperative human behavior required")
    validate_environment_values(environment)
    dt = environment["sim"]["dt"] * environment["sim"]["decimation"]
    policy = resolve_policy(merge(read_yaml(sources["policy_config"])["acados_nmpc_policy"], cfg["policy_overrides"]), environment, dt)
    control = asdict(ControlConfig(**cfg["control"], stage=stage, strategy=strategy, horizon=horizon,
                                  query_budget=exp["query_budget"] if stage == "evaluate" else horizon))
    return {"input_config": cfg, "environment": environment, "policy": policy, "step_dt": dt,
            "control": control, "feedback": cfg["feedback"], "numerics": cfg["numerics"],
            "stage": stage, "human_group": group, "strategy": strategy,
            "sources": {key: {"path": str(path), "sha256": digest(path)} for key, path in sources.items()},
            "experiment": {"runner": {"first_episode_only": True, "target_episodes": n, "max_steps": None,
                                       "render": False, "save_rollout": True}}}
