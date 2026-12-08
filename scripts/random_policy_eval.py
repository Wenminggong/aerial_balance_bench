#!/usr/bin/env python3
"""Evaluate bounded OU hover jitter with terminal-safe episode diagnostics."""

from __future__ import annotations

import argparse
import math
import random
import sys
import time
import traceback
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

try:
    from tqdm import tqdm
except ImportError:  # Keep text progress available when tqdm is not installed.
    tqdm = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT.parent))

from aerial_balance_bench.baselines.random_policy import RandomPolicy, RandomPolicyCfg, resolve_random_policy_cfg
from aerial_balance_bench.environments.robustness.human_behavior import HUMAN_STEP_EXTRA_FIELDS
from aerial_balance_bench.utils.hover_diagnostics import HoverDiagnostics, HoverDiagnosticsCfg
from aerial_balance_bench.utils.io import append_csv_row, ensure_dir, save_yaml


def _cli_option_present(option: str) -> bool:
    return any(arg == option or arg.startswith(f"{option}=") for arg in sys.argv[1:])


STEP_EXTRA_FIELDS = (
    *HUMAN_STEP_EXTRA_FIELDS,
    "pb",
    "drz",
    "vrz",
    "arz",
    "pg",
    "vg",
    "command_z",
    "executed_command_z",
    "vrz_cmd",
    "executed_vrz_cmd",
    "drz_cmd",
    "executed_drz_cmd",
    "target_position_z",
    "frz_cmd",
    "executed_frz_cmd",
    "delta_frz_cmd",
    "hover_force",
    "target_pitch",
    "target_height_acc",
    "beta",
    "ball_mass",
    "low_level_controller_gain",
    "position_gain",
    "velocity_gain",
    "attitude_gain",
    "action_delay_enabled",
    "delay_step",
    "delayed_command_z",
    "velocity_response_enabled",
    "velocity_response_tau_s",
    "velocity_response_gain",
    "velocity_response_bias",
    "velocity_response_sim_tau_s",
    "velocity_response_sim_gain",
    "velocity_response_sim_bias",
    "velocity_response_noise_mode_id",
    "velocity_response_noise_std",
    "velocity_response_ou_theta",
    "velocity_response_ou_mu",
    "velocity_response_input_z",
    "velocity_response_target_z",
    "velocity_response_nominal_z",
    "velocity_response_noise_z",
    "velocity_response_executed_z",
    "velocity_response_compensated_command_z",
    "velocity_response_error_z",
    "external_disturbance_enabled",
    "external_disturbance_vel_z",
    "external_disturbance_ou_theta",
    "external_disturbance_ou_sigma",
    "last_action",
    "trajectory_type_id",
    "trajectory_center",
    "trajectory_amplitude",
    "trajectory_period",
    "trajectory_phase",
    "initial_ball_position",
)


def _maybe_set_attrs(target: Any, values: dict[str, Any]):
    for key, value in values.items():
        if value is not None:
            setattr(target, key, value)


def _set_known_attrs(target: Any, values: dict[str, Any], section: str):
    unknown = sorted(key for key in values if not hasattr(target, key))
    if unknown:
        raise ValueError(f"Unknown field(s) in {section}: {', '.join(unknown)}")
    _maybe_set_attrs(target, values)


def _resolve_seed(config: dict[str, Any], args_cli) -> int:
    if args_cli.seed is not None:
        seed = args_cli.seed
    else:
        seed = int(config.get("env", {}).get("seed", 666))
    if seed == -1:
        seed = random.randint(0, 10000)
    return seed


def _build_env_cfg(config: dict[str, Any], seed: int, args_cli, env_cfg):

    env_values = config.get("env", {})
    env_cfg.seed = seed
    env_cfg.task_name = config.get("task_name", env_values.get("task_name", env_cfg.task_name))
    env_cfg.interface_name = config.get("interface_name", env_values.get("interface_name", env_cfg.interface_name))
    env_cfg.episode_length_s = float(env_values.get("episode_length_s", env_cfg.episode_length_s))
    env_cfg.scene.num_envs = int(
        args_cli.num_envs if args_cli.num_envs is not None else env_values.get("num_envs", env_cfg.scene.num_envs)
    )

    # AppLauncher owns the actual simulation device. Keep YAML as the default,
    # but let Isaac Lab CLI args override it when provided.
    if _cli_option_present("--device"):
        env_cfg.sim.device = args_cli.device
    else:
        env_cfg.sim.device = env_values.get("device", env_cfg.sim.device)

    sim_values = config.get("sim", {})
    if "dt" in sim_values:
        env_cfg.sim.dt = float(sim_values["dt"])
    if "decimation" in sim_values:
        env_cfg.decimation = int(sim_values["decimation"])
        env_cfg.sim.render_interval = env_cfg.decimation
    if "rope_length" in env_values:
        env_cfg.rope_length = float(env_values["rope_length"])

    target_position_task_cfg = config.get("target_position_task", config.get("task", {}))
    _maybe_set_attrs(env_cfg.target_position_task, target_position_task_cfg)
    _maybe_set_attrs(env_cfg.trajectory_tracking_task, config.get("trajectory_tracking_task", {}))
    _set_known_attrs(
        env_cfg.unified_tracking_task,
        config.get("unified_tracking_task", {}),
        "unified_tracking_task",
    )
    _set_known_attrs(env_cfg.reference_preview, config.get("reference_preview", {}), "reference_preview")
    _maybe_set_attrs(env_cfg.velocity_interface, config.get("velocity_interface", {}))
    _maybe_set_attrs(env_cfg.position_interface, config.get("position_interface", {}))
    _maybe_set_attrs(env_cfg.thrust_interface, config.get("thrust_interface", {}))
    _maybe_set_attrs(env_cfg.robustness, config.get("robustness", {}))

    target_position_evaluator_cfg = config.get("target_position_evaluator", config.get("evaluator", {}))
    _maybe_set_attrs(env_cfg.target_position_evaluator, target_position_evaluator_cfg)
    _maybe_set_attrs(env_cfg.trajectory_tracking_evaluator, config.get("trajectory_tracking_evaluator", {}))
    _set_known_attrs(
        env_cfg.unified_tracking_evaluator,
        config.get("unified_tracking_evaluator", {}),
        "unified_tracking_evaluator",
    )
    env_cfg.target_position_evaluator.episode_length_s = env_cfg.episode_length_s
    env_cfg.trajectory_tracking_evaluator.episode_length_s = env_cfg.episode_length_s
    env_cfg.unified_tracking_evaluator.episode_length_s = env_cfg.episode_length_s

    return env_cfg


def _named_output_dir(config: dict, run_name: str | None = None) -> Path | None:
    """Validate an explicit run name without creating any output."""
    logging_cfg = config.get("logging", {})
    name = run_name or logging_cfg.get("run_name")
    if name is None or name == "":
        return None
    if not isinstance(name, str) or Path(name).name != name or name in {".", ".."}:
        raise ValueError("run_name must be a directory name, without path components")
    return PROJECT_ROOT / logging_cfg.get("root_dir", "logs/human_behavior/random_hover") / name


def _check_output_available(output: Path):
    if output.exists():
        raise FileExistsError(f"Run directory already exists: {output}. Choose a new --run_name "
                              "or remove the explicit run name to generate a unique directory.")


def _make_output_dir(config: dict, seed: int, target_episodes: int, run_name: str | None = None) -> Path:
    output = _named_output_dir(config, run_name)
    if output is None:
        logging_cfg = config.get("logging", {})
        root = PROJECT_ROOT / logging_cfg.get("root_dir", "logs/human_behavior/random_hover")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output = root / f"random_hover_ep_{target_episodes}_seed_{seed}_{timestamp}"
    _check_output_available(output)
    ensure_dir(output.parent)
    output.mkdir(exist_ok=False)  # Never overwrite a previous run, including explicit names.
    return output


def _tensor_to_numpy(value: torch.Tensor) -> np.ndarray:
    return value.detach().cpu().numpy().copy()


def _collect_step_extras(infos: dict[str, Any]) -> dict[str, np.ndarray]:
    step = infos.get("step", {})
    fields = (*STEP_EXTRA_FIELDS, *(key for key in step if key.startswith("human_feedback_")))
    return {key: _tensor_to_numpy(value) for key in fields if isinstance(value := step.get(key), torch.Tensor)}


def _collect_benchmark_metrics(infos: dict) -> dict:
    return {key: value.item() if isinstance(value, (torch.Tensor, np.generic)) else value
            for key, value in infos.get("benchmark", {}).items()}


def run_rollout(env, policy: RandomPolicy, *, max_steps: int, target_episodes: int,
                diagnostics_cfg: HoverDiagnosticsCfg, render: bool = False):
    """Execute a vectorized rollout; importing this module does not launch Isaac."""
    if max_steps <= 0 or target_episodes <= 0:
        raise ValueError("max_steps and target_episodes must be positive")
    base_env = env.unwrapped
    num_envs = base_env.num_envs
    diagnostics = HoverDiagnostics(num_envs, base_env.step_dt, policy.cfg.max_velocity, diagnostics_cfg)
    observations, infos = env.reset()
    policy.reset()
    records: dict[str, list] = {}
    benchmark_records = []
    final_metrics = _collect_benchmark_metrics(infos)
    completed = 0
    last_progress = time.monotonic()

    def record(key, value):
        records.setdefault(key, []).append(value)

    progress_context = (tqdm(total=max_steps, desc="Random-hover rollout", unit="step", dynamic_ncols=True)
                        if tqdm is not None else nullcontext())
    with progress_context as progress:
        for step_index in range(max_steps):
            record("observations", _tensor_to_numpy(observations["policy"]))
            record("episode_id", diagnostics.episode_ids.copy())
            start_time = time.perf_counter()
            actions = policy.act(observations)
            record("policy_compute_time", time.perf_counter() - start_time)
            policy_state = {key: _tensor_to_numpy(value) for key, value in policy.get_state().items()}
            # Snapshot before env.step and before either side resets its buffers.
            record("actions", _tensor_to_numpy(actions))
            for key, value in policy_state.items():
                record("policy_" + key, value)
            observations, reward, terminated, truncated, infos = env.step(actions)
            terminated_np, truncated_np = _tensor_to_numpy(terminated), _tensor_to_numpy(truncated)
            record("rewards", _tensor_to_numpy(reward))
            record("terminated", terminated_np)
            record("truncated", truncated_np)
            step_extras = _collect_step_extras(infos)
            for key in ("drz", "vrz", "arz"):
                if key not in step_extras:
                    raise RuntimeError(f"Missing terminal-safe step.{key} measurement")
            for key in STEP_EXTRA_FIELDS:
                record("step_" + key, step_extras.get(key, np.full(num_envs, np.nan, dtype=np.float32)))
            for key, value in step_extras.items():
                if key.startswith("human_feedback_"):
                    record("step_" + key, value)
            diagnostics.update(policy_state, step_extras, terminated_np, truncated_np)
            final_metrics = _collect_benchmark_metrics(infos)
            benchmark_records.append(final_metrics)
            done = terminated | truncated
            completed += int(done.sum().item())
            policy.reset(done.nonzero(as_tuple=False).flatten())
            if render:
                env.render()
            if progress is not None:
                progress.set_postfix(episodes=f"{completed}/{target_episodes}", refresh=False)
                progress.update(1)
            elif time.monotonic() - last_progress >= 10:
                print(f"[INFO] Random hover: step {step_index + 1}/{max_steps}, episodes {completed}/{target_episodes}", flush=True)
                last_progress = time.monotonic()
            if completed >= target_episodes:
                break

    diagnostics.finish_uncompleted()
    payload = {key: np.stack(values) for key, values in records.items()}
    payload["observation_fields"] = np.asarray(base_env.observation_fields)
    for key in set().union(*(record.keys() for record in benchmark_records)):
        payload["benchmark_" + key] = np.asarray([record.get(key, np.nan) for record in benchmark_records])
    return payload, diagnostics, final_metrics


def _run_evaluation(args_cli, config: dict):
    # Isaac-dependent modules must be imported after AppLauncher starts Kit.
    import gymnasium as gym
    from aerial_balance_bench.environments.aerial_balance_env import AerialBalanceEnv, AerialBalanceEnvCfg

    config_path = Path(args_cli.config).expanduser().resolve()
    seed = _resolve_seed(config, args_cli)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env_cfg = _build_env_cfg(config, seed, args_cli, AerialBalanceEnvCfg())
    requested_policy_cfg = RandomPolicyCfg.from_dict(config.get("random_policy", {}))
    policy_cfg = resolve_random_policy_cfg(
        requested_policy_cfg, interface_name=env_cfg.interface_name,
        interface_max_velocity=env_cfg.velocity_interface.max_velocity,
        interface_max_acc=env_cfg.velocity_interface.max_acc, env_seed=seed,
    )
    # Apply the same limits before action_space and the velocity interface exist.
    env_cfg.velocity_interface.max_velocity = policy_cfg.max_velocity
    env_cfg.velocity_interface.max_acc = policy_cfg.max_acc
    runner_cfg = config.get("runner", {})
    diagnostics_cfg = HoverDiagnosticsCfg(**runner_cfg.get("hover_diagnostics", {}))
    target_episodes = int(args_cli.episodes if args_cli.episodes is not None else runner_cfg.get("target_episodes", 50))
    if target_episodes <= 0 or env_cfg.scene.num_envs <= 0:
        raise ValueError("episodes and num_envs must be positive")
    for evaluator in (env_cfg.target_position_evaluator, env_cfg.trajectory_tracking_evaluator, env_cfg.unified_tracking_evaluator):
        evaluator.num_eval_episodes = target_episodes
    output_dir = _make_output_dir(config, seed, target_episodes, args_cli.run_name)
    save_yaml(config, output_dir / "input_config.yaml")

    print(f"[INFO] Creating random-hover environment: device={env_cfg.sim.device}, "
          f"num_envs={env_cfg.scene.num_envs}, logs={output_dir}", flush=True)
    env = AerialBalanceEnv(cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    try:
        if args_cli.video:
            env = gym.wrappers.RecordVideo(env, video_folder=str(output_dir / "videos"),
                                           step_trigger=lambda step: step == 0,
                                           video_length=env.max_episode_length - 1, disable_logger=True)
        base_env = env.unwrapped
        # DirectRLEnv.close() deletes scene; snapshot properties needed by the
        # summary before releasing the simulation resources.
        num_envs = base_env.num_envs
        policy = RandomPolicy(policy_cfg, num_envs, base_env.device, base_env.step_dt)
        configured_max_steps = runner_cfg.get("max_steps")
        max_steps = (math.ceil(target_episodes / base_env.num_envs) * base_env.max_episode_length + 1
                     if configured_max_steps is None else int(configured_max_steps))
        task_metadata = base_env.task.get_config_info() if hasattr(base_env.task, "get_config_info") else {}
        metadata = {
            "seed": seed, "num_envs": base_env.num_envs, "step_dt": base_env.step_dt,
            "episode_length_s": env_cfg.episode_length_s, "target_episodes": target_episodes,
            "max_steps": max_steps, "task_name": env_cfg.task_name, "interface_name": env_cfg.interface_name,
            "sim_device": env_cfg.sim.device, "config_path": str(config_path),
            "raw_observation_dim": base_env.raw_observation_dim,
            "observation_fields": list(base_env.observation_fields),
            "reference_preview_enabled": env_cfg.reference_preview.enabled,
            "reference_preview_future_steps": env_cfg.reference_preview.future_steps,
            "reference_preview_offsets": list(base_env.reference_preview_offsets),
            "random_policy_requested": asdict(requested_policy_cfg), "random_policy": asdict(policy.cfg),
            "velocity_interface": {"max_velocity": policy.cfg.max_velocity, "max_acc": policy.cfg.max_acc},
            "hover_diagnostics": asdict(diagnostics_cfg),
            "parameter_seed": policy.cfg.seed + 1, "noise_seed": policy.cfg.seed + 2,
            "log_alignment": "observations: before action; policy_*: current action; step_*: after action, before autoreset",
            "late_window": "episode-relative end-of-step time >= late_start_s",
            **task_metadata,
        }
        save_yaml(metadata, output_dir / "resolved_run.yaml")
        # A replayable YAML with CLI overrides and shared limits resolved.
        resolved_config = yaml.safe_load(yaml.safe_dump(config))
        resolved_config.setdefault("env", {}).update(seed=seed, num_envs=base_env.num_envs,
                                                      episode_length_s=env_cfg.episode_length_s, device=env_cfg.sim.device)
        resolved_config["random_policy"] = {key: value for key, value in asdict(policy.cfg).items() if key != "name"}
        resolved_config.setdefault("velocity_interface", {}).update(metadata["velocity_interface"])
        resolved_config.setdefault("runner", {}).update(target_episodes=target_episodes, max_steps=max_steps,
                                                         hover_diagnostics=asdict(diagnostics_cfg))
        for key in ("target_position_evaluator", "trajectory_tracking_evaluator", "unified_tracking_evaluator"):
            resolved_config.setdefault(key, {}).update(episode_length_s=env_cfg.episode_length_s, num_eval_episodes=target_episodes)
        resolved_config.setdefault("logging", {})["run_name"] = output_dir.name
        save_yaml(resolved_config, output_dir / "resolved_config.yaml")
        payload, diagnostics, final_metrics = run_rollout(
            env, policy, max_steps=max_steps, target_episodes=target_episodes,
            diagnostics_cfg=diagnostics_cfg, render=bool(runner_cfg.get("render", False)) and not args_cli.headless,
        )
    finally:
        env.close()

    if runner_cfg.get("save_rollout", True):
        np.savez_compressed(output_dir / "rollout.npz", **payload)
    for row in diagnostics.rows:
        append_csv_row(output_dir / "hover_episodes.csv", row)
    hover_summary = diagnostics.summary()
    # Validate command bounds separately from physical response acceptance.
    tolerance = 1e-6
    command_pass = bool(np.all(np.abs(payload["policy_command_velocity"]) <= policy.cfg.max_velocity + tolerance)
                        and np.all(np.abs(payload["actions"]) <= policy.delta_velocity_limit + tolerance))
    hover_summary["command_limits_pass"] = command_pass
    hover_summary["acceptance_pass"] = command_pass and hover_summary["statistical_acceptance_pass"]
    save_yaml(hover_summary, output_dir / "hover_summary.yaml")
    summary = {
        "run_name": output_dir.name, "config_path": str(config_path), "seed": seed,
        "num_envs": num_envs, "target_episodes": target_episodes,
        "completed_episodes": final_metrics.get("completed_episodes", 0),
        "rollout_steps": len(payload["actions"]), "episode_length_s": env_cfg.episode_length_s,
        "interface_name": env_cfg.interface_name, "mean_reward": float(np.mean(payload["rewards"])),
        "policy_compute_time_mean": float(np.mean(payload["policy_compute_time"])),
        **{key: final_metrics.get(key, float("nan")) for key in (
            "success_rate", "steady_state_error", "steady_state_error_std", "convergence_time",
            "convergence_time_std", "climbing_time", "climbing_time_std", "evaluation_complete")},
        **{"benchmark_" + key: value for key, value in final_metrics.items()},
        **{"hover_" + key: value for key, value in hover_summary.items()},
    }
    append_csv_row(output_dir / "summary.csv", summary)
    append_csv_row(output_dir.parent / "summary.csv", summary)
    print(f"[INFO] Random hover logs: {output_dir}")
    print(f"[INFO] Hover diagnostics: {hover_summary}")


def main():
    from omni.isaac.lab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "environments/configs/human_cooperative_random_eval.yaml"))
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--num_envs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None, help="Environment seed; -1 selects a random seed.")
    parser.add_argument("--run_name", default=None, help="Unique directory name; existing directories are refused.")
    parser.add_argument("--video", action="store_true")
    AppLauncher.add_app_launcher_args(parser)
    args_cli = parser.parse_args()
    with open(Path(args_cli.config).expanduser(), encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    # Reject policy typos and unsupported interfaces before starting simulation.
    RandomPolicyCfg.from_dict(config.get("random_policy", {}))
    if config.get("interface_name", config.get("env", {}).get("interface_name", "velocity")) != "velocity":
        raise ValueError("RandomPolicy only supports the velocity interface")
    named_output = _named_output_dir(config, args_cli.run_name)
    if named_output is not None:
        # Fail before Kit starts: shutdown must not obscure a duplicate run name.
        _check_output_available(named_output)
    if args_cli.video:
        args_cli.enable_cameras = True
    if not _cli_option_present("--device") and config.get("env", {}).get("device") is not None:
        args_cli.device = config["env"]["device"]
    app_launcher = AppLauncher(args_cli)
    simulation_app = app_launcher.app
    try:
        _run_evaluation(args_cli, config)
    except Exception:
        # Kit may terminate Python while unloading plugins in close(). Report
        # the original exception before shutdown can hide its traceback.
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        simulation_app.close()


if __name__ == "__main__":
    main()

