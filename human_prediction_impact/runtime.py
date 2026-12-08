"""Optional streaming runner, imported only after the existing Isaac launcher."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from .storage import (COMMAND_FIELDS, HUMAN_FIELDS, OU_FIELD, PHYSICS_FAILURE, PREDICTED_FIELDS, CompactWriter, SpaceBudget,
                      pairing_fields, reconstruct_preview, sine_preview_parameters, write_json)
from .execution_progress import report_progress as _hpi_progress
from .physics_monitor import PhysicsMonitor


def array(tensor):
    return tensor.detach().to(device="cpu", copy=True).numpy()


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def configure_preflight_corners(human, protocol: dict) -> None:
    """Set the four deterministic corners on the model's (N,1) buffers."""
    a, t = protocol["amplitude_range"], protocol["period_s_range"]
    human.sine_amplitude.copy_(torch.tensor([a[0], a[0], a[1], a[1]], device=human.device).reshape(4, 1))
    human.sine_period.copy_(torch.tensor([t[0], t[1], t[0], t[1]], device=human.device).reshape(4, 1))
    initial_command = human._sine_velocity(human.sine_time)
    for name in ("vel_cmd", "vel_target", "vel_des", "behavior_term"):
        getattr(human, name).copy_(initial_command)


def run_compact(env, policy, seed: int, output: Path, options: dict, extras_factory) -> None:
    """Collect exactly one episode per environment; do not alter plant resets."""
    base = env.unwrapped
    protocol, task = options["protocol"], options["task"]
    base.capture_transition_observation = True
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # seed AFTER policy construction for method pairing
    _hpi_progress("reset")
    observations, infos = env.reset()
    policy.reset()
    human = base.robustness.human_behavior
    mode = protocol.get("human_behavior", "sine")
    if mode != "sine" and (human.mode != mode or not human.active):
        raise ValueError(f"Expected active {mode} human, got {human.mode} (active={human.active})")
    if mode == "sine" and task.get("preflight"):
        configure_preflight_corners(human, protocol)
        infos["step"] = base._step_extras()
    initial = {key: array(value) for key, value in infos["step"].items()
               if isinstance(value, torch.Tensor) and value.ndim == 1}
    initial["observations"] = array(observations["policy"][:, :11])
    for key in pairing_fields(mode):
        if key not in initial:
            raise ValueError(f"Missing pairing input {key}")
    if "trajectory_type_id" not in initial:
        raise ValueError("Missing initial target trajectory_type_id")
    # Freeze the first episode's reference type: step extras may alias task
    # buffers changed by autoreset. Human sine motion is not a sine reference.
    trajectory_type_id = torch.tensor(initial["trajectory_type_id"], device=base.device, dtype=torch.long)
    resolved = policy.get_resolved_metadata()
    offsets = array(policy.human_velocity_preview_offsets_s)
    arj_cfg = resolved["resolved_policy_config"]["human_motion"]["arj"]
    metadata = {"protocol": protocol, "task": task, "method": policy.human_motion_method,
                "dt": float(base.step_dt), "physics_dt": float(base.physics_dt),
                "decimation": int(base.cfg.decimation), "offsets": offsets.tolist(),
                "lambda_j": arj_cfg["lambda_j"],
                "preview_formula_version": 2 if policy.human_motion_method == "cooperative_feedback_history" else 1,
                "preview_rtol": 1e-6, "preview_atol": 1e-6,
                "max_steps": int(base.max_episode_length),
                "action_limit": float(base.cfg.velocity_interface.max_acc * base.step_dt),
                "termination_reason_bits": {"theta_limit": 1, "ball_bounds": 2, "tracking_error": 4,
                                            "time_limit": 8, "other_terminal": 16},
                "resolved_policy": resolved}
    if mode != "sine":
        metadata.update(ou_seed=seed ^ 0x485049, ou_stream_version=protocol["ou_stream_version"])
    if protocol.get("physics_failure_mode") == "isolate":
        metadata["termination_reason_bits"]["physics_numerical_failure"] = PHYSICS_FAILURE
    sine_params = sine_preview_parameters(metadata["method"], initial)
    study = Path(options["study"])
    budget_cfg = json.loads((study / "budget.json").read_text())
    budget = SpaceBudget(study, budget_cfg["limit_bytes"], budget_cfg["reserve_bytes"])
    writer = CompactWriter(output, initial, metadata, chunk_steps=protocol["chunk_steps"], budget=budget)
    # Reuse the benchmark evaluator with masked first-done events. Inactive
    # buffers may advance but can never contribute a second aggregate episode.
    collector = type(base.evaluator)(deepcopy(base.evaluator.cfg), base.num_envs, base.device, base.step_dt)
    episode_metrics = {key: np.full(base.num_envs, np.nan, np.float32) for key in (
        "mae", "rmse", "max_error", "steady_state_error", "convergence_time", "climbing_time", "success")}
    wall_started = time.perf_counter()
    log_times = []
    preview_max_error = 0.0
    completed = False
    previous_generator = base.robustness.human_ou_generator if mode != "sine" else None
    monitor = PhysicsMonitor(output, protocol.get("physics_failure_mode", "raise"))
    base.physics_monitor = monitor
    try:
        if mode != "sine":
            # A whole batch per control interval, independent of other rows' resets.
            base.robustness.human_ou_generator = torch.Generator(device=base.device).manual_seed(metadata["ou_seed"])
        _hpi_progress("rollout", step=0)
        for step in range(base.max_episode_length):
            monitor.begin_step(step + 1)
            old_active = writer.active.copy()
            # Current real measurement is logged even for reactive, whose policy
            # deliberately receives no human-motion input.
            actual_pre = array(base.robustness.get_state()["human_vel_z"])
            obs = array(observations["policy"][:, :11])
            sync(base.device)
            started = time.perf_counter()
            with torch.no_grad():
                actions = policy.act(observations, extras_factory(infos))
            sync(base.device)
            policy_time = time.perf_counter() - started
            log_started = time.perf_counter()
            state = policy.get_state()
            row = {"observations": obs, "actions": array(actions), "actual_human_velocity_pre": actual_pre,
                   "human_measurement": array(state["policy_human_velocity_measurement_z"]),
                   "solver_status": array(state["acados_nmpc_solver_status"]),
                   "solver_fallback": array(state["acados_nmpc_fallback"]).astype(bool),
                   "policy_wall_s": np.full(base.num_envs, policy_time, np.float64)}
            diagnostics = {k: array(v) for k, v in state.items() if any(token in k for token in (
                "solver_time", "qp_time", "iterations", "cost", "max_slack", "covariance_diag", "innovation"))}
            if task["condition"]["delay"] > 0:
                for name in PREDICTED_FIELDS:
                    row["predicted_" + name] = array(state["policy_predicted_" + name])
            if "policy_frozen_preview_state" in state:
                row["frozen_preview_state"] = array(state["policy_frozen_preview_state"])
            if "policy_arj_human_state" in state:
                row.update(arj_state=array(state["policy_arj_human_state"]),
                           arj_fallback=array(state["policy_arj_fallback"]),
                           arj_covariance_repaired=array(state["policy_arj_covariance_repaired"]))
            if task.get("preflight") or step % protocol["chunk_steps"] == 0:
                preview = reconstruct_preview(
                    metadata["method"], row["human_measurement"], offsets,
                    frozen_state=row.get("frozen_preview_state"), frozen_model=resolved.get("frozen_velocity_model"),
                    arj_state=row.get("arj_state"), lambda_j=metadata["lambda_j"],
                    **sine_params,
                    time_s=np.full(base.num_envs, step * base.cfg.decimation * base.physics_dt))
                expected = array(state["policy_human_velocity_preview"])
                np.testing.assert_allclose(preview[old_active], expected[old_active], rtol=1e-6, atol=1e-6)
                preview_max_error = max(preview_max_error, float(np.max(np.abs(preview[old_active]-expected[old_active]))))
            copied_time = time.perf_counter() - log_started
            sync(base.device)
            started = time.perf_counter()
            next_obs, reward, terminated, truncated, infos = env.step(actions)
            sync(base.device)
            env_time = time.perf_counter() - started
            log_started = time.perf_counter()
            post = infos["step"]
            terminal_obs = array(post["transition_observation"])
            row.update(rewards=array(reward), terminated=array(terminated), truncated=array(truncated),
                       step_pb=array(post["pb"]), env_wall_s=np.full(base.num_envs, env_time, np.float64))
            reason = (np.abs(terminal_obs[:, 3]) > base.cfg.max_theta).astype(np.uint8)
            reason |= (((terminal_obs[:, 0] < base.cfg.beam_position_min)
                        | (terminal_obs[:, 0] > base.cfg.beam_position_max)).astype(np.uint8) * 2)
            reason |= ((np.abs(terminal_obs[:, 0]-terminal_obs[:, 9])
                        > base.cfg.unified_tracking_task.max_error_for_failure).astype(np.uint8) * 4)
            reason |= row["truncated"].astype(np.uint8) * 8
            reason |= (((reason & 7) == 0) & row["terminated"]).astype(np.uint8) * 16
            invalid_sample = post.get("physics_numerical_failure")
            if invalid_sample is not None:
                reason[array(invalid_sample)] = PHYSICS_FAILURE
            row["termination_reason"] = reason
            for key in (*HUMAN_FIELDS, *COMMAND_FIELDS):
                row[key] = array(post[key])
            if mode != "sine":
                row[OU_FIELD] = array(post[OU_FIELD])
            active_tensor = torch.as_tensor(old_active, device=base.device)
            collector.update({"pb": post["transition_observation"][:, 0], "pg": post["transition_observation"][:, 9]},
                             terminated & active_tensor, truncated & active_tensor,
                             torch.full((base.num_envs,), step + 1, device=base.device, dtype=torch.long),
                             trajectory_type_id, **({"invalid_sample": invalid_sample} if invalid_sample is not None else {}))
            done = (row["terminated"] | row["truncated"]) & old_active
            ids = torch.as_tensor(np.flatnonzero(done), device=base.device)
            if len(ids):
                sample_count = collector.episode_samples[ids]
                vals = {"mae": collector.episode_abs_error_sum[ids] / sample_count,
                        "rmse": (collector.episode_squared_error_sum[ids] / sample_count).sqrt(),
                        "max_error": collector.episode_max_abs_error[ids],
                        "steady_state_error": collector._get_steady_state_error(ids),
                        "convergence_time": collector.convergence_time[ids],
                        "climbing_time": collector.climbing_time[ids],
                        "success": (collector.convergence_time[ids] < base.cfg.episode_length_s).float()}
                for k, v in vals.items():
                    if k in ("mae", "rmse", "max_error", "steady_state_error"):
                        v = v.masked_fill(sample_count == 0, torch.nan)
                    episode_metrics[k][done] = array(v)
            writer.append(row, terminal_obs, diagnostics)
            monitor.recent_commands.append({k: row[k] for k in COMMAND_FIELDS})
            all_done = (terminated | truncated).nonzero(as_tuple=False).squeeze(-1)
            if all_done.numel():
                policy.reset(all_done)
            observations = next_obs
            log_times.append(copied_time + time.perf_counter() - log_started)
            _hpi_progress("rollout", step=step + 1)
            if (step + 1) % protocol["chunk_steps"] == 0:
                print(f"[HPI] step {step+1}/{base.max_episode_length}; first episodes complete "
                      f"{int((~writer.active).sum())}/{base.num_envs}", flush=True)
            if not writer.active.any():
                completed = True
                break
        if not completed:
            raise RuntimeError("Maximum steps reached with unfinished first episodes")
        _hpi_progress("save")
        writer.close(complete=True)
    except BaseException:
        if writer.file.id.valid:
            try:
                writer.close(complete=False)
            except Exception:
                pass  # retain committed HDF5 chunks; preserve original exception
        raise
    finally:
        base.physics_monitor = None
        if mode != "sine":
            base.robustness.human_ou_generator = previous_generator
    np.savez_compressed(output / "benchmark_episodes.npz", **episode_metrics)
    write_json(output / "runtime.json", {"rollout_wall_s": time.perf_counter()-wall_started,
                                        "logging_wall_s": log_times, "preview_max_abs_error": preview_max_error,
                                        "physics_failure_count": monitor.event_count,
                                        "benchmark": {k: v.item() for k, v in collector.get_metrics().items()}})
