"""Lifecycle helpers; simulator imports occur only inside run_experiment."""

from __future__ import annotations

from dataclasses import asdict
import importlib.metadata
import math
from pathlib import Path
import platform
import subprocess
import traceback

import numpy as np
import torch

from .config import ROOT, digest
from .observations import current_human_extras, numpy_copy
from .reporting import RolloutRecorder, generate_report, save_yaml


def tensor_fields(values: dict) -> dict[str, np.ndarray]:
    return {key: numpy_copy(value) for key, value in values.items() if isinstance(value, torch.Tensor)}


def benchmark_values(infos: dict) -> dict:
    result = {}
    for key, value in infos.get("benchmark", {}).items():
        if isinstance(value, torch.Tensor) and value.numel() == 1:
            result[key] = value.item()
        elif isinstance(value, (float, int, bool)):
            result[key] = value
    return result


def run_loop(env, policy, resolved: dict, recorder: RolloutRecorder, *, is_running=lambda: True,
             progress=None, cohort_evaluator=None) -> dict:
    """Testable transition ordering, including pre-autoreset measurements."""
    base_env = env.unwrapped
    observations, infos = env.reset()
    policy.reset()
    switch = None
    if "goal_switch" in resolved["experiment"]:
        from .goal_switch import HiddenGoalSwitch
        switch = HiddenGoalSwitch(resolved, base_env, recorder.episode_id)
    runner = resolved["experiment"]["runner"]
    target = runner["target_episodes"]
    max_steps = runner.get("max_steps") or math.ceil(target / base_env.num_envs) * base_env.max_episode_length
    completed = 0
    first_only = runner.get("first_episode_only", False)
    first_done = np.zeros(base_env.num_envs, dtype=bool)
    outcome = {"status": "incomplete", "benchmark": benchmark_values(infos), "completed_episodes": 0}
    # The caller can recover the latest metrics even if estimation fails.
    recorder.outcome = outcome
    for _ in range(max_steps):
        if not is_running():
            break
        raw = observations["policy"].detach().clone()
        safe = raw if getattr(policy, "knows_goal", False) else policy.adapter.robot_observation(raw)
        human = base_env.robustness.get_state()["human_vel_z"].detach().clone()
        with torch.no_grad():
            actions = policy.act({"policy": safe}, current_human_extras(human))
        state = tensor_fields(policy.get_state())
        robot_observation = numpy_copy(policy.robot_observation)
        if switch is not None:
            switch.before_transition(base_env)
        next_observations, reward, terminated, truncated, infos = env.step(actions)
        done = numpy_copy(terminated | truncated).astype(bool)
        valid = ~first_done if first_only else np.ones(base_env.num_envs, dtype=bool)
        if cohort_evaluator is not None:
            selected = torch.as_tensor(valid, device=base_env.device)
            metrics = cohort_evaluator.update(infos["step"], terminated & selected, truncated & selected,
                torch.full((base_env.num_envs,), len(recorder.rows) + 1, device=base_env.device),
                base_env.task.trajectory_type_id)
            outcome["benchmark"] = benchmark_values({"benchmark": metrics})
        else:
            outcome["benchmark"] = {} if first_only else benchmark_values(infos)
        completed += int((done & valid).sum())
        outcome["completed_episodes"] = completed
        row = {"observations": numpy_copy(raw), "robot_observations": robot_observation,
               "actions": numpy_copy(actions), "rewards": numpy_copy(reward),
               "terminated": numpy_copy(terminated), "truncated": numpy_copy(truncated),
               "current_human_velocity": numpy_copy(human), **state,
               **{"step_" + key: value for key, value in tensor_fields(infos["step"]).items()}}
        if switch is not None:
            row["schedule_second_goal"] = numpy_copy(switch.second)
        if first_only:
            row["sample_valid"] = valid.copy()
        recorder.append(row)  # Preserve the physical transition even on an estimator exception.
        if hasattr(policy, "audit_transition"):
            policy.audit_transition(infos["step"])
        if hasattr(policy, "observe_feedback"):
            step = infos["step"]
            estimate = policy.observe_feedback(ball_position=step["pb"], ball_velocity=step["vb"],
                beam_angle=step["theta"], angular_velocity=step["omega"], human_velocity=step["human_vel_z"],
                solver_status=state["acados_nmpc_solver_status"], fallback=state["acados_nmpc_fallback"],
                valid_mask=valid)
        else:
            estimate = policy.observe_transition(infos["step"]["pb"], infos["step"]["human_vel_z"])
        estimate["decision_wall_time"] = estimate["estimator_wall_time"] + policy.act_wall_time
        recorder.complete_estimate(estimate)
        done_ids = torch.as_tensor(np.flatnonzero(done), dtype=torch.long, device=base_env.device)
        if done_ids.numel():
            if hasattr(policy, "finish_episodes"):
                policy.finish_episodes(np.flatnonzero(done), numpy_copy(terminated).astype(bool))
            policy.reset(done_ids)
        recorder.advance(done)
        if switch is not None and done.any():
            switch.reset(base_env, np.flatnonzero(done), recorder.episode_id)
        first_done |= done
        observations = next_observations
        if runner.get("render", False):
            env.render()
        if progress:
            progress(len(recorder.rows), completed)
        if completed >= target:
            outcome["status"] = "complete"
            break
    return outcome


def build_env_cfg(resolved: dict):
    """Use native Isaac configclasses after AppLauncher has started."""
    try:
        from ..environments.aerial_balance_env import AerialBalanceEnvCfg
    except ImportError:
        from environments.aerial_balance_env import AerialBalanceEnvCfg
    cfg = AerialBalanceEnvCfg()
    source = resolved["environment"]
    cfg.task_name, cfg.interface_name = source["task_name"], source["interface_name"]
    for key, value in source["env"].items():
        if key == "num_envs":
            cfg.scene.num_envs = value
        elif key == "device":
            cfg.sim.device = value
        elif hasattr(cfg, key):
            setattr(cfg, key, value)
        else:
            raise ValueError(f"Unknown environment field: {key}")
    cfg.sim.dt = source["sim"]["dt"]
    cfg.decimation = cfg.sim.render_interval = source["sim"]["decimation"]
    for section in ("unified_tracking_task", "reference_preview", "velocity_interface", "robustness", "unified_tracking_evaluator"):
        target = getattr(cfg, section)
        for key, value in source[section].items():
            if not hasattr(target, key):
                raise ValueError(f"Unknown configclass field: {section}.{key}")
            setattr(target, key, value)
    return cfg


def software_metadata() -> dict:
    packages = {}
    for name in ("numpy", "scipy", "torch", "PyYAML", "gymnasium", "acados_template"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    def git(*args):
        result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)
        return result.stdout.strip() if result.returncode == 0 else None
    source_files = [*Path(__file__).parent.glob("*.py"), ROOT / "scripts/online_human_intent_eval.py",
                    ROOT / "environments/aerial_balance_env.py",
                    ROOT / "environments/tasks/unified_tracking_task.py",
                    ROOT / "environments/interfaces/velocity_interface.py",
                    *(ROOT / "environments/robustness").glob("*.py"),
                    ROOT / "baselines/acados_nmpc_policy.py", ROOT / "baselines/acados_nmpc_core.py",
                    ROOT / "baselines/model_state_predictor.py", ROOT / "baselines/random_policy.py",
                    ROOT / "refine_offline_human_intent_estimation/registry.py",
                    *(ROOT / "refine_offline_human_intent_estimation/methods").rglob("*.py")]
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": packages,
            "git_revision": git("rev-parse", "HEAD"), "git_status": git("status", "--short"),
            "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in source_files}}


def run_experiment(resolved: dict, directory: Path, *, headless: bool, known_goal: bool = False):
    """Explicit evaluation path. Validation and summarization never call this."""
    save_yaml(resolved["input_config"], directory / "input_config.yaml")
    save_yaml(resolved, directory / "resolved_config.yaml")
    if not known_goal:
        save_yaml(resolved["estimator_source"], directory / "frozen_estimator.yaml")
    save_yaml({"status": "initializing"}, directory / "run_status.yaml")
    app = env = policy = nmpc = recorder = None
    outcome = {"status": "failed", "benchmark": {}}
    try:
        from omni.isaac.lab.app import AppLauncher
        launcher = AppLauncher({"headless": headless, "device": resolved["environment"]["env"]["device"]})
        app = launcher.app
        try:
            from ..environments.aerial_balance_env import AerialBalanceEnv
            from ..baselines.acados_nmpc_policy import AcadosNMPCPolicy, AcadosNMPCPolicyCfg
            from ..baselines.random_policy import RandomPolicy, RandomPolicyCfg
        except ImportError:
            from environments.aerial_balance_env import AerialBalanceEnv
            from baselines.acados_nmpc_policy import AcadosNMPCPolicy, AcadosNMPCPolicyCfg
            from baselines.random_policy import RandomPolicy, RandomPolicyCfg
        from .policy import OnlineIntentPolicy
        from .scheduling import TargetScheduleCfg
        from .velocity_weighting import VelocityWeightCfg
        env_cfg = build_env_cfg(resolved)
        env = AerialBalanceEnv(cfg=env_cfg)
        if not math.isclose(env.step_dt, resolved["step_dt"], rel_tol=0, abs_tol=1e-10):
            raise ValueError("Runtime control period differs from validated configuration")
        fields = tuple(env.observation_fields)
        nmpc = AcadosNMPCPolicy(AcadosNMPCPolicyCfg.from_dict(resolved["policy"]), env.num_envs,
            env.device, env.step_dt, raw_observation_fields=fields)
        hover = None
        if known_goal:
            from .known_goal import KnownGoalPolicy
            policy = KnownGoalPolicy(nmpc, raw_observation_fields=fields, step_dt=env.step_dt)
        else:
            hover = RandomPolicy(RandomPolicyCfg(**resolved["hover"]), env.num_envs, env.device, env.step_dt)
            policy = OnlineIntentPolicy(nmpc, hover, method=resolved["experiment"]["estimator"]["method"],
                spec=resolved["estimator_spec"], schedule_cfg=TargetScheduleCfg(**resolved["control"]),
                raw_observation_fields=fields, step_dt=env.step_dt,
                estimator_workers=resolved["experiment"]["runner"]["estimator_workers"],
                velocity_weighting=(VelocityWeightCfg(**resolved["experiment"]["velocity_weighting"])
                                    if "velocity_weighting" in resolved["experiment"] else None))
        recorder = RolloutRecorder(env.num_envs, fields, profile=resolved["experiment"]["runner"].get("archive_profile", "full"))
        cohort_evaluator = None
        if resolved["experiment"]["runner"].get("first_episode_only"):
            # Independent native evaluator: only the initial cohort can finalize an episode.
            cohort_evaluator = type(env.evaluator)(env_cfg.unified_tracking_evaluator, env.num_envs, env.device, env.step_dt)
        save_yaml({**software_metadata(), **nmpc.get_resolved_metadata(),
                   "step_dt": env.step_dt, "observation_fields": list(fields),
                   "episode_length_s": env_cfg.episode_length_s, "num_envs": env.num_envs,
                   "hover": asdict(hover.cfg) if hover is not None else None, "source_config": resolved["sources"],
                   "human_motion_measurement_source": ('extras["human_motion"]["velocity_z"]'
                       if resolved["policy"]["human_motion"]["enabled"] else None),
                   "weight_variance_source": ("window_position_population_variance"
                       if resolved["experiment"]["estimator"]["method"] == "window_average"
                       else "posterior_goal_variance") if getattr(policy, "weight_scheduler", None) else None,
                   "known_goal": known_goal, "estimator_used": not known_goal,
                   "missing_estimate_reason": "not applicable: true target supplied directly" if known_goal else None,
                   "timing": "Batch wall time; decision = policy.act + estimator update; excludes physics and logging",
                   "alignment": "observations/policy_*: before action; step_*/estimate: after action, before policy reset",
                   "validation": "Online performance and runtime validation require an explicit evaluation run"},
                  directory / "resolved_run.yaml")
        def progress(steps, completed):
            if steps % 60 == 0:
                last = recorder.rows[-1]
                print(f"[online-intent] steps={steps}, completed={completed}, "
                      f"act_ms={policy.act_wall_time * 1000:.1f}, "
                      f"estimate_ms={last['estimator_wall_time'][0] * 1000:.1f}", flush=True)
        outcome = run_loop(env, policy, resolved, recorder, is_running=app.is_running, progress=progress,
                           cohort_evaluator=cohort_evaluator)
    except BaseException as exc:
        outcome = {**getattr(recorder, "outcome", outcome), "status": "failed",
                   "error_type": type(exc).__name__, "error": str(exc)}
        (directory / "error_traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        if policy is not None and getattr(policy, "audit_enabled", False):
            context = tensor_fields(policy.get_state())
            context.update({"diagnostic_" + k: np.asarray(v)
                            for k, v in getattr(policy, "weight_diagnostics", {}).items()})
            np.savez_compressed(directory / "weight_error_context.npz", **context)
        if policy is not None and policy.pending_before is not None:
            last = recorder.rows[-1] if recorder is not None and recorder.rows else {}
            np.savez_compressed(directory / "error_context.npz", before=policy.pending_before,
                                episode_steps=policy.episode_steps if known_goal else policy.scheduler.steps,
                                **{key: value for key, value in last.items()
                                   if key in ("step_pb", "step_human_vel_z", "episode_id", "terminated", "truncated")})
        raise
    finally:
        try:
            save_yaml({key: value for key, value in outcome.items() if key != "benchmark"}, directory / "run_status.yaml")
            save_yaml(outcome["benchmark"], directory / "benchmark_metrics.yaml")
            if policy is not None and getattr(policy, "audit_enabled", False):
                save_yaml(policy.audit_summary, directory / "command_audit.yaml")
            if recorder is not None:
                data = recorder.arrays()
                if resolved["experiment"]["runner"]["save_rollout"]:
                    np.savez_compressed(directory / "rollout.npz", **data)
                generate_report(data, resolved, directory, benchmark=outcome["benchmark"], status=outcome["status"], plots=not known_goal)
        finally:
            try:
                if policy is not None:
                    policy.close()
                elif nmpc is not None:
                    nmpc.close()
            finally:
                try:
                    if env is not None:
                        env.close()
                finally:
                    if app is not None:
                        app.close()
    return outcome
