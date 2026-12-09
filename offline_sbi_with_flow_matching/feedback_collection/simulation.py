"""One Isaac scene and one atomically committed group per Kit interpreter."""
from __future__ import annotations

import json
from pathlib import Path
import time
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import yaml

from offline_sbi_with_flow_matching.protocol import publish_directory
from refine_offline_human_intent_estimation.data.core import load_dataset, sha256
from scripts import random_policy_eval as runner
from .archive import EXTRA, FieldWriter, check_schema, episode_index, seal
from .protocol import DT, OBS, PARAMS, REPO, STEPS, read_prepared, sim_seeds


def smoke_rows(frame):
    examples = [frame[(frame.group == g) & frame.representative & (frame.direction == "original")].iloc[[0]]
                for g in ("G01", "G02")]
    examples += [frame[(frame.group == "G03") & (frame.kp == 0)].iloc[[0]],
                 frame[(frame.group == "G04") & (frame.tau_s == 0) & (frame.delay_frames == 0)].iloc[[0]]]
    for group in ("G05", "G12"):
        subset = frame[frame.group == group]
        base_id = subset.sort_values("delay_frames").iloc[-1].base_id
        examples.append(subset[subset.base_id == base_id])
    smoke = pd.concat(examples).reset_index(drop=True)
    return smoke.assign(env_id=np.arange(len(smoke)))


def make_env(cfg, rows):
    from aerial_balance_bench.environments.aerial_balance_env import AerialBalanceEnv

    env = AerialBalanceEnv(cfg=cfg)
    task = env.task
    native_reset = task.sample_reset
    goal = torch.as_tensor(rows.goal_m.to_numpy(), device=env.device, dtype=torch.float32)
    p0 = torch.as_tensor(rows.initial_pb_m.to_numpy(), device=env.device, dtype=torch.float32)

    def first_reset(plant, ids):
        # The task runs between robot reset and interface/human history initialization.
        native_reset(plant, ids)
        if len(ids) != env.num_envs:
            raise RuntimeError("The manifest must be installed on a full first reset")
        task.center[ids] = goal[ids]
        task.initial_ball_position[ids] = p0[ids]
        task.previous_abs_error[ids] = (p0[ids] - goal[ids]).abs()
        plant.set_ball_position_along_beam(ids, p0[ids])
        task.sample_reset = native_reset

    task.sample_reset = first_reset
    return env


def validate_reset(obs, env, rows):
    np.testing.assert_allclose(obs["policy"][:, 9].cpu(), rows.goal_m, rtol=0, atol=1e-7)
    np.testing.assert_allclose(obs["policy"][:, 0].cpu(), rows.initial_pb_m, rtol=0, atol=1e-4)
    feedback = env.robustness.human_behavior.feedback
    for p, attr in zip(PARAMS, ("kp", "kv", "ktheta", "bias", "delay", "tau", "startup")):
        actual = getattr(feedback, attr).flatten().cpu().numpy()
        np.testing.assert_array_equal(actual, rows[p].to_numpy().astype(actual.dtype))


def rollout(env, policy, rows, nt, seed, recorder, hover):
    obs, _ = env.reset(seed=seed)
    policy.reset()
    validate_reset(obs, env, rows)
    n = len(rows)
    missing = np.full(n, np.nan, dtype=np.float32)
    for k in range(nt):
        recorder.put(k, "observations", runner._tensor_to_numpy(obs["policy"]))
        recorder.put(k, "episode_id", hover.episode_ids)
        start = time.perf_counter()
        act = policy.act(obs)
        recorder.put(k, "policy_compute_time", time.perf_counter()-start)
        recorder.put(k, "actions", runner._tensor_to_numpy(act))
        state = {key: runner._tensor_to_numpy(v) for key, v in policy.get_state().items()}
        for key, v in state.items():
            recorder.put(k, "policy_"+key, v)
        obs, reward, term, trunc, info = env.step(act)
        terminated, truncated = runner._tensor_to_numpy(term), runner._tensor_to_numpy(trunc)
        for key, v in (("rewards", runner._tensor_to_numpy(reward)), ("terminated", terminated), ("truncated", truncated)):
            recorder.put(k, key, v)
        extras = runner._collect_step_extras(info)
        for key in EXTRA:
            if key not in extras:
                extras[key] = runner._tensor_to_numpy(info["step"][key])
        for key in (*runner.STEP_EXTRA_FIELDS, *EXTRA):
            recorder.put(k, "step_"+key, extras.get(key, missing))
        hover.update(state, extras, terminated, truncated)
        metrics = runner._collect_benchmark_metrics(info)
        for key, v in metrics.items():
            recorder.put(k, "benchmark_"+key, v)
        policy.reset((term | trunc).nonzero(as_tuple=False).flatten())
        if (k+1) % 300 == 0:
            print(f"Recorded {k+1}/{nt} physical steps", flush=True)
    hover.finish_uncompleted()
    return metrics


@torch.no_grad()
def collect(root: Path, group: str, device: str):
    from aerial_balance_bench.environments.aerial_balance_env import AerialBalanceEnvCfg

    m, table = read_prepared(root)
    smoke = group == "smoke"
    rows = smoke_rows(table) if smoke else table[table.group == group].reset_index(drop=True)
    n, nt = len(rows), 180 if smoke else STEPS
    plant_seed, drone_seed = sim_seeds(0 if smoke else int(group[1:]))
    config = m["config"]
    config["env"].update(num_envs=n, seed=plant_seed, device=device, episode_length_s=nt*DT)
    config["random_policy"]["seed"] = drone_seed
    config["logging"].update(root_dir=str(root.relative_to(REPO)), run_name=group)
    config["runner"].update(target_episodes=n, max_steps=nt)
    for evaluator in ("target_position_evaluator", "trajectory_tracking_evaluator", "unified_tracking_evaluator"):
        config[evaluator].update(num_eval_episodes=n, episode_length_s=nt*DT)
    config["robustness"].update(human_behavior_type="feedback_startup", human_ou_enabled=False)
    for key in PARAMS:
        config["robustness"]["human_feedback_"+key] = rows[key].tolist()
    cfg = runner._build_env_cfg(config, plant_seed, SimpleNamespace(num_envs=n, device=device), AerialBalanceEnvCfg())
    cfg.sim.device = device
    env = make_env(cfg, rows)
    start = time.monotonic()
    try:
        if env.step_dt != DT or env.max_episode_length != nt or list(env.observation_fields) != OBS:
            raise RuntimeError("Unexpected physical clock or observation layout")
        policy = runner.RandomPolicy(runner.RandomPolicyCfg.from_dict(config["random_policy"]), n, env.device, DT)
        hover = runner.HoverDiagnostics(n, DT, policy.cfg.max_velocity,
                                       runner.HoverDiagnosticsCfg(**config["runner"]["hover_diagnostics"]))
        with publish_directory(root / group) as out:
            runner.save_yaml(config, out / "input_config.yaml")
            runner.save_yaml(config, out / "resolved_config.yaml")
            meta = yaml.safe_load((REPO / "logs/human_behavior/middle_cooperative_human_random_target_03/resolved_run.yaml").read_text())
            meta.update(seed=plant_seed, num_envs=n, step_dt=DT, episode_length_s=nt*DT,
                        target_episodes=n, max_steps=nt, sim_device=device, config_path="resolved_config.yaml",
                        random_policy_requested=config["random_policy"], random_policy=config["random_policy"],
                        parameter_seed=drone_seed+1, noise_seed=drone_seed+2, first_episode_manifest="../prepared/episodes.csv",
                        manifest_signature=m["signature"], torch=str(torch.__version__), gpu=torch.cuda.get_device_name(device),
                        physics_dt_s=cfg.sim.dt, decimation=cfg.decimation)
            meta.update(env.task.get_config_info())
            runner.save_yaml(meta, out / "resolved_run.yaml")
            with TemporaryDirectory(dir=out, prefix=".fields-") as temp:
                recorder = FieldWriter(Path(temp), nt)
                final = rollout(env, policy, rows, nt, plant_seed, recorder, hover)
                raw = recorder.arrays
                index = episode_index(raw, rows, nt)
                index.to_csv(out / "episodes.csv", index=False)
                hover_summary = hover.summary()
                hover_summary.update(command_limits_pass=True, acceptance_pass=hover_summary["statistical_acceptance_pass"])
                runner.save_yaml(hover_summary, out / "hover_summary.yaml")
                pd.DataFrame(hover.rows).to_csv(out / "hover_episodes.csv", index=False)
                summary = dict(run_name=group, seed=plant_seed, config_path="resolved_config.yaml", num_envs=n,
                               target_episodes=n, completed_episodes=final["completed_episodes"], formal_episodes=n,
                               rollout_steps=nt, episode_length_s=nt*DT, interface_name="velocity",
                               mean_reward=float(raw["rewards"].mean()), policy_compute_time_mean=raw["policy_compute_time"].mean())
                for key in ("success_rate", "steady_state_error", "steady_state_error_std", "convergence_time",
                            "convergence_time_std", "climbing_time", "climbing_time_std", "evaluation_complete"):
                    summary[key] = final.get(key, np.nan)
                runner.append_csv_row(out / "summary.csv", {**summary, **{"benchmark_"+k:v for k,v in final.items()},
                                                          **{"hover_"+k:v for k,v in hover_summary.items()}})
                recorder.save(out)
            check_schema(out/"rollout.npz", m["schema"], nt, n)
            if smoke:
                parsed, _ = load_dataset(out)
                if len([e for e in parsed if e.episode_id == 0]) != n:
                    raise ValueError("Legacy loader smoke check failed")
            src = [Path(__file__), Path(runner.__file__), REPO / "baselines/random_policy.py",
                   REPO / "environments/aerial_balance_env.py", REPO / "environments/robustness/human_behavior.py",
                   REPO / "environments/robustness/robustness_manager.py", REPO / "environments/tasks/unified_tracking_task.py",
                   REPO / "environments/interfaces/velocity_interface.py", REPO / "environments/assets/drone_rope_plank.py",
                   REPO / "utils/drone_models/propulsor_model.py", REPO / "resources/asserts/drone_rope_plank_horizontal_slide_block.usd"]
            seal(out, m, group=group, formal_count=0 if smoke else n, num_envs=n, steps=nt,
                 elapsed_s=time.monotonic()-start, sources={str(p.relative_to(REPO)):sha256(p) for p in src})
        print(f"Committed {group}: {n} slots, elapsed {time.monotonic()-start:.1f}s", flush=True)
    finally:
        env.close()
