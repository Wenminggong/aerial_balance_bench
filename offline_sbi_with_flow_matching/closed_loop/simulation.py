"""Headless physical rollouts. Only the OU component is replayed."""
from __future__ import annotations

import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import torch

from baselines.random_policy import RandomPolicy, RandomPolicyCfg
from refine_offline_human_intent_estimation.data.core import sha256
from ..protocol import DT, REPO, dump_json, publish_directory
from .protocol import PARAMS, read_manifest

FIELDS = ("pb_before", "vb_before", "theta_before", "pb", "vb", "theta", "human_pos_z",
          "human_vel_z", "human_target_vel_z", "human_desired_vel_z", "ramped", "delayed",
          "drz", "vrz", "ou", "drone_action", "termination_ball", "termination_theta",
          "termination_task", "terminated", "truncated")
STEPS_SMOKE = 180


def case_dir(root: Path, stage: str, profile: str, goal: float) -> Path:
    return root / ("smoke" if stage == "smoke" else "cases") / profile / f"g{round(100 * goal):02d}"


def checked_case(path: Path, signature: str) -> dict:
    meta = json.loads((path / "case.json").read_text())
    if meta["signature"] != signature or sha256(path / "trajectory.npz") != meta["trajectory_sha256"]:
        raise ValueError(f"Case signature mismatch: {path}")
    return meta


def record_physics(root, cfg, device):
    files = ("environments/aerial_balance_env.py", "environments/assets/drone_rope_plank.py",
             "environments/interfaces/velocity_interface.py", "environments/robustness/human_behavior.py",
             "environments/robustness/robustness_manager.py", "baselines/random_policy.py",
             "utils/drone_models/propulsor_model.py", "resources/asserts/drone_rope_plank_horizontal_slide_block.usd")
    try:
        lab_version = version("omni-isaac-lab")
    except PackageNotFoundError:
        lab_version = None  # Source checkouts can be loaded directly through Kit.
    runtime = dict(device=str(device), torch=str(torch.__version__), cuda=torch.version.cuda,
                   gpu=torch.cuda.get_device_name(device) if torch.device(device).type == "cuda" else None,
                   isaac_lab_extension=lab_version, physics_dt_s=cfg.sim.dt,
                   decimation=cfg.decimation, beam_bounds_m=[cfg.beam_position_min, cfg.beam_position_max],
                   max_theta_rad=float(cfg.max_theta), rotor_initial_throttle=cfg.velocity_interface.init_throttle_min,
                   rotor_initial_force_N=cfg.velocity_interface.init_single_propeller_force_min,
                   rotor_initial_torque_Nm=list(cfg.velocity_interface.init_single_propeller_torque_min),
                   sha256={f: sha256(REPO / f) for f in files})
    file = root / "physics.json"
    if file.exists():
        if json.loads(file.read_text()) != runtime:
            raise ValueError("Physics code, device or reset settings have changed; use a fresh run ID")
    else:
        dump_json(file, runtime)


def env_config(m, profiles, npaths, goal, device):
    # Import only after AppLauncher has enabled the Isaac extensions.
    from scripts.random_policy_eval import _build_env_cfg
    from aerial_balance_bench.environments.aerial_balance_env import AerialBalanceEnvCfg

    args = SimpleNamespace(num_envs=npaths * len(profiles), device=device)
    cfg = _build_env_cfg(m["config"], m["seed"], args, AerialBalanceEnvCfg())
    cfg.sim.device = device
    task = cfg.unified_tracking_task
    task.constant_initialization_mode = "fixed"
    task.fixed_initial_ball_position = m["p0"]
    task.constant_goal_range = (goal, goal)
    for field in ("init_throttle", "init_single_propeller_force", "init_single_propeller_torque"):
        low, high = (getattr(cfg.velocity_interface, field + suffix) for suffix in ("_min", "_max"))
        mid = (np.asarray(low) + high) / 2
        midpoint = float(mid) if mid.ndim == 0 else tuple(mid.tolist())
        for suffix in ("_min", "_max"):
            setattr(cfg.velocity_interface, field + suffix, midpoint)
    modes = {m["profiles"][name]["mode"] for name in profiles}
    if len(modes) != 1:
        raise ValueError("A simulation batch requires one controller structure")
    mode = modes.pop()
    cfg.robustness.external_disturbance_enabled = mode != "disabled"
    if mode != "disabled":
        cfg.robustness.human_behavior_type = mode
    if mode == "feedback_startup":
        for k in PARAMS:
            values = np.repeat([m["profiles"][p][k] for p in profiles], npaths)
            setattr(cfg.robustness, "human_feedback_" + k, tuple(values.tolist()))
    return cfg


@torch.no_grad()
def batch(root, m, sources, stage, profiles, goal, device):
    npaths = 2 if stage == "smoke" else len(m["disturbance_ids"])
    horizon = STEPS_SMOKE if stage == "smoke" else m["steps"]
    ids = sources["ids"][:npaths]
    cfg = env_config(m, profiles, npaths, goal, device)
    record_physics(root, cfg, device)
    from aerial_balance_bench.environments.aerial_balance_env import AerialBalanceEnv
    env = AerialBalanceEnv(cfg=cfg)
    try:
        if env.step_dt != m["dt"] or env.max_episode_length != m["steps"]:
            raise ValueError("Physics clock differs from the archived protocol")
        obs, info = env.reset(seed=m["seed"])
        initial = obs["policy"].cpu().numpy().copy()
        init_hand = info["step"]["human_vel_z"].cpu().numpy().copy()
        if (initial.shape != (env.num_envs, 11) or np.max(abs(initial[:, 0] - m["p0"])) > 1e-4
                or not np.allclose(initial[:, 9], goal) or np.max(abs(initial[:, [1, 3]])) > 1e-5):
            raise ValueError("Unexpected initial position, derivatives, angle or target")
        human = env.robustness.human_behavior
        if profiles == ["middle_pid"]:
            for k in ("angle_kp", "angle_ti", "angle_td", "vel_kp", "ou_theta", "ou_sigma"):
                getattr(human, k)[:, 0] = torch.as_tensor(sources["pid_" + k][:npaths], device=env.device)
            # Independent of global RNG draws performed by the plant or by partial resets.
            human.ou_generator = torch.Generator(device=env.device).manual_seed(m["seed"] + 3)
        policy = RandomPolicy(RandomPolicyCfg.from_dict(m["config"]["random_policy"]),
                              env.num_envs, env.device, DT)
        ou = torch.as_tensor(sources["ou"][:horizon, :npaths], device=env.device).repeat(1, len(profiles))
        record = torch.empty((horizon, env.num_envs, len(FIELDS)), device=env.device)
        for k in range(horizon):
            pre = obs["policy"]
            action = policy.act(obs, ou_velocity=ou[k])
            obs, _, terminated, truncated, info = env.step(action)
            s = info["step"]
            values = [pre[:, 0], pre[:, 1], pre[:, 3],
                      *(s[name] for name in FIELDS[3:10]),
                      s.get("human_feedback_ramped_z", s["human_behavior_target_vel_z"]),
                      s.get("human_feedback_delayed_z", s["human_behavior_target_vel_z"]),
                      s["drz"], s["vrz"], ou[k], action[:, 0], s["termination_ball"],
                      s["termination_theta"], s["termination_task"], terminated, truncated]
            torch.stack(values, dim=1, out=record[k])
        trace = record.cpu().numpy()
    finally:
        env.close()

    for j, name in enumerate(profiles):
        path = case_dir(root, stage, name, goal)
        if path.exists():
            checked_case(path, m["signature"])
            continue
        selection = slice(j * npaths, (j + 1) * npaths)
        data = trace[:, selection].copy()
        done = data[:, :, -2:].any(axis=2)
        if stage != "smoke" and not done.any(axis=0).all():
            raise ValueError(f"Missing terminal transition for {name}, goal {goal}")
        lengths = np.where(done.any(0), np.argmax(done, axis=0) + 1, horizon)
        for col, length in enumerate(lengths):
            if not np.isfinite(data[:length, col]).all():
                raise ValueError(f"Nonfinite recorded state for {name}, OU {ids[col]}")
            data[length:, col] = np.nan
        with publish_directory(path) as out:
            np.savez_compressed(out / "trajectory.npz", fields=FIELDS, trace=data, ids=ids,
                                lengths=lengths, initial=initial[selection], initial_hand=init_hand[selection])
            dump_json(out / "case.json", dict(profile=name, goal=goal, stage=stage,
                      signature=m["signature"], trajectory_sha256=sha256(out / "trajectory.npz")))
        print(f"Saved {name} g={goal} n={npaths} shortest={min(lengths) * DT:.2f}s", flush=True)


def smoke_checks(root: Path, m: dict) -> dict:
    checks = {}
    for person in ("A", "B"):
        for goal in (m["goals"][0], m["goals"][-1]):
            path = case_dir(root, "smoke", person, goal)
            checked_case(path, m["signature"])
            with np.load(path / "trajectory.npz") as f:
                tr = f["trace"]
                if not np.all(f["lengths"] == STEPS_SMOKE):
                    raise ValueError("Physical smoke trial terminated before the wiring check")
                cmd, meas = (tr[:, :, FIELDS.index(k)] for k in ("human_target_vel_z", "human_vel_z"))
                excursion = float(np.max(np.abs(tr[:, :, FIELDS.index("pb")] - m["p0"])))
                if (np.mean(cmd * meas) <= 0 or np.max(np.abs(meas)) < 1e-4 or excursion < 1e-4):
                    raise ValueError(f"Endpoint servo or ball did not respond in {path}")
                checks[f"{person}_{goal}"] = dict(max_ball_excursion_m=excursion,
                        servo_rmse_m_s=float(np.sqrt(np.mean((cmd - meas) ** 2))))
    return checks


def run(root: Path, stage: str, device: str, headless: bool):
    m = read_manifest(root)
    if stage != "smoke":
        smoke_checks(root, m)
    if stage == "sensitivity":
        for name in ("A", "B", "middle_pid", "zero"):
            for goal in m["goals"]:
                checked_case(case_dir(root, "primary", name, goal), m["signature"])
    groups = ([["A", "B"]] if stage == "smoke" else [["A", "B"], ["middle_pid"], ["zero"]]
              if stage == "primary" else [[n for n in m["profiles"] if "_near" in n]])
    goals = (m["goals"][0], m["goals"][-1]) if stage == "smoke" else m["goals"]
    pending = []
    for names in groups:
        for g in goals:
            paths = [case_dir(root, stage, n, g) for n in names]
            for path in paths:
                if path.exists():
                    checked_case(path, m["signature"])
            if not all(p.exists() for p in paths):
                pending.append((names, g))
    for names, goal in pending:
        # Kit 4.2 can terminate its interpreter when a scene is unloaded. Verify
        # committed outputs from the parent process even on a zero exit code.
        print(f"Running {stage} {names} goal={goal}", flush=True)
        subprocess.run([sys.executable, "-m", __package__ + ".worker", str(root), stage,
                        str(goal), device, str(int(headless)), *names], check=True)
        for name in names:
            checked_case(case_dir(root, stage, name, goal), m["signature"])
    if stage == "smoke":
        dump_json(root / "smoke/checks.json", smoke_checks(root, m))
