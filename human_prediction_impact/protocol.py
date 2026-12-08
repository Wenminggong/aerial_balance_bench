"""Pure configuration generation. No Isaac or CUDA imports."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path

import yaml

try:
    from ..utils.human_velocity_preview import BEHAVIOR_PREDICTORS, BUNDLE_PATH
except ImportError:
    from utils.human_velocity_preview import BEHAVIOR_PREDICTORS, BUNDLE_PATH

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = Path(__file__).parent / "configs/sine_300.yaml"
GRID_DESIGN = "delay_tau_grid"
GRID_CONFIG = DEFAULT_CONFIG.with_name("sine_delay_tau_grid.yaml")
GRID_ONLY_SOURCES = {
    GRID_CONFIG.relative_to(ROOT),
    Path("human_prediction_impact/run_delay_tau_grid.sh"),
    Path("human_prediction_impact/evaluation/grid_report.py"),
    Path("human_prediction_impact/evaluation/grid_preflight.py"),
}
METHODS = ("reactive", "measured_velocity", "augment_random_jerk", "oracle_sine")
HUMAN_BEHAVIORS = ("sine", "cooperative", "random-walk")
HUMAN_PROFILES = DEFAULT_CONFIG.with_name("composite_humans.yaml")
ARJ_PROFILES = DEFAULT_CONFIG.with_name("composite_arj.yaml")
SINE_FIELDS = ("amplitude_range", "period_s_range", "phase_rad_range", "human_max_acc")
OU_STREAM_VERSION = 1


def study_methods(cfg: dict) -> tuple[str, ...]:
    if cfg.get("human_behavior", "sine") == "sine":
        return METHODS
    return (*METHODS[:2], cfg.get("prediction_method", METHODS[2]))


def composite_profile(mode: str) -> dict:
    profiles = yaml.safe_load(HUMAN_PROFILES.read_text())
    return {**profiles["shared"], **profiles[mode]}


def load_protocol(path: Path = DEFAULT_CONFIG, *, human_behavior: str | None = None,
                  calibrated_arj: bool = False, physics_hz: int | None = None,
                  physics_failure_mode: str | None = None, passive_joint_armature: float | None = None) -> dict:
    cfg = yaml.safe_load(path.read_text())
    if not isinstance(cfg, dict):
        raise ValueError("Expected a protocol mapping")
    if physics_hz is not None:
        cfg["physics_hz"] = physics_hz
    if physics_failure_mode is not None:
        cfg["physics_failure_mode"] = physics_failure_mode
    expected = set(yaml.safe_load(DEFAULT_CONFIG.read_text()))
    if passive_joint_armature is not None:
        cfg["passive_joint_armature"] = passive_joint_armature
    if "passive_joint_armature" in cfg:
        inertia = cfg["passive_joint_armature"]
        if type(inertia) not in (float, int) or not math.isfinite(inertia) or inertia < 0:
            raise ValueError("passive_joint_armature must be finite and nonnegative (kg m²)")
        expected.add("passive_joint_armature")
    if "physics_failure_mode" in cfg:
        if cfg["physics_failure_mode"] not in ("raise", "isolate"):
            raise ValueError("physics_failure_mode must be raise or isolate")
        expected.add("physics_failure_mode")
    if cfg["physics_hz"] not in (180, 360):
        raise ValueError("Supported physics_hz values are 180 and 360")
    mode = cfg.get("human_behavior", human_behavior or "sine")
    if mode not in HUMAN_BEHAVIORS or (human_behavior is not None and mode != human_behavior):
        raise ValueError(f"Human behavior mismatch or unknown mode: {mode!r}, requested {human_behavior!r}")
    if calibrated_arj or "arj_parameters" in cfg:
        if mode == "sine":
            raise ValueError("Composite ARJ calibration requires random-walk or cooperative")
        parameters = yaml.safe_load(ARJ_PROFILES.read_text())[mode]
        if cfg.setdefault("arj_parameters", parameters) != parameters:
            raise ValueError(f"ARJ parameters differ from the calibrated {mode} profile")
        expected.add("arj_parameters")
    if mode != "sine":
        profile = composite_profile(mode)
        if "human_behavior" not in cfg:
            # Expand a design template; save the active profile in full on first launch.
            for key in SINE_FIELDS:
                if key not in cfg:
                    raise ValueError(f"Design template is missing {key}")
                del cfg[key]
            if "arj_parameters" not in cfg:
                cfg["prediction_method"] = BEHAVIOR_PREDICTORS[mode]
            cfg.update(human_behavior=mode, human_parameters=profile, ou_stream_version=OU_STREAM_VERSION)
        if "prediction_method" in cfg:
            if cfg["prediction_method"] != BEHAVIOR_PREDICTORS[mode] or "arj_parameters" in cfg:
                raise ValueError(f"Incompatible prediction method and ARJ settings for {mode}")
            expected.add("prediction_method")
        expected.difference_update(SINE_FIELDS)
        expected.update(("human_behavior", "human_parameters", "ou_stream_version"))
        if cfg.get("ou_stream_version") != OU_STREAM_VERSION:
            raise ValueError("Unknown OU stream version")
        if cfg.get("human_parameters") != profile:
            raise ValueError(f"Human parameters differ from the versioned {mode} profile")
        for key, value in profile.items():
            if key.endswith("_range"):
                if len(value) != 2 or not all(math.isfinite(v) for v in value) or not 0 <= value[0] <= value[1]:
                    raise ValueError(f"Invalid {key}")
            elif not math.isfinite(value) or (key.endswith("_min") and not 0 <= value <= profile[key[:-4]+"_max"]):
                raise ValueError(f"Invalid {key}")
    elif "human_behavior" in cfg:
        expected.add("human_behavior")
    if cfg.get("design") == GRID_DESIGN:
        expected.add("design")
    if set(cfg) != expected:
        raise ValueError(f"Protocol keys differ: {set(cfg) ^ expected}")
    for name in ("seed", "num_envs", "episodes", "control_hz", "physics_hz", "chunk_steps", "bootstrap_samples"):
        if type(cfg[name]) is not int or cfg[name] < (0 if name == "seed" else 1):
            raise ValueError(f"Invalid {name}")
    if cfg["num_envs"] != cfg["episodes"]:
        raise ValueError("One first episode per environment is required")
    # This entrypoint implements a fixed research protocol, not a generic sweep language.
    fixed = {"control_hz": 60, "episode_length_s": 20.0,
             "delay_steps": [0, 6, 12, 18, 24, 30], "tau_ms": [0, 100, 200, 300, 400, 500],
             "horizons": [5, 10, 15, 20, 25, 30], "delay_jitter": 2, "tau_jitter_ms": 20}
    if cfg.get("design") == GRID_DESIGN:
        fixed.update(delay_steps=[10, 20, 30], tau_ms=[100, 300, 500], horizons=[30])
    for key, value in fixed.items():
        if cfg[key] != value:
            raise ValueError(f"This study requires {key}={value}")
        if isinstance(value, list) and any(type(x) is not int for x in cfg[key]):
            raise ValueError(f"{key} requires integer levels")
    for name in ("budget_gib", "reserve_gib"):
        if not math.isfinite(cfg[name]) or cfg[name] <= 0:
            raise ValueError(f"Invalid {name}")
    if mode != "sine":
        return cfg
    for name in SINE_FIELDS[:3]:
        v = cfg[name]
        if len(v) != 2 or not all(math.isfinite(x) for x in v) or v[0] > v[1]:
            raise ValueError(f"Invalid {name}")
    if not math.isfinite(cfg["human_max_acc"]) or cfg["human_max_acc"] <= 0:
        raise ValueError("Invalid human_max_acc")
    if cfg["amplitude_range"][0] < 0 or cfg["period_s_range"][0] <= 0:
        raise ValueError("Amplitude must be nonnegative; period must be positive")
    if 2 * math.pi * cfg["amplitude_range"][1] / cfg["period_s_range"][0] > cfg["human_max_acc"]:
        raise ValueError("Sine acceleration exceeds human_max_acc")
    return cfg


@dataclass(frozen=True)
class Condition:
    delay: int = 0
    tau_ms: int = 0
    horizon: int = 30

    @property
    def key(self) -> str:
        return f"d{self.delay:02d}_tau{self.tau_ms:03d}_n{self.horizon:02d}"

    @property
    def coarse(self) -> bool:
        return (self.delay in (0, 18, 30) and self.tau_ms in (0, 300, 500)
                and self.horizon in (5, 15, 30))


def conditions(cfg: dict) -> list[Condition]:
    if cfg.get("design") == GRID_DESIGN:
        return [Condition(d, tau, cfg["horizons"][0]) for d in cfg["delay_steps"] for tau in cfg["tau_ms"]]
    all_conditions = ([Condition(delay=d) for d in cfg["delay_steps"]]
                      + [Condition(tau_ms=t) for t in cfg["tau_ms"]]
                      + [Condition(horizon=n) for n in cfg["horizons"]])
    unique = list(dict.fromkeys(all_conditions))
    return sorted(unique, key=lambda c: not c.coarse)  # stable: anchor first


def tasks(cfg: dict) -> list[dict]:
    return [{"id": f"{c.key}/{method}", "condition": asdict(c), "method": method,
             **({} if cfg.get("design") == GRID_DESIGN else {"coarse": c.coarse})}
            for c in conditions(cfg) for method in study_methods(cfg)]


def preflight_tasks(cfg: dict | None = None) -> list[dict]:
    methods = study_methods(cfg or {})
    if cfg and cfg.get("design") == GRID_DESIGN:
        cases = [(conditions(cfg)[-1], m) for m in methods]
    else:
        cases = [(Condition(), m) for m in methods]
        cases += [(Condition(delay=30), methods[2]), (Condition(tau_ms=500), methods[2]),
                  (Condition(horizon=5), methods[2])]
    return [{"id": f"preflight/{c.key}/{m}", "condition": asdict(c), "method": m,
             "preflight": True} for c, m in cases]


def generate_configs(cfg: dict, task: dict, study: Path, attempt: Path) -> tuple[dict, dict]:
    c = Condition(**task["condition"])
    n = 4 if task.get("preflight") else cfg["num_envs"]
    mode = cfg.get("human_behavior", "sine")
    if task["method"] not in study_methods(cfg):
        raise ValueError(f"Unsupported method {task['method']} for {mode}")
    template = "unified_tracking_human_sine.yaml" if mode == "sine" else "unified_tracking_constant.yaml"
    env = yaml.safe_load((ROOT / "environments/configs" / template).read_text())
    # Scheduling/logging belong to the generated run config, not the plant.
    env.pop("runner", None)
    env.pop("logging", None)
    env["env"].update(num_envs=n, episode_length_s=cfg["episode_length_s"], seed=cfg["seed"])
    env["unified_tracking_task"].update(
        trajectory_types=["constant"], trajectory_type_weights=[1.], constant_goal_range=[.1, .6],
        constant_initialization_mode="independent_uniform", initial_ball_position_range=[.1, .6],
        min_initial_reference_distance=.05)
    env["sim"] = {"dt": 1 / cfg["physics_hz"], "decimation": cfg["physics_hz"] // cfg["control_hz"]}
    if "passive_joint_armature" in cfg:
        env["sim"]["passive_joint_armature"] = cfg["passive_joint_armature"]
    if cfg["physics_hz"] != 180:
        env["velocity_interface"]["propulsor_reference_dt_s"] = 1 / 180
    env["reference_preview"].update(enabled=True, future_steps=60)
    r = env["robustness"]
    tau = c.tau_ms / 1000
    r.update(enabled=True, ball_mass_variation_enabled=False, controller_gain_variation_enabled=False,
             action_delay_enabled=c.delay > 0, delay_step=c.delay,
             delay_step_choices=list(range(c.delay-2, c.delay+3)) if c.delay else [],
             velocity_response_enabled=True, velocity_response_tau_s_range=[tau-.02, tau+.02] if tau else [0., 0.],
             velocity_response_gain_range=[1., 1.], velocity_response_bias_range=[0., 0.],
             velocity_response_noise_mode="none", velocity_response_noise_std_range=[0., 0.],
             external_disturbance_enabled=True, human_behavior_type=mode)
    if mode == "sine":
        r.update(human_sine_velocity_amplitude_range=cfg["amplitude_range"],
                 human_sine_period_s_range=cfg["period_s_range"], human_sine_phase_rad_range=cfg["phase_rad_range"],
                 human_vel_max_acc=cfg["human_max_acc"])
    else:
        r.update(deepcopy(cfg["human_parameters"]))
    env["unified_tracking_evaluator"].update(num_eval_episodes=n, episode_length_s=cfg["episode_length_s"])
    overrides = {"build_root": str(study / "build_cache"),
                 "human_motion": {"enabled": task["method"] != "reactive",
                                  "method": task["method"] if task["method"] != "reactive" else "measured_velocity"},
                 "response": {"enabled": True, "tau_s": tau, "gain": 1., "bias": 0.},
                 "solver": {"n_horizon": c.horizon, "qp_solver_cond_N": min(10, c.horizon),
                            "num_threads_in_batch_solve": 1},
                 "state_predictor": {"enabled": True, "delay_step": c.delay,
                                     "velocity_response_enabled": True, "velocity_response_tau_s": tau,
                                     "velocity_response_gain": 1., "velocity_response_bias": 0.}}
    if task["method"] == "augment_random_jerk" and "arj_parameters" in cfg:
        overrides["human_motion"]["arj"] = deepcopy(cfg["arj_parameters"])
    run = {"env_config": str(attempt / "environment.yaml"),
           "policy_config": str(ROOT / "baselines/configs/acados_nmpc_unified.yaml"),
           "seed": cfg["seed"], "policy_overrides": overrides,
           "runner": {"target_episodes": n, "max_steps": round(cfg["episode_length_s"] * cfg["control_hz"]),
                      "save_rollout": False, "stop_on_target_episodes": False, "render": False},
           "logging": {"root_dir": str(attempt.parent), "run_name": attempt.name},
           "human_prediction_impact": {"protocol": deepcopy(cfg), "task": deepcopy(task), "study": str(study)}}
    return env, run


def source_files() -> list[Path]:
    folders = ["human_prediction_impact", "baselines", "environments", "utils"]
    result = []
    for folder in folders:
        for p in (ROOT / folder).rglob("*"):
            if p.suffix in (".py", ".yaml", ".sh") and not any(
                part in ("results", "__pycache__", "tests", "build") for part in p.relative_to(ROOT).parts
            ):
                result.append(p)
    result.append(ROOT / "scripts/acados_nmpc_unified_eval.py")
    if (ROOT / "assets").exists():
        result.extend((ROOT / "assets").rglob("*.usd*"))
    return sorted(set(result))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(cfg: dict) -> tuple[str, dict[str, str]]:
    grid = cfg.get("design") == GRID_DESIGN
    mode = cfg.get("human_behavior", "sine")
    excluded = set() if grid else GRID_ONLY_SOURCES.copy()
    if "prediction_method" not in cfg:
        excluded.add(BUNDLE_PATH.relative_to(ROOT))
    if "arj_parameters" not in cfg:
        excluded.add(ARJ_PROFILES.relative_to(ROOT))
    if mode == "sine":
        excluded.add(HUMAN_PROFILES.relative_to(ROOT))
    else:
        excluded.discard(Path("human_prediction_impact/evaluation/grid_preflight.py"))
    hashes = {str(p.relative_to(ROOT)): sha256(p) for p in source_files() if p.relative_to(ROOT) not in excluded}
    digest = hashlib.sha256(json.dumps({"protocol": cfg, "sources": hashes}, sort_keys=True).encode()).hexdigest()
    prefix = f"{mode}_delay_tau_grid" if grid else mode
    return f"{prefix}_{cfg['num_envs']}_{digest[:16]}", hashes
