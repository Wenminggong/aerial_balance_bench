"""Configuration resolution without Isaac, acados generation, or output writes."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import yaml

from .scheduling import TargetScheduleCfg

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "online_human_intent_control/configs/default.yaml"
METHOD_VARIANTS = {"window_average": "full", "bayes_continuous": "response"}


def read_yaml(path: Path) -> dict:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    return value


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_path(value: str, base: Path = ROOT) -> Path:
    raw = Path(value).expanduser()
    if raw.is_absolute():
        return raw.resolve()
    for root in (ROOT, base):
        if (root / raw).exists():
            return (root / raw).resolve()
    return (ROOT / raw).resolve()


def merge(base: dict, override: dict) -> dict:
    result = deepcopy(base)
    for key, value in override.items():
        result[key] = merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else deepcopy(value)
    return result


def known(values: dict, keys, section: str):
    if not isinstance(values, dict):
        raise ValueError(f"{section} must be a mapping")
    unknown = set(values) - set(keys)
    if unknown:
        raise ValueError(f"Unknown field(s) in {section}: {sorted(unknown)}")


def positive(value, name: str, *, integer=False, zero=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite numeric")
    if value < 0 or (not zero and value == 0) or (integer and not isinstance(value, int)):
        raise ValueError(f"Invalid {name}: {value}")
    return value


def validate_environment_values(environment: dict):
    """Reject invalid exposed physics values before importing any Isaac module."""
    def check(values, path="environment"):
        for key, value in values.items():
            name = f"{path}.{key}"
            if isinstance(value, dict):
                check(value, name)
            elif isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            if key.endswith("_enabled") or key in ("enabled", "human_pos_feedback_sample", "recompute_ball_inertia"):
                if not isinstance(value, bool):
                    raise ValueError(f"{name} must be boolean")
            if key.endswith("_range"):
                if not isinstance(value, (list, tuple)) or len(value) != 2:
                    raise ValueError(f"{name} must contain two bounds")
                if any(isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) for v in value) or value[0] > value[1]:
                    raise ValueError(f"{name} must have finite ordered bounds")
            if key.endswith("_min") and key[:-4] + "_max" in values:
                upper = values[key[:-4] + "_max"]
                if value > upper:
                    raise ValueError(f"{name} exceeds its maximum")
    check(environment)
    robust = environment["robustness"]
    for key, value in robust.items():
        if key.startswith("human_") and isinstance(value, (int, float)) and not isinstance(value, bool):
            if "_wd" not in key and "_wc" not in key:
                positive(value, key, zero=True)
        if key.endswith("_range") and any(part in key for part in ("tau_s", "noise_std", "ou_theta", "ou_sigma", "gain", "mass")):
            positive(value[0], key, zero=not any(part in key for part in ("gain", "mass")))
    for key in ("velocity_response_noise_clip", "velocity_response_max_abs_velocity", "external_disturbance_ou_clip"):
        if key in robust:
            positive(robust[key], key, zero=True)
    for key in ("velocity_response_sim_tau_s", "velocity_response_sim_gain"):
        if key in robust:
            positive(robust[key], key)
    if robust.get("velocity_response_sim_max_abs_velocity", 0) != 0:
        raise ValueError("velocity_response_sim_max_abs_velocity must be zero")
    if robust.get("velocity_response_noise_mode", "none") not in ("none", "gaussian", "ou"):
        raise ValueError("Unknown velocity_response_noise_mode")
    e, task = environment["env"], environment["unified_tracking_task"]
    if (e.get("beam_position_min", 0), e.get("beam_position_max", .7)) != (0, .7):
        raise ValueError("Frozen estimation requires original beam bounds [0, 0.7]")
    for key in ("plank_length", "rope_length", "max_theta", "r_holder"):
        if key in e:
            positive(e[key], key)
    for key in ("constant_goal_range", "initial_ball_position_range"):
        if not 0 <= task[key][0] <= task[key][1] <= .7:
            raise ValueError(f"{key} must lie in [0, 0.7]")
    if task["constant_initialization_mode"] not in ("fixed", "on_reference", "independent_uniform"):
        raise ValueError("Unknown constant_initialization_mode")
    if not 0 <= task.get("fixed_initial_ball_position", .35) <= .7:
        raise ValueError("fixed_initial_ball_position must lie in [0, 0.7]")
    distance = positive(task["min_initial_reference_distance"], "min_initial_reference_distance", zero=True)
    if task["constant_initialization_mode"] == "independent_uniform":
        low, high = task["initial_ball_position_range"]
        g_low, g_high = task["constant_goal_range"]
        worst_goal = max(g_low, min(g_high, (low + high) / 2))
        if max(abs(low - worst_goal), abs(high - worst_goal)) < distance:
            raise ValueError("min_initial_reference_distance cannot be satisfied for all goals")
    weights = task.get("trajectory_type_weights", [])
    if weights and (len(weights) != 1 or not isinstance(weights[0], (float, int)) or not math.isfinite(weights[0]) or weights[0] <= 0):
        raise ValueError("Constant trajectory weight must be positive")
    for key in ("target_zone", "steady_state_window_s"):
        positive(environment["unified_tracking_evaluator"][key], key)


def frozen_estimator(cfg: dict, base: Path) -> tuple[dict, dict]:
    if cfg["method"] == "bayes_changepoint":
        known(cfg, {"method", "source_run", "selection_key", "changepoint_selection"}, "estimator")
        parent = {key: cfg[key] for key in ("source_run", "selection_key")}
        spec, source = frozen_estimator(dict(parent, method="bayes_continuous"), base)
        selection = resolve_path(cfg.get("changepoint_selection",
            "online_human_intent_control/results/intent_change_replay_20261203_001/protocol/selection.yaml"), base)
        frozen = read_yaml(selection)
        holding = positive(frozen["methods"]["changepoint"], "holding_seconds")
        if frozen["grid"] != [129, 24] or not frozen["constraints_met"]["changepoint"]:
            raise ValueError("Expected a validated frozen changepoint grid and feasible selection")
        sources = selection.with_name("sources.yaml")
        if digest(sources) != frozen["sources_sha256"] or read_yaml(sources)["settings"]["spec"] != spec:
            raise ValueError("Blind replay response model differs from the selected online model")
        spec = dict(spec, holding_seconds=holding, grid=frozen["grid"])
        source.update(method=cfg["method"], variant="response_changepoint", spec=deepcopy(spec),
                      selection_path=str(selection), selection_sha256=digest(selection),
                      replay_sources_path=str(sources), replay_sources_sha256=digest(sources))
        return spec, source
    known(cfg, {"method", "source_run", "selection_key"}, "estimator")
    method = cfg["method"]
    if method not in METHOD_VARIANTS:
        raise ValueError(f"Unsupported estimator: {method}")
    source = resolve_path(cfg["source_run"], base)
    key = str(cfg["selection_key"])
    path = source / "methods" / method / METHOD_VARIANTS[method] / "selected_configs.yaml"
    selected = read_yaml(path)
    if key not in selected or not isinstance(selected[key], dict):
        raise ValueError(f"Missing selection key {key!r}: {path}")
    spec = deepcopy(selected[key])
    if method == "window_average":
        if set(spec) != {"seconds"}:
            raise ValueError("Invalid frozen window_average spec")
        positive(spec["seconds"], "window seconds")
    else:
        expected = {"representation", "spacing", "delay_seconds", "response_seconds", "point_estimate", "posterior"}
        if set(spec) != expected or spec["representation"] != "continuous" or spec["point_estimate"] != "median":
            raise ValueError("Expected continuous Bayesian median configuration")
        if spec["delay_seconds"] != 0:
            raise ValueError("Only zero added estimator delay is supported")
        positive(spec["response_seconds"], "response_seconds")
        required = {"sigma", "prior_kp_scale", "prior_kv_scale", "relative_tolerance", "absolute_tolerance",
                    "quantile_tolerance", "initial_panels", "max_panels"}
        if not isinstance(spec["posterior"], dict) or not required <= set(spec["posterior"]):
            raise ValueError("Incomplete frozen posterior parameters; defaults are not substituted")
        try:
            from ..refine_offline_human_intent_estimation.methods.bayesian.conditional import PosteriorSpec
        except ImportError:
            from refine_offline_human_intent_estimation.methods.bayesian.conditional import PosteriorSpec
        posterior = PosteriorSpec(**spec["posterior"])
        if (posterior.lower, posterior.upper, posterior.reference) != (0., .7, .35):
            raise ValueError("Frozen estimator must use the original [0, 0.7] support")
    source_cfg_path = source / "resolved_config.yaml"
    source_cfg = read_yaml(source_cfg_path)
    if source_cfg.get("suite") != "simulation_02":
        raise ValueError("Estimator source must be simulation_02")
    return spec, {"method": method, "variant": METHOD_VARIANTS[method], "selection_key": key,
                  "source_file": str(path), "sha256": digest(path), "spec": deepcopy(spec),
                  "source_config_file": str(source_cfg_path), "source_config_sha256": digest(source_cfg_path),
                  "source_sample_rate_hz": float(source_cfg["sample_rate_hz"])}


def resolve_policy(values: dict, environment: dict, dt: float) -> dict:
    """Resolve nominal parameters; never read per-episode randomized parameters."""
    try:
        from ..baselines.acados_nmpc_policy import AcadosNMPCPolicyCfg
        from ..baselines.acados_nmpc_core import AcadosNMPCControllerCfg, validate_controller_cfg
        from ..baselines.model_state_predictor import VelocityModelStatePredictor
    except ImportError:
        from baselines.acados_nmpc_policy import AcadosNMPCPolicyCfg
        from baselines.acados_nmpc_core import AcadosNMPCControllerCfg, validate_controller_cfg
        from baselines.model_state_predictor import VelocityModelStatePredictor
    cfg = AcadosNMPCPolicyCfg.from_dict(values)
    e, interface, robust = (environment[k] for k in ("env", "velocity_interface", "robustness"))
    physical = {"plank_length": e.get("plank_length", 1.06), "rope_length": e.get("rope_length", .9),
                "ball_position_offset": e.get("plank_slide_length", .03) + e.get("beam_block_offset", .30),
                "gravity": 9.81, "ball_mass": .0005, "ball_radius": .023}
    for name, value in physical.items():
        if getattr(cfg.model, name) == "auto":
            setattr(cfg.model, name, float(value))
    for name in ("max_acc", "max_velocity"):
        if getattr(cfg.constraints, name) == "auto":
            setattr(cfg.constraints, name, interface[name])
        if not math.isclose(getattr(cfg.constraints, name), interface[name], abs_tol=1e-10):
            raise ValueError(f"NMPC constraints.{name} must match the interface")
    if cfg.solver.step_dt == "auto":
        cfg.solver.step_dt = dt
    if not math.isclose(cfg.solver.step_dt, dt, rel_tol=0, abs_tol=1e-10):
        raise ValueError("NMPC step_dt must match the environment")
    if not cfg.response.enabled:
        cfg.response.tau_s, cfg.response.gain, cfg.response.bias = 0., 1., 0.
    for name in ("tau_s", "gain", "bias"):
        if getattr(cfg.response, name) == "auto":
            if robust.get("enabled") and robust.get("velocity_response_enabled"):
                low, high = robust[f"velocity_response_{name}_range"]
                if low != high:
                    raise ValueError(f"Set explicit nominal response.{name} for randomized responses")
                value = low
            else:
                value = robust.get(f"velocity_response_sim_{name}", {"tau_s": .1, "gain": 1.013, "bias": -.00056}[name])
            setattr(cfg.response, name, value)
    positive(cfg.response.tau_s, "response.tau_s", zero=True)
    positive(cfg.response.gain, "response.gain")
    if not math.isfinite(cfg.response.bias):
        raise ValueError("response.bias must be finite")
    predictor = cfg.state_predictor
    predictor.resolve_delay_step_from_robustness(SimpleNamespace(**robust))
    choices = robust.get("delay_step_choices", []) or []
    if len(set(choices)) > 1:
        raise ValueError("Online handoff currently requires fixed action delay")
    delay = (choices[0] if choices else robust.get("delay_step", 0)) if robust.get("enabled") and robust.get("action_delay_enabled") else 0
    positive(delay, "delay_step", integer=True, zero=True)
    actual_predictor_delay = predictor.delay_step if predictor.enabled else 0
    if actual_predictor_delay != delay:
        raise ValueError("Predictor delay must match the fixed environment action delay")
    if predictor.step_dt == "auto" or predictor.step_dt <= 0:
        predictor.step_dt = dt
    for name in ("max_acc", "max_velocity"):
        if getattr(predictor, name) == "auto":
            setattr(predictor, name, interface[name])
        if getattr(predictor, name) != interface[name]:
            raise ValueError(f"Predictor {name} must match the interface")
    if not math.isclose(predictor.step_dt, dt, rel_tol=0, abs_tol=1e-10):
        raise ValueError("Predictor step_dt must match the environment")
    for name in (*physical, "ball_inertia_ratio", "epsilon"):
        if getattr(predictor, name) == "auto":
            setattr(predictor, name, getattr(cfg.model, name))
    for name in ("tau_s", "gain", "bias"):
        field = "velocity_response_" + name
        if getattr(predictor, field) == "auto":
            setattr(predictor, field, getattr(cfg.response, name))
        if actual_predictor_delay and predictor.velocity_response_enabled and getattr(predictor, field) != getattr(cfg.response, name):
            raise ValueError(f"Predictor {field} must match nominal NMPC response")
    if predictor.velocity_response_max_abs_velocity == "auto":
        predictor.velocity_response_max_abs_velocity = 0.
    if actual_predictor_delay and predictor.velocity_response_enabled and predictor.velocity_response_max_abs_velocity != 0:
        raise ValueError("Predictor response clipping must be zero; limits belong to the interface")
    for name in (*physical, "ball_inertia_ratio"):
        if not math.isclose(getattr(predictor, name), getattr(cfg.model, name), rel_tol=0, abs_tol=1e-9):
            raise ValueError(f"Predictor model.{name} must match NMPC")
    preview = environment["reference_preview"]
    if not preview["enabled"] or preview["future_steps"] < actual_predictor_delay + cfg.solver.n_horizon:
        raise ValueError("reference_preview.future_steps must cover D + NMPC horizon")
    validate_controller_cfg(AcadosNMPCControllerCfg(model=cfg.model, objective=cfg.objective,
        constraints=cfg.constraints, solver=cfg.solver, human_motion=cfg.human_motion))
    VelocityModelStatePredictor(predictor, 1, "cpu")  # CPU validation only; no OCP construction.
    return asdict(cfg)


def load_experiment(path: str | Path = DEFAULT_CONFIG, overrides: dict | None = None) -> dict:
    path = Path(path).expanduser().resolve()
    original = read_yaml(path)
    cfg = merge(original, overrides or {})
    known(cfg, {"env_config", "policy_config", "env_overrides", "policy_overrides", "human_profiles",
                "human_group", "seed", "estimator", "control", "hover", "runner", "logging", "velocity_weighting", "goal_switch"}, "experiment")
    known(cfg["runner"], {"target_episodes", "max_steps", "render", "save_rollout", "first_episode_only", "archive_profile", "estimator_workers"}, "runner")
    if not isinstance(cfg["runner"].get("first_episode_only", False), bool):
        raise ValueError("runner.first_episode_only must be boolean")
    if cfg["runner"].get("archive_profile", "full") not in ("full", "compact", "weighted"):
        raise ValueError("runner.archive_profile must be full, compact or weighted")
    known(cfg["logging"], {"root_dir", "run_name"}, "logging")
    schedule = TargetScheduleCfg(**cfg["control"])
    positive(cfg["seed"], "seed", integer=True, zero=True)
    positive(cfg["runner"]["target_episodes"], "target_episodes", integer=True)
    if cfg["runner"].get("max_steps") is not None:
        positive(cfg["runner"]["max_steps"], "max_steps", integer=True)
    for name in ("render", "save_rollout"):
        if not isinstance(cfg["runner"][name], bool):
            raise ValueError(f"runner.{name} must be boolean")
    sources = {name: resolve_path(cfg[name], path.parent) for name in ("env_config", "policy_config", "human_profiles")}
    profiles = read_yaml(sources["human_profiles"])
    if cfg["human_group"] not in ("weak", "middle", "strong") or cfg["human_group"] not in profiles:
        raise ValueError("human_group must select weak, middle, or strong")
    profile = profiles[cfg["human_group"]]
    if any(not (name.startswith("human_") or name.startswith("external_disturbance_ou_")) for name in profile):
        raise ValueError("Human profiles may only override human behavior settings")
    env_base = read_yaml(sources["env_config"])
    env_base["robustness"] = merge(env_base.get("robustness", {}), profile)
    environment = merge(env_base, cfg.get("env_overrides", {}))
    known(environment, {"task_name", "interface_name", "env", "sim", "unified_tracking_task", "reference_preview",
                        "velocity_interface", "robustness", "unified_tracking_evaluator", "runner", "logging"}, "environment")
    # Override keys must belong to the selected template/profile (plus explicit geometry/sim fields).
    extra = {"env": {"seed", "num_envs", "episode_length_s", "device", "plank_length", "rope_length",
                     "plank_slide_length", "beam_block_offset", "r_holder", "beam_position_min", "beam_position_max", "max_theta"},
             "sim": {"dt", "decimation"}, "robustness": {"delay_step_choices"},
             "unified_tracking_task": {"random_ramp_dwell_num_segments"},
             "unified_tracking_evaluator": {"episode_length_s"}}
    for section, values in environment.items():
        if isinstance(values, dict) and section not in ("runner", "logging"):
            known(values, set(env_base.get(section, {})) | extra.get(section, set()), section)
    if environment["task_name"] != "unified_tracking" or environment["interface_name"] != "velocity":
        raise ValueError("Online intent control requires unified_tracking / velocity")
    if environment["unified_tracking_task"]["trajectory_types"] != ["constant"]:
        raise ValueError("Only constant human intent is supported")
    robust = environment["robustness"]
    if not robust.get("enabled") or not robust.get("external_disturbance_enabled") or robust.get("human_behavior_type") != "cooperative":
        raise ValueError("This protocol requires enabled cooperative human motion")
    e = environment["env"]
    e["seed"] = cfg["seed"]
    positive(e["num_envs"], "num_envs", integer=True)
    if cfg["runner"].get("estimator_workers") is None:
        cfg["runner"]["estimator_workers"] = 8 if cfg["estimator"]["method"] in ("bayes_continuous", "bayes_changepoint") and e["num_envs"] >= 128 else 1
    positive(cfg["runner"]["estimator_workers"], "estimator_workers", integer=True)
    if cfg["runner"].get("first_episode_only") and cfg["runner"]["target_episodes"] != e["num_envs"]:
        raise ValueError("first_episode_only requires target_episodes == num_envs")
    positive(e["episode_length_s"], "episode_length_s")
    if schedule.strategy == "wait_then_hold" and schedule.wait_seconds >= e["episode_length_s"]:
        raise ValueError("wait_seconds must be smaller than episode_length_s")
    sim = environment.setdefault("sim", {"dt": 1 / 180, "decimation": 3})
    sim.setdefault("dt", 1 / 180)
    sim.setdefault("decimation", 3)
    positive(sim["dt"], "sim.dt")
    positive(sim["decimation"], "sim.decimation", integer=True)
    dt = sim["dt"] * sim["decimation"]
    if "goal_switch" in cfg:
        from .goal_switch import switch_tick
        switch_tick(cfg["goal_switch"], dt, e["episode_length_s"],
                    environment["unified_tracking_task"]["constant_goal_range"])
    spec, estimator_source = frozen_estimator(cfg["estimator"], path.parent)
    if "velocity_weighting" in cfg:
        from .velocity_weighting import VelocityWeightCfg, Calibration
        weight_values = deepcopy(cfg["velocity_weighting"])
        if weight_values.get("calibration_file"):
            weight_values["calibration_file"] = str(resolve_path(weight_values["calibration_file"], path.parent))
        weighting = VelocityWeightCfg(**weight_values)
        window_weight = (cfg["estimator"]["method"] == "window_average"
                         and weighting.mode in ("full", "raw") and weighting.calibration_file is None)
        change_weight = (cfg["estimator"]["method"] == "bayes_changepoint"
                         and weighting.mode in ("full", "constant", "time", "raw") and not weighting.calibration_file)
        if schedule.strategy != "follow" or not (cfg["estimator"]["method"] == "bayes_continuous" or window_weight or change_weight):
            raise ValueError("Velocity weighting requires bayes_continuous / follow or a supported window_average or bayes_changepoint follow schedule")
        cfg["velocity_weighting"] = asdict(weighting)
        if weighting.calibration_file:
            calibrated = Calibration(weighting.calibration_file)
            if calibrated.estimator_spec != spec:
                raise ValueError("Calibration estimator spec differs from frozen online estimator")
            estimator_source["velocity_calibration_sha256"] = calibrated.sha256
    if not math.isclose(dt, 1 / estimator_source["source_sample_rate_hz"], rel_tol=0, abs_tol=1e-10):
        raise ValueError("Control period must match the frozen estimator calibration sample rate")
    evaluator = environment["unified_tracking_evaluator"]
    evaluator["episode_length_s"] = e["episode_length_s"]
    evaluator["num_eval_episodes"] = cfg["runner"]["target_episodes"]
    # Environment-level runner/logging settings are not allowed to shadow this experiment.
    environment.pop("runner", None)
    environment.pop("logging", None)
    validate_environment_values(environment)
    interface = environment["velocity_interface"]
    positive(interface["max_acc"], "velocity_interface.max_acc")
    positive(interface["max_velocity"], "velocity_interface.max_velocity", zero=True)
    positive(environment["reference_preview"]["future_steps"], "future_steps", integer=True, zero=True)
    policy_file = read_yaml(sources["policy_config"])
    policy_values = merge(policy_file["acados_nmpc_policy"], cfg.get("policy_overrides", {}))
    policy = resolve_policy(policy_values, environment, dt)
    if not policy["human_motion"]["enabled"] and schedule.strategy != "follow":
        raise ValueError("Reactive human_motion.enabled=false requires follow")
    try:
        from ..baselines.random_policy import RandomPolicyCfg, resolve_random_policy_cfg
    except ImportError:
        from baselines.random_policy import RandomPolicyCfg, resolve_random_policy_cfg
    hover = resolve_random_policy_cfg(RandomPolicyCfg.from_dict(cfg["hover"]), interface_name="velocity",
        interface_max_velocity=interface["max_velocity"], interface_max_acc=interface["max_acc"], env_seed=cfg["seed"])
    name = cfg["logging"].get("run_name")
    if name is not None and (not isinstance(name, str) or not name or Path(name).name != name or name in (".", "..")):
        raise ValueError("run_name must be a single nonempty directory name")
    return {"input_config": original, "experiment": cfg, "environment": environment, "policy": policy,
            "hover": asdict(hover), "control": asdict(schedule), "estimator_spec": spec,
            "estimator_source": estimator_source, "step_dt": dt,
            "sources": {name: {"path": str(p), "sha256": digest(p)} for name, p in sources.items()},
            "config_path": str(path)}
