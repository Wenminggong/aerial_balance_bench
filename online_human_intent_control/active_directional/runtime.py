"""Isolated Isaac lifecycle; the suite never imports Isaac for offline stages."""

from __future__ import annotations

import json
from pathlib import Path
import time
import traceback

import numpy as np

from ..config import ROOT, digest
from ..reporting import RolloutRecorder, save_yaml
from ..runner import build_env_cfg, run_loop, software_metadata
from .belief import DirectionModel
from .feedback import FeedbackConfig
from .numerics import NumericalConfig
from .policy import ActiveDirectionalPolicy
from .selection import VisitModel
from .state_machine import ActiveStateMachine, ControlConfig


class ActiveRecorder(RolloutRecorder):
    def __init__(self, num_envs, fields):
        super().__init__(num_envs, fields, profile="compact")

    def _copy(self, values):
        result = super()._copy(values)
        for key, value in values.items():
            if key.startswith(("active_", "policy_active_")) or key == "policy_phase":
                result[key] = np.asarray(value).copy()
        # References are compacted to one scalar plus a runtime all-slots check.
        return result


def source_metadata():
    paths = [*Path(__file__).parent.glob("*.py"), ROOT / "scripts/active_directional_intent_control.py",
             ROOT / "online_human_intent_control/runner.py", ROOT / "online_human_intent_control/observations.py",
             ROOT / "online_human_intent_control/config.py", ROOT / "online_human_intent_control/reporting.py",
             *(ROOT / "environments").rglob("*.py"), *(ROOT / "utils").glob("*.py"),
             ROOT / "baselines/base_policy.py", ROOT / "baselines/acados_nmpc_policy.py",
             ROOT / "baselines/acados_nmpc_core.py", ROOT / "baselines/model_state_predictor.py"]
    return {str(path.relative_to(ROOT)): digest(path) for path in paths}


def run_experiment(resolved: dict, model: dict, directory: Path, *, headless=True):
    directory.mkdir(parents=True, exist_ok=True)
    save_yaml(resolved, directory / "resolved_config.yaml")
    save_yaml(model, directory / "model.yaml")
    save_yaml({"status": "initializing"}, directory / "run_status.yaml")
    app = env = nmpc = policy = recorder = None
    outcome = {"status": "failed", "benchmark": {}}
    start = time.perf_counter()
    try:
        from omni.isaac.lab.app import AppLauncher
        launcher = AppLauncher({"headless": headless, "device": resolved["environment"]["env"]["device"]})
        app = launcher.app
        try:
            from ...environments.aerial_balance_env import AerialBalanceEnv
            from ...baselines.acados_nmpc_policy import AcadosNMPCPolicy, AcadosNMPCPolicyCfg
        except ImportError:
            from environments.aerial_balance_env import AerialBalanceEnv
            from baselines.acados_nmpc_policy import AcadosNMPCPolicy, AcadosNMPCPolicyCfg
        env_cfg = build_env_cfg(resolved)
        env = AerialBalanceEnv(cfg=env_cfg)
        if abs(env.step_dt - resolved["step_dt"]) > 1e-10:
            raise ValueError("Runtime control period mismatch")
        fields = tuple(env.observation_fields)
        nmpc = AcadosNMPCPolicy(AcadosNMPCPolicyCfg.from_dict(resolved["policy"]), env.num_envs, env.device,
                               env.step_dt, raw_observation_fields=fields)
        machine = ActiveStateMachine(env.num_envs, env.step_dt, DirectionModel(**model["direction"]),
            VisitModel(**model["visit"]), ControlConfig(**resolved["control"]),
            FeedbackConfig(**resolved["feedback"]), NumericalConfig(**resolved["numerics"]))
        policy = ActiveDirectionalPolicy(nmpc, machine, fields)
        recorder = ActiveRecorder(env.num_envs, fields)
        save_yaml({**software_metadata(), "active_source_sha256": source_metadata(), **nmpc.get_resolved_metadata(),
                   "step_dt": env.step_dt, "observation_fields": list(fields),
                   "alignment": "policy_* before action; step_*/active_* after action, before autoreset policy reset",
                   "information_boundary": "Only pb,vb,theta,omega,human velocity,status,fallback,valid mask"},
                  directory / "resolved_run.yaml")
        last_log = time.perf_counter()
        def progress(steps, completed):
            nonlocal last_log
            if time.perf_counter() - last_log >= 15 or steps % 600 == 0:
                print(f"[active] steps={steps} completed={completed} queries={int(machine.query_id.sum())} "
                      f"updates={sum(len(b.history) for b in machine.beliefs)} act_ms={policy.act_wall_time * 1000:.1f}", flush=True)
                last_log = time.perf_counter()
        outcome = run_loop(env, policy, resolved, recorder, is_running=app.is_running, progress=progress)
        if outcome["status"] != "complete":
            machine.finish(np.flatnonzero(machine.episode == 0), "horizon")
    except BaseException as exc:
        outcome = {**getattr(recorder, "outcome", outcome), "status": "failed", "error": str(exc),
                   "error_type": type(exc).__name__}
        (directory / "error_traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        if hasattr(exc, "diagnostics"):
            (directory / "numerical_failure.json").write_text(json.dumps(exc.diagnostics, indent=2), encoding="utf-8")
        if policy is not None:
            (directory / "failure_beliefs.json").write_text(json.dumps([b.archive() for b in policy.machine.beliefs]), encoding="utf-8")
        raise
    finally:
        outcome["wall_seconds"] = time.perf_counter() - start
        save_yaml(outcome, directory / "run_status.yaml")
        try:
            if policy is not None:
                with (directory / "query_events.jsonl").open("w", encoding="utf-8") as stream:
                    for event in policy.machine.events:
                        if event["episode_id"] == 0:
                            stream.write(json.dumps(event, allow_nan=False) + "\n")
                save_yaml(policy.audit_summary, directory / "command_audit.yaml")
            if recorder is not None:
                np.savez_compressed(directory / "rollout.npz", **recorder.arrays())
        finally:
            if nmpc is not None:
                nmpc.close()
            if env is not None:
                env.close()
            if app is not None:
                app.close()
    return outcome
