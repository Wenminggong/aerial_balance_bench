"""Resumable sequential subprocess orchestration and offline entry points."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from ..config import ROOT, read_yaml, digest
from ..reporting import save_yaml
from .calibration import extract_history, freeze_models, collect_active_samples, write_json, read_events
from .config import DEFAULT_CONFIG, GROUPS, STRATEGIES, load_config, resolve_run


def smoke_check(directory: Path):
    events = read_events(directory / "query_events.jsonl")
    eligible = []
    for i in range(2):
        rows = [e for e in events if e["env_id"] == i and e["episode_id"] == 0]
        completed = [e for e in rows if e["kind"] == "query_end" and e["reason"] in ("answered", "no_answer")]
        updates = [e for e in completed if e["updated"]]
        switched = any(s["kind"] == "query_start" and s["time"] >= u["time"]
                       and s["query_id"] > u["query_id"] and abs(s["query"] - u["query"]) >= .005 - 1e-8
                       for u in updates for s in rows)
        if len(completed) >= 2 and updates and switched:
            eligible.append(i)
    with np.load(directory / "rollout.npz", allow_pickle=False) as data:
        initial_ok = bool(np.allclose(data["observations"][0, :, 0], .1, atol=1e-4)
                          and np.allclose(data["policy_robot_target"][0], .35))
    result = {"passed": bool(eligible and initial_ok), "qualifying_env_ids": eligible,
              "direct_initial_step_verified": initial_ok,
              "criterion": "One environment completes two fresh windows, updates posterior, then switches query"}
    write_json(directory / "validation.json", result)
    if not result["passed"]:
        raise RuntimeError("Smoke did not meet the specified two-query/update/switch criterion; inspect events")
    return result


def initialize(root, cfg):
    root.mkdir(parents=True, exist_ok=True)
    path = root / "config.yaml"
    if path.exists() and read_yaml(path) != cfg:
        raise ValueError("Run root has a different frozen configuration")
    if not path.exists():
        save_yaml(cfg, path)
    for folder in ("calibration", "smoke", "runs", "analysis"):
        (root / folder).mkdir(exist_ok=True)
    if not (root / "manifest.yaml").exists():
        save_yaml({"schema": 1, "created": datetime.now().astimezone().isoformat(), "base_seed": cfg["seed"],
                   "config_sha256": digest(path), "status": "prepared", "stages": {}}, root / "manifest.yaml")


def stage_status(root, stage, status, **details):
    manifest = read_yaml(root / "manifest.yaml")
    manifest["stages"][stage] = {"status": status, **details}
    manifest["status"] = "complete" if all(manifest["stages"].get(s, {}).get("status") == "complete"
        for s in ("prepare", "smoke", "calibrate", "evaluate", "summarize")) else "incomplete"
    save_yaml(manifest, root / "manifest.yaml")


def prepare(root, cfg):
    output = root / "calibration"
    if (output / "initial_model.yaml").exists():
        stage_status(root, "prepare", "complete", initial_model_sha256=digest(output / "initial_model.yaml"))
        return
    samples, _ = extract_history(cfg, output)
    freeze_models(root, cfg, samples, initialized=True)
    stage_status(root, "prepare", "complete", samples=len(samples),
                 initial_model_sha256=digest(output / "initial_model.yaml"))


def launch(root, cfg, stage, group, strategy, *, retry=False):
    from .runtime import source_metadata
    if stage == "smoke":
        directory = root / "smoke" / "middle_information_rate"
    elif stage == "calibrate":
        directory = root / "calibration" / group
    else:
        directory = root / "runs" / f"{strategy}__{group}"
    model_path = root / "calibration" / ("frozen_model.yaml" if stage == "evaluate" else "initial_model.yaml")
    resolved = resolve_run(cfg, stage, group, strategy)
    identity = {"resolved": resolved, "model_sha256": digest(model_path), "source_sha256": source_metadata()}
    if directory.exists():
        status_file = directory / "run_status.yaml"
        if status_file.exists() and read_yaml(status_file)["status"] == "complete":
            existing = read_yaml(directory / "identity.yaml")
            # YAML serializes tuple values as lists; compare canonical JSON.
            if json.dumps(existing, sort_keys=True) != json.dumps(identity, sort_keys=True):
                raise ValueError(f"Completed run differs from current inputs/source: {directory}")
            return directory
        if not retry:
            raise RuntimeError(f"Incomplete run retained at {directory}; --retry-failed archives it before retry")
        failed = root / "failed_attempts"
        failed.mkdir(exist_ok=True)
        directory.rename(failed / f"{stage}_{directory.name}_{datetime.now():%Y%m%d_%H%M%S}")
    if shutil.disk_usage(root).free < 2 * 1024**3:
        raise RuntimeError("Less than 2 GiB free for simulation archive")
    directory.mkdir(parents=True)
    save_yaml(identity, directory / "identity.yaml")
    save_yaml(resolved, directory / "resolved_config.yaml")
    save_yaml(read_yaml(model_path), directory / "model.yaml")
    command = [sys.executable, str(ROOT / "scripts/active_directional_intent_control.py"), stage,
               "--run-root", str(root), "--worker", str(directory)]
    write_json(directory / "command.json", command)
    print(f"[suite] {stage}/{strategy}/{group} -> {directory}", flush=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1", MPLCONFIGDIR="/tmp/active_directional_matplotlib")
    with (directory / "console.log").open("w", encoding="utf-8") as stream:
        completed = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RuntimeError(f"Simulation exited {completed.returncode}; see {directory / 'console.log'}")
    if read_yaml(directory / "run_status.yaml")["status"] != "complete":
        raise RuntimeError(f"Incomplete simulation: {directory}")
    return directory


def calibrate(root, cfg, retry):
    smoke_validation = root / "smoke/middle_information_rate/validation.json"
    if not smoke_validation.exists() or not json.loads(smoke_validation.read_text())["passed"]:
        raise ValueError("Complete the specified smoke test before active calibration")
    for group in GROUPS:
        launch(root, cfg, "calibrate", group, "information_rate", retry=retry)
    output = root / "calibration"
    splits = json.loads((output / "splits.json").read_text())
    active = collect_active_samples(root, splits)
    write_json(output / "active_samples.json", active)
    historical = json.loads((output / "historical_samples.json").read_text())
    if not (output / "frozen_model.yaml").exists():
        freeze_models(root, cfg, historical + active)
        from .runtime import source_metadata
        sources = source_metadata()
        for relative in sources:
            target = output / "source" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, target)
        save_yaml({"model_sha256": digest(output / "frozen_model.yaml"), "config_sha256": digest(root / "config.yaml"),
                   "splits_sha256": digest(output / "splits.json"), "source_sha256": sources,
                   "historical_samples_sha256": digest(output / "historical_samples.json"),
                   "active_samples_sha256": digest(output / "active_samples.json")}, output / "freeze.yaml")
    stage_status(root, "calibrate", "complete", episodes=3 * cfg["experiment"]["calibration_envs"],
                 frozen_model_sha256=digest(output / "frozen_model.yaml"))


def evaluate(root, cfg, retry):
    from .runtime import source_metadata
    freeze = read_yaml(root / "calibration/freeze.yaml")
    if (freeze["source_sha256"] != source_metadata()
        or freeze["model_sha256"] != digest(root / "calibration/frozen_model.yaml")
        or freeze["config_sha256"] != digest(root / "config.yaml")
        or freeze["splits_sha256"] != digest(root / "calibration/splits.json")
        or freeze["historical_samples_sha256"] != digest(root / "calibration/historical_samples.json")
        or freeze["active_samples_sha256"] != digest(root / "calibration/active_samples.json")):
        raise ValueError("Formal evaluation requires the frozen calibration source and model")
    for strategy in STRATEGIES:
        for group in GROUPS:
            launch(root, cfg, "evaluate", group, strategy, retry=retry)
    stage_status(root, "evaluate", "complete", episodes=6 * cfg["experiment"]["formal_envs"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "smoke", "calibrate", "evaluate", "summarize", "all"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        from .runtime import run_experiment
        run_experiment(read_yaml(args.worker / "resolved_config.yaml"), read_yaml(args.worker / "model.yaml"), args.worker)
        return
    cfg = load_config(args.config)
    if args.validate_only:
        conditions = [("smoke", "middle", "information_rate")]
        conditions += [("calibrate", g, "information_rate") for g in GROUPS]
        conditions += [("evaluate", g, s) for s in STRATEGIES for g in GROUPS]
        result = []
        for stage, group, strategy in conditions:
            run = resolve_run(cfg, stage, group, strategy)
            result.append({"stage": stage, "group": group, "strategy": strategy,
                           "seed": run["environment"]["env"]["seed"], "num_envs": run["environment"]["env"]["num_envs"]})
        print(json.dumps({"valid": True, "isaac_started": False, "conditions": result}, indent=2))
        return
    root = (args.run_root or ROOT / "online_human_intent_control/results" / f"active_directional_{datetime.now():%Y%m%d_%H%M%S}").resolve()
    initialize(root, cfg)
    print(f"[suite] root={root}", flush=True)
    stages = ("prepare", "smoke", "calibrate", "evaluate", "summarize") if args.stage == "all" else (args.stage,)
    for stage in stages:
        stage_status(root, stage, "running")
        try:
            if stage == "prepare":
                prepare(root, cfg)
            elif stage == "smoke":
                result = smoke_check(launch(root, cfg, stage, "middle", "information_rate", retry=args.retry_failed))
                stage_status(root, stage, "complete", **result)
            elif stage == "calibrate":
                calibrate(root, cfg, args.retry_failed)
            elif stage == "evaluate":
                evaluate(root, cfg, args.retry_failed)
            else:
                from .report import summarize
                summarize(root, cfg)
                stage_status(root, stage, "complete")
        except BaseException as exc:
            stage_status(root, stage, "failed", error=str(exc))
            raise
