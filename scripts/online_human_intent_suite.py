#!/usr/bin/env python3
"""Run and resume the twelve fixed online-control scenarios, one simulator at a time."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import itertools
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
from aerial_balance_bench.online_human_intent_control.config import load_experiment, read_yaml
from aerial_balance_bench.online_human_intent_control.reporting import save_yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="online_human_intent_control/configs/evaluation_500.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if args.summarize:
        from aerial_balance_bench.online_human_intent_control.comparison import compare_suite
        compare_suite(output)
        return
    scenarios = []
    for method, strategy, group in itertools.product(
            ("window_average", "bayes_continuous"), ("wait_then_hold", "follow"), ("weak", "middle", "strong")):
        name = f"{method}__{strategy}__{group}"
        resolved = load_experiment(args.config, {
            "estimator": {"method": method}, "control": {"strategy": strategy}, "human_group": group,
            "logging": {"root_dir": str(output / "runs"), "run_name": name}})
        scenarios.append((name, resolved))
    if args.validate_only:
        print(f"Validated {len(scenarios)} scenarios without starting Isaac.")
        return
    output.mkdir(parents=True, exist_ok=True)
    (output / "configs").mkdir(exist_ok=True)
    (output / "console").mkdir(exist_ok=True)
    manifest_path = output / "suite_status.yaml"
    manifest = read_yaml(manifest_path) if manifest_path.exists() else {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": str(Path(args.config).resolve()), "scenarios": {}}
    for name, resolved in scenarios:
        directory = output / "runs" / name
        if directory.exists():
            status_file = directory / "run_status.yaml"
            status = read_yaml(status_file) if status_file.exists() else {}
            saved = read_yaml(directory / "resolved_config.yaml")
            # Runs made before CPU partitioning was introduced used one worker.
            saved["experiment"]["runner"].setdefault("estimator_workers", 1)
            if saved["experiment"] != resolved["experiment"]:
                raise ValueError(f"Existing scenario config differs: {name}")
            if status.get("status") == "complete" and status.get("completed_episodes") == resolved["experiment"]["runner"]["target_episodes"]:
                print(f"[suite] Already complete: {name}", flush=True)
                continue
            raise RuntimeError(f"Unfinished run retained at {directory}; inspect before retrying into a new suite directory")
        # No deletion of earlier results to recover disk space.
        previous_sizes = [p.stat().st_size for p in (output / "runs").glob("*/rollout.npz")]
        required_bytes = max(128 * 1024**2, int(1.5 * max(previous_sizes, default=0)))
        if shutil.disk_usage(output).free < required_bytes:
            raise OSError(f"Insufficient space for another full archive ({required_bytes / 1024**2:.0f} MiB reserve); existing results retained")
        config_path = output / "configs" / f"{name}.yaml"
        save_yaml(resolved["experiment"], config_path)
        manifest["scenarios"][name] = {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat()}
        save_yaml(manifest, manifest_path)
        print(f"[suite] Starting {name}", flush=True)
        started = time.perf_counter()
        with (output / "console" / f"{name}.log").open("w") as log:
            result = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/online_human_intent_eval.py"),
                "--config", str(config_path), "--headless"], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                env={**os.environ, "PYTHONUNBUFFERED": "1"})
        status_path = directory / "run_status.yaml"
        status = read_yaml(status_path) if status_path.exists() else {"status": "failed_without_status"}
        manifest["scenarios"][name].update(**status, returncode=result.returncode,
            wall_seconds=time.perf_counter() - started, finished_utc=datetime.now(timezone.utc).isoformat())
        save_yaml(manifest, manifest_path)
        # SimulationApp.close can exit the process with zero even after a caught exception.
        if result.returncode or status.get("status") != "complete":
            raise RuntimeError(f"Scenario failed: {name}. Inspect console log and error_traceback.txt")
        print(f"[suite] Completed {name}: {status['completed_episodes']} episodes", flush=True)
    from aerial_balance_bench.online_human_intent_control.comparison import compare_suite
    compare_suite(output)


if __name__ == "__main__":
    main()
