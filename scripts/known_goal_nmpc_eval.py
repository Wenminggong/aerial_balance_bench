#!/usr/bin/env python3
"""Run a known-goal reference using one archived online scenario's exact settings."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    from aerial_balance_bench.online_human_intent_control.config import read_yaml, digest
    source = Path(args.source_run).resolve()
    resolved = read_yaml(source / "resolved_config.yaml")
    metadata = read_yaml(source / "resolved_run.yaml")
    # Check physical and NMPC implementation identity before comparing to the archive.
    for path, expected in metadata["source_sha256"].items():
        if path.startswith(("environments/", "baselines/acados_nmpc", "baselines/model_state_predictor")):
            if digest(ROOT/path) != expected:
                raise ValueError(f"Physical/controller source changed since reference run: {path}")
    assert resolved["environment"]["unified_tracking_task"]["trajectory_types"] == ["constant"]
    resolved["known_goal_source_run"] = str(source)
    resolved["estimator_source"] = {"method": "none", "reason": "known true goal; no estimation"}
    resolved["estimator_spec"] = None
    resolved["experiment"]["estimator"] = {"method": "none"}
    resolved["control"] = {"strategy": "known_goal", "activation_seconds": 0.0}
    resolved["experiment"]["control"] = dict(resolved["control"])
    resolved["experiment"]["runner"]["estimator_workers"] = 0
    resolved["experiment"]["logging"] = {"root_dir": str(Path(args.output).resolve().parent), "run_name": Path(args.output).name}
    resolved["input_config"] = {"source_run": str(source), "reference": "known_goal", "estimator": None}
    if args.validate_only:
        print(f"Validated known-goal reference: {resolved['experiment']['human_group']}, "
              f"{resolved['environment']['env']['num_envs']} environments, "
              f"{resolved['environment']['env']['episode_length_s']} seconds; no simulator launched.")
        return
    directory = Path(args.output).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    from aerial_balance_bench.online_human_intent_control.runner import run_experiment
    result = run_experiment(resolved, directory, headless=args.headless, known_goal=True)
    if result["status"] != "complete":
        raise RuntimeError(f"Known-goal run incomplete: {directory}")


if __name__ == "__main__":
    main()
