#!/usr/bin/env python3
"""Validate, run, or summarize online intent control; no launch on import."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "online_human_intent_control/configs/default.yaml"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validate-only", action="store_true")
    mode.add_argument("--summarize", nargs="+", metavar="RUN_DIRECTORY")
    parser.add_argument("--estimator", choices=("window_average", "bayes_continuous", "bayes_changepoint"))
    parser.add_argument("--strategy", choices=("wait_then_hold", "follow"))
    parser.add_argument("--human-group", choices=("weak", "middle", "strong"))
    parser.add_argument("--wait-seconds", type=float)
    parser.add_argument("--freeze-mode", choices=("latest", "mean"))
    parser.add_argument("--freeze-window-seconds", type=float)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--num_envs", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--run_name")
    parser.add_argument("--device")
    parser.add_argument("--headless", action="store_true")
    return parser.parse_args(argv)


def cli_overrides(args) -> dict:
    result = {}
    paths = {"estimator": ("estimator", "method"), "strategy": ("control", "strategy"),
             "human_group": ("human_group",), "wait_seconds": ("control", "wait_seconds"),
             "freeze_mode": ("control", "freeze_mode"), "freeze_window_seconds": ("control", "freeze_window_seconds"),
             "episodes": ("runner", "target_episodes"), "num_envs": ("env_overrides", "env", "num_envs"),
             "seed": ("seed",), "run_name": ("logging", "run_name"), "device": ("env_overrides", "env", "device")}
    for name, path in paths.items():
        value = getattr(args, name)
        if value is None:
            continue
        node = result
        for key in path[:-1]:
            node = node.setdefault(key, {})
        node[path[-1]] = value
    return result


def main(argv=None):
    args = parse_args(argv)
    if args.summarize:
        from aerial_balance_bench.online_human_intent_control.reporting import summarize_run
        for path in args.summarize:
            result = summarize_run(path)
            print(f"Summarized {path}: {result['completed_episodes']} completed episodes")
        return 0
    from aerial_balance_bench.online_human_intent_control.config import load_experiment
    resolved = load_experiment(args.config, cli_overrides(args))
    if args.validate_only:
        import yaml
        print(yaml.safe_dump({"status": "valid; no simulator launched", "step_dt": resolved["step_dt"],
            "environment": resolved["environment"]["env"], "control": resolved["control"],
            "estimator": resolved["estimator_source"], "hover_limits": {key: resolved["hover"][key] for key in ("max_acc", "max_velocity")},
            "nmpc_limits": resolved["policy"]["constraints"]}, sort_keys=False))
        return 0
    cfg = resolved["experiment"]
    root = Path(cfg["logging"]["root_dir"]).expanduser()
    if not root.is_absolute():
        root = ROOT / root
    stamp = datetime.now(ZoneInfo("Asia/Hong_Kong")).strftime("%Y%m%d_%H%M%S_%f")
    name = cfg["logging"].get("run_name") or f"{cfg['estimator']['method']}_{cfg['control']['strategy']}_{cfg['human_group']}_{stamp}"
    directory = root / name
    directory.mkdir(parents=True, exist_ok=False)
    from aerial_balance_bench.online_human_intent_control.runner import run_experiment
    result = run_experiment(resolved, directory, headless=args.headless)
    print(f"Run {result['status']}: {directory}")
    return 0 if result["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
