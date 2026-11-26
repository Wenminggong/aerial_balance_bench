#!/usr/bin/env python3
"""Analyze measured directional feedback in archived wait-and-hold simulations."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=Path("online_human_intent_control/results/closed_loop_20261118_wait15_bounded_500"))
    parser.add_argument("--output", type=Path, default=Path("online_human_intent_control/results/directional_feedback_wait_001"))
    parser.add_argument("--config", type=Path, help="Optional YAML overrides for the offline analysis defaults")
    args = parser.parse_args()
    from aerial_balance_bench.online_human_intent_control.directional_feedback import AnalysisConfig, create_analysis
    create_analysis(args.suite, args.output, AnalysisConfig.read(args.config), args.config,
                    command=[sys.executable, *sys.argv])


if __name__ == "__main__":
    main()
