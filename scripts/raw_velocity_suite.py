#!/usr/bin/env python3
"""Run the raw threshold velocity-weighting 500-episode evaluation."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

if __name__ == '__main__':
    from aerial_balance_bench.online_human_intent_control.raw_velocity_suite import main
    main()
