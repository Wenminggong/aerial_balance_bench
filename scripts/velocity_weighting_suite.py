#!/usr/bin/env python3
"""Run the independent 100-episode velocity weighting protocol."""
from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aerial_balance_bench.online_human_intent_control.velocity_suite import main

if __name__ == '__main__':
    main()
