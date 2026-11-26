#!/usr/bin/env python3
"""Generate exactly two comprehensive comparison figures from existing archives."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--online',default='online_human_intent_control/results/closed_loop_20261118_wait15_bounded_500')
    parser.add_argument('--hover',default='logs/human_behavior')
    parser.add_argument('--offline',default='refine_offline_human_intent_estimation/results/simulation_02/formal_001')
    parser.add_argument('--known-goal',default='online_human_intent_control/results/known_goal_20261118_500')
    parser.add_argument('--output',default='online_human_intent_control/results/comprehensive_20261118')
    parser.add_argument('--raw-velocity', type=Path, help='Add the completed raw alpha_min=0, c_full=0.6 suite')
    args=parser.parse_args()
    from aerial_balance_bench.online_human_intent_control.comprehensive_comparison import create_comparison
    create_comparison(*(Path(getattr(args,key)).resolve() for key in ('online','hover','offline','known_goal','output')),
                      raw_velocity=args.raw_velocity.resolve() if args.raw_velocity else None)


if __name__=='__main__':
    main()
