"""Closed-loop reactive ablation using the changepoint model selected by blind replay."""
from __future__ import annotations

from .weight_ablation import DEFAULT_OUTPUT as HISTORICAL, PROTOCOL, main as run_suite
from .config import ROOT, read_yaml

OUTPUT = HISTORICAL.with_name("changepoint_weight_ablation_100_20261203_001")
REPLAY = HISTORICAL.with_name("intent_change_replay_20261203_001")


def protocol():
    return dict(read_yaml(PROTOCOL), estimator="bayes_changepoint",
                historical=str(HISTORICAL.relative_to(ROOT)), replay=str(REPLAY.relative_to(ROOT)))


def main(argv=None):
    return run_suite(argv, protocol=protocol(), default_output=OUTPUT)


if __name__ == "__main__":
    main()
