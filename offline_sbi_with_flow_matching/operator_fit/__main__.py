"""Participant-specific human controller fits, using the archived physical recordings."""

from __future__ import annotations

import argparse

from ..protocol import REAL_GROUPS, run_directory
from .runner import DEFAULT_RUN, fit_operator, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for name in ("prepare", "selfcheck", "fit", "report"):
        cmd = stages.add_parser(name)
        cmd.add_argument("--run-id", default=DEFAULT_RUN)
        if name == "fit":
            cmd.add_argument("--operator", choices=REAL_GROUPS)
    args = parser.parse_args()
    root = run_directory(args.run_id)
    if args.stage == "prepare":
        print(prepare(root))
    elif args.stage == "selfcheck":
        from .checks import selfcheck

        print(selfcheck(root))
    elif args.stage == "fit":
        for group in (args.operator,) if args.operator else REAL_GROUPS:
            fit_operator(root, group)
    else:
        from .report import report

        print(report(root))


if __name__ == "__main__":
    main()
