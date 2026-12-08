"""Prepare, simulate or summarize the paired closed-loop experiment."""
from __future__ import annotations

import argparse

from ..protocol import run_directory
from .protocol import DEFAULT_RUN, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "run", "report"):
        child = sub.add_parser(command)
        child.add_argument("--run-id", default=DEFAULT_RUN)
        if command == "run":
            child.add_argument("--stage", choices=("smoke", "primary", "sensitivity"), required=True)
            child.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True)
            child.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    root = run_directory(args.run_id)
    if args.command == "prepare":
        prepare(root)
    elif args.command == "run":
        from .simulation import run
        run(root, args.stage, args.device, args.headless)
    else:
        from .report import report
        report(root)


if __name__ == "__main__":
    main()
