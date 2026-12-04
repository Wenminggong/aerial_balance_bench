"""Command line entry point. Preparation and acceptance are independent of formal training."""
from __future__ import annotations

import argparse
import json

from .calibration import DEFAULT_RUN
from .protocol import (EPOCH_MINUTES, MODELS, OTHER_MINUTES, SOURCE_RUN, SUITE_ID, TRAIN_SEEDS,
                       VARIANTS, Protocol, budget, dump_json, run_directory)


def _suite_command(args: argparse.Namespace) -> dict:
    from .suite import evaluate_suite, init_suite, open_suite, train_suite
    root = run_directory(args.suite_id)
    if args.stage == "init":
        return init_suite(root, run_directory(args.source_run))
    suite = open_suite(root)
    if args.stage == "selfcheck":
        from .suite_selfcheck import suite_selfcheck
        return suite_selfcheck(suite)
    if args.stage == "report":
        from .suite_reporting import report_suite
        return {"report": str(report_suite(suite))}
    import torch
    if args.stage == "train":
        return train_suite(suite, args.seeds, torch.device(args.device), args.models, args.microbatch)
    return evaluate_suite(suite, torch.device(args.device))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    calibration = commands.add_parser("calibration", help="Real-trial calibration of frozen GRU + FMPE backbones")
    calibration_stages = calibration.add_subparsers(dest="stage", required=True)
    for stage in ("prepare", "selfcheck", "train", "evaluate", "report"):
        sub = calibration_stages.add_parser(stage)
        sub.add_argument("--run-id", default=DEFAULT_RUN)
        if stage in ("prepare", "train", "evaluate", "selfcheck"):
            sub.add_argument("--device", default="auto")
        if stage in ("train", "evaluate", "report"):
            sub.add_argument("--phase", choices=("screen", "replicate"), default="screen")
        if stage == "evaluate":
            sub.add_argument("--refresh-timing", action="store_true",
                             help="Remeasure latency and numerical resolution on verified completed fold archives")
    suite = commands.add_parser("suite", help="Six posterior models, three training seeds, and an analytic prior")
    stages = suite.add_subparsers(dest="stage", required=True)
    for stage in ("init", "selfcheck", "train", "evaluate", "report"):
        sub = stages.add_parser(stage)
        sub.add_argument("--suite-id", default=SUITE_ID)
        if stage == "init":
            sub.add_argument("--source-run", default=SOURCE_RUN)
        if stage in ("train", "evaluate"):
            sub.add_argument("--device", default="cuda")
        if stage == "train":
            sub.add_argument("--seeds", type=int, nargs="+", choices=TRAIN_SEEDS, required=True)
            sub.add_argument("--models", nargs="+", choices=tuple(VARIANTS), help="Default: all six methods")
            sub.add_argument("--microbatch", type=int, help="Default: GRU 32, Transformer 4")
    for cmd in ("prepare", "selfcheck", "train", "evaluate", "report", "estimate-time"):
        sub = commands.add_parser(cmd)
        sub.add_argument("--run-id", default="sbi_03_seed2026")
        if cmd in ("train", "evaluate"):
            sub.add_argument("--device", default="cuda")
        if cmd == "train":
            sub.add_argument("--model", required=True, choices=MODELS)
            sub.add_argument("--microbatch", type=int, help="Gradient accumulation chunk, effective batch 32")
        if cmd == "estimate-time":
            sub.add_argument("--epochs", nargs="+", type=int, default=[30, 50, 100])
            sub.add_argument("--save", action="store_true", help="Also archive the theoretical budget")
    args = parser.parse_args()
    if args.command == "calibration":
        from .calibration.runner import command
        print(json.dumps(command(args), indent=2, ensure_ascii=False, allow_nan=False))
        return
    if args.command == "suite":
        print(json.dumps(_suite_command(args), indent=2, ensure_ascii=False, allow_nan=False))
        return
    run = run_directory(args.run_id)
    if args.command == "estimate-time":
        result = {"type": "theoretical, no timing measurements", "hardware": "single RTX 4060 Ti 8 GB",
                  "seed": Protocol.seed, "planned_training_runs": len(MODELS),
                  "updates_per_model_per_epoch": budget([1])[0]["updates_per_model"],
                  "epoch_minutes_including_validation": EPOCH_MINUTES,
                  "other_minutes": OTHER_MINUTES, "scenarios": budget(args.epochs)}
        if args.save:
            run.mkdir(parents=True, exist_ok=True)
            dump_json(run / "budget.json", result)
    elif args.command == "report":
        from .reporting import report
        result = {"report": str(report(run))}
    elif args.command == "prepare":
        from .datasets import prepare
        audit = prepare(run)
        result = {"fingerprint": audit["fingerprint"], "partitions": audit["partitions"],
                  "manifest": str(run / "prepared/audit.json")}
    else:
        import torch
        from .datasets import Prepared
        data = Prepared.open(run)
        cfg = Protocol()
        if args.command == "selfcheck":
            from .selfcheck import selfcheck
            torch.set_num_threads(2)
            result = selfcheck(run, data)
        elif args.command == "train":
            from .training import train
            result = train(run, data, args.model, torch.device(args.device), cfg, args.microbatch)
        else:
            from .evaluation import evaluate
            result = evaluate(run, data, torch.device(args.device), cfg)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
