"""Train and compare posterior estimators on the feedback_startup recordings."""
from __future__ import annotations

import argparse
import json

from ..protocol import MODELS, TRAIN_SEEDS, run_directory
from .data import MAE_RUN_ID, RUN_ID, FeedbackPrepared, prepare


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for stage in ("prepare", "selfcheck", "train", "evaluate", "report"):
        sub = stages.add_parser(stage)
        sub.add_argument("--run-id")
        if stage == "prepare":
            sub.add_argument("--profile", choices=("original", "mae150"), default="original")
        if stage in ("train", "evaluate"):
            sub.add_argument("--device", default="cuda")
        if stage == "train":
            sub.add_argument("--seeds", type=int, choices=TRAIN_SEEDS, nargs="+", default=TRAIN_SEEDS)
            sub.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    args = parser.parse_args()
    run = run_directory(args.run_id or (MAE_RUN_ID if getattr(args, "profile", "") == "mae150" else RUN_ID))
    if args.stage == "prepare":
        audit = prepare(run, args.profile)
        result = {"fingerprint": audit["fingerprint"], "partitions": audit["partitions"]}
    else:
        from .runner import evaluate, selfcheck, train_models
        data = FeedbackPrepared.open(run)
        if args.stage == "selfcheck":
            result = selfcheck(run, data)
        elif args.stage == "report":
            from .report import report
            result = report(run, data)
        else:
            import torch
            device = torch.device(args.device)
            if args.stage == "train":
                result = train_models(run, data, args.seeds, args.models, device)
            else:
                result = evaluate(run, data, device)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
