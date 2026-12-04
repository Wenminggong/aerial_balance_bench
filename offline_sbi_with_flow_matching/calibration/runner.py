"""Public calibration stages and fold-level replay."""

from __future__ import annotations

import torch

from ..protocol import SUITE_ID, SOURCE_RUN, run_directory
from .data import Experiment, PHASES, projection_bank


def command(args) -> dict:
    root = run_directory(args.run_id)
    if args.run_id in (SUITE_ID, SOURCE_RUN):
        raise ValueError("Calibration requires its own run directory")
    exp = Experiment.open(root, initialize=args.stage == "prepare")
    if args.stage == "report":
        from .report import report

        return report(exp, args.phase)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.cudnn.benchmark = False
    if args.stage == "prepare":
        for seed in (2026, 2027, 2028):
            projection_bank(exp, seed, exp.base(seed, device))
        return {"manifest": str(root / "manifest.json"), "projection_seeds": [2026, 2027, 2028]}
    if args.stage == "selfcheck":
        from .verify import selfcheck

        return selfcheck(exp, device)
    from .fit import TrainingData, train_fold
    from .evaluate import evaluate_fold

    seeds, methods = PHASES[args.phase]
    for seed in seeds:
        base = exp.base(seed, device)
        bank = projection_bank(exp, seed, base)
        data = TrainingData(exp, base, bank, device) if args.stage == "train" else None
        for method in methods:
            for split in exp.manifest["splits"]:
                if args.stage == "train":
                    train_fold(exp, seed, method, split, data)
                else:
                    evaluate_fold(exp, seed, method, split, base, bank, refresh_timing=args.refresh_timing)
    return {"stage": args.stage, "phase": args.phase, "completed_fold_jobs": 3 * len(seeds) * len(methods)}
