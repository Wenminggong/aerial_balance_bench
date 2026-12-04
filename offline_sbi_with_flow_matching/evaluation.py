"""Freeze both models before scoring the independent simulation and human trials."""
from __future__ import annotations

import csv
import gzip
import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import torch

from refine_offline_human_intent_estimation.data.core import sha256

from .datasets import Prepared, real_trials
from .protocol import MODELS, Protocol, dump_json, publish_directory
from .scoring import ScoredTrial, replay, resolution_check
from .training import load_frozen, microbatch_size


def save_predictions(path: Path, results: Iterable[ScoredTrial]) -> int:
    writer, count = None, 0
    with gzip.open(path, mode="wt", newline="", encoding="utf-8") as stream:
        for result in results:
            for row in result.frame_rows():
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
            count += 1
    if count == 0:
        raise ValueError("No trial predictions to archive")
    return count


def evaluate(run: Path, data: Prepared, device: torch.device, cfg: Protocol) -> dict:
    frozen, training = {}, {}
    for name in MODELS:
        folder = run / "models" / name
        frozen[name] = load_frozen(folder / "best.pt", name, data, device, cfg)
        training[name] = json.loads((folder / "training.json").read_text())
        training[name]["checkpoint_sha256"] = sha256(folder / "best.pt")
    with publish_directory(run / "evaluation") as work:
        checks = {name: resolution_check(model, data.trials("validation"), cfg,
                                         microbatch_size(name, None, cfg)) for name, model in frozen.items()}
        humans, sources = real_trials()
        trials = data.trials("test") + humans
        for name, model in frozen.items():
            save_predictions(work / f"{name}.csv.gz", replay(
                model, trials, cfg.score_interval_s, cfg.score_particles, cfg.heun_steps,
                microbatch_size(name, None, cfg)))
        meta = {"kind": "formal", "protocol": asdict(cfg), "training": training,
                "fingerprint": data.audit["fingerprint"], "validation_resolution": checks,
                "real_sources": sources, "simulation_trials": len(trials) - len(humans),
                "real_trials": len(humans)}
        dump_json(work / "manifest.json", meta)
    return {"simulation_trials": meta["simulation_trials"], "real_trials": len(humans),
            "models": list(frozen)}
