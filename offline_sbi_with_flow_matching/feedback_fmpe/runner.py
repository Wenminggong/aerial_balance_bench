"""Train from simulation and replay only after every registered checkpoint is frozen."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from refine_offline_human_intent_estimation.data.core import sha256
from ..datasets import real_trials
from ..evaluation import save_predictions
from ..models import PosteriorModel
from ..protocol import MODELS, SOURCE_RUN, TRAIN_SEEDS, Protocol, dump_json, publish_directory, run_directory
from ..scoring import replay, resolution_check
from ..suite import _verify_training, stage_lock
from ..training import checkpoint, epoch_batches, load_frozen, microbatch_size, train, update_batch
from .data import FeedbackPrepared


def selfcheck(run: Path, data: FeedbackPrepared) -> dict:
    cfg = data.protocol(Protocol().seed)
    keys = np.concatenate([batch[0] for batch in epoch_batches(data.ids["train"], None, 1, cfg)])
    np.testing.assert_array_equal(np.sort(keys), data.ids["train"])
    if data.audit["normalizer"]["training_frames"] != len(keys) * data.features.shape[1]:
        raise ValueError("Training scaler frame count mismatch")
    # Choose different groups with a repeated local environment ID to exercise flat label lookup.
    train_rows = data.rows.iloc[data.ids["train"]]
    samples = train_rows[train_rows.env_id == train_rows.env_id.mode().iloc[0]].iloc[:3]
    keys = samples.cache_row.to_numpy()
    values, goals = data.read_batch(keys, 36)
    np.testing.assert_array_equal(goals, samples.goal_m.to_numpy(dtype=np.float32))
    x = torch.from_numpy(values)
    cuts = np.tile([4, 17, 35], (len(keys), 1))
    rng = np.random.default_rng(cfg.seed)
    batch = keys, cuts, rng.standard_normal(cuts.shape, dtype=np.float32), rng.random(cuts.shape, dtype=np.float32)
    checks = {}
    with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
        for name in MODELS:
            torch.manual_seed(cfg.seed)
            model = PosteriorModel(name, data.audit["normalizer"])
            optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
            weight = model.flow_output[-1].weight.detach().clone()
            loss = update_batch(model, optimizer, data, batch, 2, cfg)
            if torch.equal(weight, model.flow_output[-1].weight):
                raise ValueError("Smoke optimizer did not update weights")
            model.eval()
            with torch.no_grad():
                changed = x.clone()
                changed[:, 18:] += 2.
                original = model.encode(x)
                torch.testing.assert_close(original[:, :18], model.encode(changed)[:, :18])
                torch.testing.assert_close(original[:1], model.encode(x[:1]))
                path = Path(tmp) / f"{name}.pt"
                torch.save(checkpoint(model, data, cfg, 1, 0.), path)
                restored = load_frozen(path, name, data, torch.device("cpu"), cfg)
                torch.testing.assert_close(original, restored.encode(x), rtol=0, atol=0)
                particles = restored.particles(original[:, 17], cfg.score_particles, cfg.heun_steps)
                if not torch.all(torch.isfinite(particles) & (particles >= 0) & (particles <= .70)):
                    raise ValueError("Invalid physical posterior")
            checks[name] = {"loss": loss, "causal": True, "checkpoint_roundtrip": True}
    result = {"experiment_sha256": sha256(run / "experiment.json"), "training_uids": samples.uid.tolist(),
              "unique_train_episodes": len(data.ids["train"]), "models": checks}
    dump_json(run / "selfcheck.json", result)
    return result


def verified_training(folder: Path, data: FeedbackPrepared, name: str, cfg: Protocol) -> dict:
    info = _verify_training(folder, data, name, cfg, legacy=False)
    if data.profile == "mae150":
        control = info["control_100"]
        if (sha256(folder / "best_100.pt") != control["checkpoint_sha256"] or
                not 1 <= control["best_epoch"] <= control["epochs"] == min(100, info["epochs"])):
            raise ValueError(f"Invalid 100-epoch control in {folder}")
        load_frozen(folder / "best_100.pt", name, data, torch.device("cpu"), cfg)
    return info


def train_models(run: Path, data: FeedbackPrepared, seeds, names, device: torch.device) -> dict:
    if not seeds or not names or set(seeds) - set(TRAIN_SEEDS) or set(names) - set(MODELS):
        raise ValueError("Select a registered full-input architecture and training seed")
    with stage_lock(run, "selfcheck"):
        path = run / "selfcheck.json"
        if not path.exists():
            selfcheck(run, data)
        if json.loads(path.read_text())["experiment_sha256"] != sha256(run / "experiment.json"):
            raise ValueError("Selfcheck and experiment fingerprints differ")
    trained, skipped = [], []
    for seed in dict.fromkeys(seeds):
        cfg = data.protocol(seed)
        for name in dict.fromkeys(names):
            seed_run = run / "seeds" / str(seed)
            with stage_lock(run, f"train-{seed}-{name}"):
                folder = seed_run / "models" / name
                if folder.exists():
                    verified_training(folder, data, name, cfg)
                    skipped.append([seed, name])
                else:
                    print(f"Training {seed}/{name}", flush=True)
                    train(seed_run, data, name, device, cfg)
                    verified_training(folder, data, name, cfg)
                    trained.append([seed, name])
    return {"trained": trained, "verified_existing": skipped}


def frozen_roster(run: Path, data: FeedbackPrepared) -> dict:
    roster = {}
    for seed in TRAIN_SEEDS:
        for name in MODELS:
            folder = run / "seeds" / str(seed) / "models" / name
            if not folder.is_dir():
                raise FileNotFoundError(f"Replay requires all six frozen checkpoints; missing {seed}/{name}")
            roster[seed, name] = verified_training(folder, data, name, data.protocol(seed))
    return roster


def evaluate(run: Path, data: FeedbackPrepared, device: torch.device) -> dict:
    if data is not None and data.profile == "mae150":
        from .mae_replay import evaluate as evaluate_mae
        return evaluate_mae(run, data, device)
    with stage_lock(run, "evaluate"):
        roster = frozen_roster(run, data)
        humans, sources = real_trials()
        old_eval = run_directory(SOURCE_RUN) / "evaluation/manifest.json"
        old = json.loads(old_eval.read_text())["real_sources"]
        def identity(sources):
            return {g: {k: v for k, v in record.items() if k != "directory"} for g, record in sources.items()}
        if identity(sources) != identity(old):
            raise ValueError("Real recordings differ from the archived reference")
        test, validation = data.trials("test"), data.trials("validation")
        trials = test + humans
        evaluation = run / "evaluation"
        evaluation.mkdir(exist_ok=True)
        signature = sha256(run / "experiment.json")
        cells = []
        for (seed, name), info in roster.items():
            cfg = Protocol(seed=seed)
            folder = evaluation / str(seed) / name
            training = run / "seeds" / str(seed) / "models" / name
            expected = {"seed": seed, "model": name, "checkpoint_sha256": info["checkpoint_sha256"],
                        "training_sha256": sha256(training / "training.json"),
                        "experiment_sha256": signature, "trial_count": len(trials)}
            if not folder.is_dir():
                with publish_directory(folder) as work:
                    model = load_frozen(training / "best.pt", name, data, device, cfg)
                    batch = microbatch_size(name, None, cfg)
                    print(f"Replaying {seed}/{name} on {len(test)} simulated and {len(humans)} real trials", flush=True)
                    resolution = resolution_check(model, validation, cfg, batch, data.groups)
                    out = work / "predictions.csv.gz"
                    n = save_predictions(out, replay(model, trials, cfg.score_interval_s, cfg.score_particles,
                                                     cfg.heun_steps, batch))
                    if n != len(trials):
                        raise ValueError("Incomplete replay")
                    dump_json(work / "record.json", {**expected, "validation_resolution": resolution,
                              "predictions_sha256": sha256(out)})
            record = json.loads((folder / "record.json").read_text())
            path = folder / "predictions.csv.gz"
            if any(record[k] != v for k, v in expected.items()) or sha256(path) != record["predictions_sha256"]:
                raise ValueError(f"Frozen prediction archive changed: {folder}")
            cells.append({**record, "path": str(path.relative_to(run))})
        dump_json(evaluation / "manifest.json", {"experiment_sha256": signature, "real_sources": sources,
                  "simulation_trials": len(test), "real_trials": len(humans), "cells": cells})
    return {"simulation_trials": len(test), "real_trials": len(humans), "frozen_models": len(cells)}
