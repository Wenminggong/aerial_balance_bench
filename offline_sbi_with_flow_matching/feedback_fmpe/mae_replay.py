"""Frozen A/B/C checkpoints and paired posterior summaries for the MAE experiment."""
from __future__ import annotations

import json
from hashlib import sha256 as sha256_bytes
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from itertools import repeat
from os.path import relpath
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from refine_offline_human_intent_estimation.data.core import sha256
from refine_offline_human_intent_estimation.methods.bayesian.conditional import SufficientStatistics
from refine_offline_human_intent_estimation.methods.bayesian.model import statistics_series
from refine_offline_human_intent_estimation.methods.estimators import posterior
from ..compare_real_median_mae import BASELINE as REAL_BASELINE
from ..compare_simulation_median_mae import CONFIG, frozen_spec
from ..datasets import Prepared, Trial, real_trials
from ..evaluation import save_predictions
from ..median_mae import BAYES
from ..protocol import (DT, SOURCE_RUN, Protocol, dump_json, publish_directory, run_directory)
from ..scoring import replay, resolution_check, score_grid, validation_scores
from ..suite import stage_lock
from ..training import load_frozen, microbatch_size
from .compare_simulation import ID, PHYSICAL, aligned, readout_table
from .data import RUN_ID, FeedbackPrepared
from .report import _seal, _verify
from .runner import frozen_roster


POSTERIOR = ["q05", "q25", "median", "q75", "q95", "crps"]
LEVELS = np.array([.05, .25, .50, .75, .95])


@dataclass(frozen=True)
class Weight:
    protocol: str
    seed: int
    model: str
    path: Path
    digest: str
    state_digest: str
    epoch: int
    cfg: Protocol


def inference_state_digest(path: Path) -> str:
    """Ignore training metadata when identical frozen parameters produce identical predictions."""
    state = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    digest = sha256_bytes()
    for name, value in sorted(state.items()):
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        digest.update(value.contiguous().flatten().view(torch.uint8).numpy())
    return digest.hexdigest()


def weights(run: Path, data: FeedbackPrepared) -> list[Weight]:
    result = []
    for root, source, variants in ((run, data, ("B", "C")),
                                   (run_directory(RUN_ID), replace(data, profile="original"), ("A",))):
        for (seed, model), info in frozen_roster(root, source).items():
            folder = root / "seeds" / str(seed) / "models" / model
            for variant in variants:
                entry = info["control_100"] if variant == "B" else info
                path = folder / ("best_100.pt" if variant == "B" else "best.pt")
                result.append(Weight(variant, seed, model, path, entry["checkpoint_sha256"], inference_state_digest(path),
                                     entry["best_epoch"], source.protocol(seed)))
    return sorted(result, key=lambda w: (w.protocol, w.seed, w.model))


def model_predictions(run: Path, dataset: str, data: FeedbackPrepared, trials: list[Trial],
                      weight: Weight, device: torch.device, validation: list[Trial], test_fingerprint: str) -> dict:
    folder = run / "evaluation" / dataset / str(weight.seed) / weight.model / weight.digest
    expected = {"experiment": sha256(run / "experiment.json"), "checkpoint_sha256": weight.digest,
                "dataset": dataset, "trials": len(trials), "test_fingerprint": test_fingerprint}
    if not folder.exists():
        with publish_directory(folder) as out:
            model = load_frozen(weight.path, weight.model, data, device, weight.cfg)
            batch = microbatch_size(weight.model, None, weight.cfg)
            if validation:
                dump_json(out / "resolution.json", resolution_check(model, validation, weight.cfg, batch, data.groups))
            count = save_predictions(out / "predictions.csv.gz", replay(model, trials, weight.cfg.score_interval_s,
                                     weight.cfg.score_particles, weight.cfg.heun_steps, batch))
            if count != len(trials):
                raise ValueError(f"Incomplete replay in {folder}")
            _seal(out, expected)
    _verify(folder, expected)
    path = folder / "predictions.csv.gz"
    return {"path": str(path.relative_to(run)), "predictions_sha256": sha256(path)}


def replay_roster(run: Path, dataset: str, data: FeedbackPrepared, trials: list[Trial], roster: list[Weight],
                  device: torch.device, test_fingerprint: str, validation: list[Trial] | None = None) -> list[dict]:
    old = run_directory(RUN_ID)
    references = {}
    if dataset == "feedback_real":
        archive = json.loads((old / "evaluation/manifest.json").read_text())
        if archive["experiment_sha256"] != sha256(old / "experiment.json"):
            raise ValueError("Historical evaluation manifest mismatch")
        references = {(c["seed"], c["model"]): c for c in archive["cells"]}
    cells, saved = [], {}
    for w in roster:
        key = (w.model, w.state_digest)
        if key not in saved:
            if references and w.protocol == "A":
                cell = references[w.seed, w.model]
                path = old / cell["path"]
                if cell["checkpoint_sha256"] != w.digest or sha256(path) != cell["predictions_sha256"]:
                    raise ValueError(f"Invalid historical predictions in {path}")
                record = {"path": relpath(path, run), "predictions_sha256": cell["predictions_sha256"]}
            else:
                print(f"Replay {dataset} {w.protocol} {w.seed}/{w.model}", flush=True)
                record = model_predictions(run, dataset, data, trials, w, device, validation or [], test_fingerprint)
            saved[key] = {**record, "source_checkpoint_sha256": w.digest}
        cells.append({"protocol": w.protocol, "seed": w.seed, "model": w.model, "epoch": w.epoch,
                      "checkpoint_sha256": w.digest, "state_dict_sha256": w.state_digest, **saved[key]})
    return cells


def real_bayes(run: Path, trials: list[Trial]) -> dict:
    audit = json.loads((REAL_BASELINE / "data_audit.json").read_text())
    folds = json.loads((REAL_BASELINE / "splits.json").read_text())
    sources, parts = {}, []
    for t in trials:
        info, = [v for v in audit[t.group]["trials"] if v["env_id"] == t.trial_id]
        fold, = [f["fold"] for f in folds if t.trial_id in f["groups"][t.group]["test"]]
        path = REAL_BASELINE / "methods" / BAYES / t.group / "predictions" / f"{t.trial_id:04d}_{info['episode_id']}.npz"
        sources[str(path.relative_to(REAL_BASELINE))] = sha256(path)
        with np.load(path, allow_pickle=False) as pred:
            if (pred["method"].item(), pred["variant"].item(), pred["fold"].item(), pred["env_id"].item(),
                    pred["episode_id"].item()) != ("bayes_continuous", "response", fold, t.trial_id, info["episode_id"]):
                raise ValueError(f"Real Bayesian fold or trial mismatch: {path}")
            np.testing.assert_allclose(pred["sample_time_s"], t.times, atol=1e-9, rtol=0)
            np.testing.assert_allclose(pred["goal"].item(), t.goal, atol=1e-8, rtol=0)
            times, frames, regular = score_grid(t.times, Protocol().score_interval_s)
            frames = frames[regular]
            quantiles = pred["quantiles"][frames, 1:6]
            np.testing.assert_array_equal(quantiles[:, 2], pred["estimate"][frames])
            table = pd.DataFrame(quantiles, columns=POSTERIOR[:-1])
            parts.append(table.assign(crps=pred["crps"][frames], group=t.group, id=t.trial_id, frame=frames,
                                      goal_m=t.goal, source_time_s=t.times[frames], score_time_s=times[regular]))
    folder = run / "evaluation/real_bayes"
    expected = {"files": sources, "splits": sha256(REAL_BASELINE / "splits.json"),
                "audit": sha256(REAL_BASELINE / "data_audit.json")}
    if not folder.exists():
        with publish_directory(folder) as out:
            pd.concat(parts, ignore_index=True).to_csv(out / "predictions.csv.gz", index=False)
            _seal(out, expected)
    _verify(folder, expected)
    return {"path": "evaluation/real_bayes/predictions.csv.gz", "predictions_sha256": sha256(folder / "predictions.csv.gz")}


def evaluate(run: Path, data: FeedbackPrepared, device: torch.device) -> dict:
    with stage_lock(run, "evaluate"):
        roster = weights(run, data)
        humans, sources = real_trials()
        source_manifest = run_directory(RUN_ID) / "evaluation/manifest.json"
        baseline = json.loads(source_manifest.read_text())
        def identity(records):
            return {g: {k: v for k, v in values.items() if k != "directory"} for g, values in records.items()}
        if identity(sources) != identity(baseline["real_sources"]):
            raise ValueError("Real trial sources differ from the original evaluation")
        validation = data.trials("validation")
        cells = replay_roster(run, "feedback_real", data, data.trials("test") + humans, roster, device,
                              sha256(source_manifest), validation)
        old_scores = run / "evaluation/reference_validation"
        inputs = {f"{w.seed}/{w.model}": w.digest for w in roster if w.protocol == "A"}
        if not old_scores.exists():
            with publish_directory(old_scores) as out:
                scores = {}
                for w in roster:
                    if w.protocol == "A":
                        model = load_frozen(w.path, w.model, data, device, w.cfg)
                        crps, mae = validation_scores(model, validation, w.cfg, microbatch_size(w.model, None, w.cfg),
                                                      data.groups)
                        scores[f"{w.seed}/{w.model}"] = {"crps": crps, "mae": mae}
                dump_json(out / "scores.json", scores)
                _seal(out, inputs)
        _verify(old_scores, inputs)
        result = {"experiment": sha256(run / "experiment.json"), "cells": cells, "bayes": real_bayes(run, humans),
                  "training_fingerprint": data.audit["fingerprint"], "real_sources": sources,
                  "reference_validation_sha256": sha256(old_scores / "scores.json")}
        dump_json(run / "evaluation/feedback_real/manifest.json", result)
        return {"cells": len(cells), "unique_weights": len({c["state_dict_sha256"] for c in cells})}


def bayesian_statistics(trial: Trial, frames: np.ndarray, spec: dict) -> np.ndarray:
    series = statistics_series(np.asarray(trial.values, dtype=np.float64), DT, spec["response_seconds"])
    results = np.empty((len(frames), len(POSTERIOR)))
    for i, frame in enumerate(frames):
        post = posterior(SufficientStatistics.unpack(series[frame]), spec, moments=False)
        results[i, :-1] = post.quantiles(LEVELS)
        results[i, -1] = post.crps(trial.goal)
    return results


def simulation_bayes(trials: list[Trial], frames: np.ndarray, workers: int) -> np.ndarray:
    # Spawn-safe workers also work after CUDA has been initialized in the parent.
    from multiprocessing import get_context
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        outputs = pool.map(bayesian_statistics, trials, repeat(frames), repeat(frozen_spec()), chunksize=2)
        return np.concatenate(list(outputs))


def benchmark(run: Path, data: FeedbackPrepared, workers: int) -> dict:
    sources = (data, Prepared.open(run_directory(SOURCE_RUN)))
    chosen = []
    for source in sources:
        validation = source.trials("validation")
        chosen.extend(t for group in source.groups for t in [v for v in validation if v.group == group][:2])
    frames = score_grid(chosen[0].times, Protocol().score_interval_s)[1]
    start = perf_counter()
    result = simulation_bayes(chosen, frames, workers)
    elapsed = perf_counter() - start
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite Bayesian benchmark")
    total_readouts = sum(len(source.ids["test"]) * (1 if source.paired_env_count is None else len(source.groups))
                         for source in sources) * len(frames)
    timing = {"workers": workers, "validation_trials": len(chosen), "readouts": len(result), "seconds": elapsed,
              "test_readouts": total_readouts, "estimated_seconds": elapsed * total_readouts / len(result)}
    dump_json(run / "bayes_benchmark.json", timing)
    return timing


def compare(run: Path, data: FeedbackPrepared, dataset: str, workers: int, device: torch.device) -> Path:
    with stage_lock(run, f"mae-compare-{dataset}"):
        roster = weights(run, data)
        source = data if dataset == "feedback_startup" else Prepared.open(run_directory(SOURCE_RUN))
        trials = source.trials("test")
        expected, frames = readout_table(trials)
        historical = run_directory(RUN_ID) / "simulation_comparison" / dataset / "paired_test_readouts.csv.gz"
        inputs = {"historical_medians": sha256(historical), "config": sha256(CONFIG),
                  "test_fingerprint": source.audit["fingerprint"], "experiment": sha256(run / "experiment.json")}
        folder = run / "evaluation" / dataset
        folder.mkdir(parents=True, exist_ok=True)
        bayes = folder / "bayes"
        if not bayes.exists():
            with publish_directory(bayes) as out:
                start = perf_counter()
                scores = simulation_bayes(trials, frames, workers)
                if not np.isfinite(scores).all() or np.any(np.diff(scores[:, :-1], axis=1) < 0):
                    raise ValueError("Invalid continuous Bayesian posterior")
                archived = pd.read_csv(historical, usecols=[*ID, *PHYSICAL, "bayes_median_m"], float_precision="round_trip")
                np.testing.assert_allclose(scores[:, 2], aligned(expected, archived).bayes_median_m, atol=1e-8, rtol=0)
                table = expected.copy()
                table[POSTERIOR] = scores
                table.to_csv(out / "predictions.csv.gz")
                dump_json(out / "timing.json", {"workers": workers, "readouts": len(scores), "seconds": perf_counter()-start})
                _seal(out, inputs)
        _verify(bayes, inputs)
        if dataset == "feedback_startup":
            primary = run / "evaluation/feedback_real/manifest.json"
            manifest = json.loads(primary.read_text())
            if manifest["experiment"] != inputs["experiment"]:
                raise ValueError("Feedback prediction manifest does not match the experiment")
            cells = manifest["cells"]
        else:
            cells = replay_roster(run, dataset, data, trials, roster, device, source.audit["fingerprint"])
        output = folder / "manifest.json"
        dump_json(output, {"experiment": inputs["experiment"], "cells": cells, "bayes": {
            "path": str((bayes / "predictions.csv.gz").relative_to(run)), "predictions_sha256": sha256(bayes / "predictions.csv.gz")}})
        return output
