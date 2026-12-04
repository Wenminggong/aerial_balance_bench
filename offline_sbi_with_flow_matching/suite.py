"""Run the six-method comparison against a single immutable prepared snapshot."""
from __future__ import annotations

import errno
import fcntl
import json
import os
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import median

import torch

from refine_offline_human_intent_estimation.data.core import sha256
from .datasets import Prepared, real_trials
from .evaluation import save_predictions
from .protocol import (BOOTSTRAP_SEED, CRPS_CONTRASTS, EPOCH_MINUTES, GOAL_MAX, MODELS, OTHER_MINUTES,
                       PRIOR, PRIOR_BOUNDS, Protocol, SPLIT_SEED, TRAIN_SEEDS, VARIANTS, dump_json,
                       publish_directory, run_directory)
from .scoring import prior_replay, replay, resolution_check
from .training import load_frozen, microbatch_size, train


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def stage_lock(root: Path, name: str):
    locks = root / ".locks"
    locks.mkdir(exist_ok=True)
    with (locks / name).open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


@dataclass
class Suite:
    root: Path
    source: Path
    data: Prepared
    manifest: dict
    cfg: Protocol

    def reused(self, seed: int, model: str) -> bool:
        return seed == SPLIT_SEED and model in MODELS

    def model_dir(self, seed: int, model: str) -> Path:
        run = self.source if self.reused(seed, model) else self.root / "seeds" / str(seed)
        return run / "models" / model


def _verify_training(folder: Path, data: Prepared, name: str, cfg: Protocol, *, legacy: bool) -> dict:
    info = _read(folder / "training.json")
    expected = {"model": name, "seed": cfg.seed, "fingerprint": data.audit["fingerprint"],
                "protocol": asdict(cfg)}
    if not legacy:
        expected.update(spec=VARIANTS[name].metadata(), split_seed=SPLIT_SEED)
    if any(info.get(k) != v for k, v in expected.items()) or not 1 <= info["best_epoch"] <= info["epochs"]:
        raise ValueError(f"Training record does not match the suite: {folder}")
    weight = folder / "best.pt"
    hashes = {"checkpoint_sha256": sha256(weight), "history_sha256": sha256(folder / "history.csv")}
    if not legacy and any(info.get(k) != v for k, v in hashes.items()):
        raise ValueError(f"Completed model checksum mismatch: {folder}")
    load_frozen(weight, name, data, torch.device("cpu"), cfg)
    return {**info, **hashes}


def _make_manifest(source: Path, data: Prepared, cfg: Protocol) -> dict:
    archive = source / "evaluation"
    old = _read(archive / "manifest.json")
    if (old["kind"] != "formal" or old["protocol"] != asdict(cfg)
            or old["fingerprint"] != data.audit["fingerprint"] or set(old["training"]) != set(MODELS)):
        raise ValueError("Source run must contain the matching 2026 formal evaluation")
    imported = {}
    for name in MODELS:
        folder = source / "models" / name
        info = _verify_training(folder, data, name, cfg, legacy=True)
        if any(info.get(k) != v for k, v in old["training"][name].items()):
            raise ValueError(f"Source training record disagrees with archived evaluation for {name}")
        if old["training"][name].get("checkpoint_sha256") != info["checkpoint_sha256"]:
            raise ValueError(f"Unverified source weights for {name}")
        imported[name] = {k: info[k] for k in ("checkpoint_sha256", "history_sha256")}
        imported[name].update(training_sha256=sha256(folder / "training.json"),
                              predictions_sha256=sha256(archive / f"{name}.csv.gz"))
    settings = asdict(cfg)
    settings.pop("seed")
    return {"schema": 1, "source_run": source.name, "fingerprint": data.audit["fingerprint"],
            "source_evaluation_sha256": sha256(archive / "manifest.json"), "imported": imported,
            "split_seed": SPLIT_SEED, "train_seeds": list(TRAIN_SEEDS), "bootstrap_seed": BOOTSTRAP_SEED,
            "variants": {name: spec.metadata() for name, spec in VARIANTS.items()},
            "jobs": [{"seed": seed, "model": name, "origin": "source" if seed == SPLIT_SEED and name in MODELS
                      else "new"} for seed in TRAIN_SEEDS for name in VARIANTS],
            "protocol": settings, "partitions": {k: len(ids) for k, ids in data.ids.items()},
            "goal_bounds_m": [0., GOAL_MAX], "uniform_prior_m": list(PRIOR_BOUNDS),
            "primary_real_windows": ["first_5s", "full"], "crps_contrasts": CRPS_CONTRASTS}


def init_suite(root: Path, source: Path, cfg: Protocol | None = None) -> dict:
    if root == source or root.parent != source.parent:
        raise ValueError("Use a separate suite ID alongside the source run")
    cfg = cfg or Protocol()
    data = Prepared.open(source)
    manifest = _make_manifest(source, data, cfg)
    path = root / "suite_manifest.json"
    if not path.exists():
        try:
            with publish_directory(root) as work:
                dump_json(work / path.name, manifest)
        except OSError as error:
            collision = isinstance(error, FileExistsError) or error.errno == errno.ENOTEMPTY
            if not collision or not path.is_file():
                raise
    if _read(path) != manifest:
        raise ValueError("Suite manifest/source mismatch; use a distinct suite ID for a new protocol")
    result = refresh_budget(Suite(root, source, data, manifest, cfg))
    return {"manifest": str(path), "jobs": len(manifest["jobs"]), "reused": len(manifest["imported"]),
            "remaining_training_jobs": result["remaining_jobs"], "budget": str(root / "budget.json")}


def open_suite(root: Path, cfg: Protocol | None = None) -> Suite:
    path = root / "suite_manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"Initialize this comparison with suite init first: {path}")
    saved = _read(path)
    source = root.parent / run_directory(saved["source_run"]).name
    data = Prepared.open(source)
    cfg = cfg or Protocol()
    if saved != _make_manifest(source, data, cfg):
        raise ValueError("Source files, archived protocol or suite manifest changed")
    return Suite(root, source, data, saved, cfg)


def refresh_budget(suite: Suite) -> dict:
    """Use observed same-variant run times when possible; otherwise use the stated proxy."""
    with stage_lock(suite.root, "budget"):
        observations = {name: [] for name in VARIANTS}
        pending = []
        initial = [0., 0.]
        formal_jobs = [job for job in suite.manifest["jobs"] if job["origin"] == "new"]
        for job in formal_jobs:
            seed, name = job["seed"], job["model"]
            folder = suite.model_dir(seed, name)
            rates = EPOCH_MINUTES[f"{VARIANTS[name].encoder}_fmpe"]
            for i, rate in enumerate(rates):
                initial[i] += 80 * rate / 60
            if folder.is_dir():
                info = _read(folder / "training.json")
                observations[name].append(info["training_validation_seconds"] / 3600)
            else:
                pending.append(job)
        estimates = {}
        for name, spec in VARIANTS.items():
            proxy = name
            if not observations[name] and spec.head == "fmpe":
                proxy = f"{spec.encoder}_fmpe_no_vh"
            if observations[proxy]:
                hrs = median(observations[proxy])
                bounds, source = [hrs, hrs], f"observed median complete run: {proxy}"
            else:
                bounds = [80 * rate / 60 for rate in EPOCH_MINUTES[f"{spec.encoder}_fmpe"]]
                source = f"80 epochs, theoretical {spec.encoder} rates"
            estimates[name] = {"jobs": sum(j["model"] == name for j in pending),
                               "hours_per_job": bounds, "basis": source}
        other_hours = [len(formal_jobs) / 2 * minutes / 60 for minutes in OTHER_MINUTES]
        result = {"hardware": "single RTX 4060 Ti 8 GB, serial", "assumed_epochs": 80,
                  "initial_new_jobs": len(formal_jobs), "initial_training_validation_hours": initial,
                  "replay_reporting_allowance_hours": other_hours,
                  "initial_total_hours": [a + b for a, b in zip(initial, other_hours)],
                  "remaining_jobs": len(pending), "remaining_by_variant": estimates,
                  "remaining_training_hours": [sum(v["jobs"] * v["hours_per_job"][i] for v in estimates.values())
                                               for i in range(2)]}
        dump_json(suite.root / "budget.json", result)
    return result


def train_suite(suite: Suite, seeds: list[int], device: torch.device, models: list[str] | None = None,
                microbatch: int | None = None) -> dict:
    check = suite.root / "selfcheck.json"
    if not check.exists() or _read(check).get("suite_manifest_sha256") != sha256(suite.root / "suite_manifest.json"):
        raise ValueError("Run suite selfcheck for this manifest before formal training")
    names = list(VARIANTS) if models is None else models
    if not seeds or not names or set(seeds) - set(TRAIN_SEEDS) or set(names) - VARIANTS.keys():
        raise ValueError("Choose registered models and training seeds")
    completed, skipped = [], []
    for seed in dict.fromkeys(seeds):
        cfg = replace(suite.cfg, seed=seed)
        for name in dict.fromkeys(names):
            folder = suite.model_dir(seed, name)
            with stage_lock(suite.root, f"train-{seed}-{name}"):
                if folder.is_dir():
                    _verify_training(folder, suite.data, name, cfg, legacy=suite.reused(seed, name))
                    skipped.append([seed, name])
                    print(f"Verified existing {seed}/{name}", flush=True)
                else:
                    if suite.reused(seed, name):
                        raise FileNotFoundError(f"Missing frozen source model: {folder}")
                    print(f"Training {seed}/{name} -> {folder}", flush=True)
                    info = train(folder.parent.parent, suite.data, name, device, cfg, microbatch)
                    completed.append([seed, name])
                    remaining = refresh_budget(suite)["remaining_jobs"]
                    print(f"Completed {seed}/{name}, best epoch {info['best_epoch']}, {remaining} jobs remain", flush=True)
    return {"trained": completed, "verified_existing": skipped, "remaining_jobs": refresh_budget(suite)["remaining_jobs"]}


def evaluate_suite(suite: Suite, device: torch.device) -> dict:
    with stage_lock(suite.root, "evaluate"):
        return _evaluate(suite, device)


def _evaluate(suite: Suite, device: torch.device) -> dict:
    # Verify the entire roster before accessing the held-out simulation and human recordings.
    frozen = {}
    for seed in TRAIN_SEEDS:
        for name in VARIANTS:
            folder = suite.model_dir(seed, name)
            if not folder.is_dir():
                raise FileNotFoundError(f"Formal replay requires all 18 frozen models; missing {seed}/{name}")
            frozen[seed, name] = _verify_training(folder, suite.data, name, replace(suite.cfg, seed=seed),
                                                  legacy=suite.reused(seed, name))
    humans, sources = real_trials()
    old = _read(suite.source / "evaluation/manifest.json")
    test = suite.data.trials("test")
    # The absolute checkout directory is incidental; relative trials, signal definitions and raw hashes are pinned.
    def recording_identity(audit: dict) -> dict:
        return {group: {k: v for k, v in info.items() if k != "directory"} for group, info in audit.items()}

    if (recording_identity(sources) != recording_identity(old["real_sources"]) or len(test) != old["simulation_trials"]
            or len(humans) != old["real_trials"]):
        raise ValueError("Real sources or trial counts differ from the imported formal replay")
    trials = test + humans
    validation = suite.data.trials("validation")
    evaluation = suite.root / "evaluation"
    evaluation.mkdir(exist_ok=True)
    manifest_sha = sha256(suite.root / "suite_manifest.json")
    cells = []
    for (seed, name), info in frozen.items():
        cfg = replace(suite.cfg, seed=seed)
        identity = {"seed": seed, "model": name, "checkpoint_sha256": info["checkpoint_sha256"],
                    "suite_manifest_sha256": manifest_sha}
        if suite.reused(seed, name):
            path = suite.source / "evaluation" / f"{name}.csv.gz"
            entry = {**identity, "predictions_sha256": suite.manifest["imported"][name]["predictions_sha256"],
                     "validation_resolution": old["validation_resolution"][name], "origin": "source"}
        else:
            target = evaluation / str(seed) / name
            path = target / "predictions.csv.gz"
            if not target.exists():
                with publish_directory(target) as work:
                    print(f"Replaying frozen {seed}/{name}", flush=True)
                    model = load_frozen(suite.model_dir(seed, name) / "best.pt", name, suite.data, device, cfg)
                    batch = microbatch_size(name, None, cfg)
                    check = resolution_check(model, validation, cfg, batch)
                    out = work / path.name
                    rows = save_predictions(out, replay(model, trials, cfg.score_interval_s, cfg.score_particles,
                                                        cfg.heun_steps, batch))
                    dump_json(work / "record.json", {**identity, "rows": rows, "predictions_sha256": sha256(out),
                                                     "validation_resolution": check, "origin": "new"})
            entry = _read(target / "record.json")
        if any(entry.get(k) != v for k, v in identity.items()) or sha256(path) != entry["predictions_sha256"]:
            raise ValueError(f"Frozen predictions do not match {seed}/{name}")
        cells.append({**entry, "path": os.path.relpath(path, suite.root)})
    prior = evaluation / PRIOR
    if not prior.exists():
        with publish_directory(prior) as work:
            path = work / "predictions.csv.gz"
            save_predictions(path, prior_replay(trials, suite.cfg.score_interval_s))
            dump_json(work / "record.json", {"predictions_sha256": sha256(path), "suite_manifest_sha256": manifest_sha})
    prior_info = _read(prior / "record.json")
    prior_path = prior / "predictions.csv.gz"
    if prior_info["suite_manifest_sha256"] != manifest_sha or sha256(prior_path) != prior_info["predictions_sha256"]:
        raise ValueError("Prior archive mismatch")
    meta = {"suite_manifest_sha256": manifest_sha, "cells": cells,
            "prior": {**prior_info, "path": os.path.relpath(prior_path, suite.root)},
            "simulation_trials": len(test), "real_trials": len(humans)}
    dump_json(evaluation / "manifest.json", meta)
    return {"models": len(cells), "simulation_trials": len(test), "real_trials": len(humans),
            "manifest": str(evaluation / "manifest.json")}
