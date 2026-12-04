"""Fold-isolated prediction archives, timing and integration resolution checks."""

from __future__ import annotations

from itertools import chain
from time import perf_counter

import numpy as np
import torch

from refine_offline_human_intent_estimation.data.core import sha256
from ..evaluation import save_predictions
from ..protocol import dump_json, publish_directory
from ..scoring import WINDOWS, ScoredTrial, particle_scores, score_grid
from ..suite import stage_lock
from .data import CFG, read, split_keys
from .fit import verify_fit
from .flows import Correction, infer


@torch.no_grad()
def score(base, net, bank, trial):
    grid, frames, regular = score_grid(trial.times, CFG.score_interval)
    samples = infer(base, net, bank, trial.values, trial.times, frames)
    stats = particle_scores(samples, samples.new_full((len(frames),), trial.goal))
    if not torch.isfinite(stats).all() or (samples < 0).any() or (samples > 0.70).any():
        raise FloatingPointError(f"Invalid posterior for {trial.group}/{trial.trial_id}")
    return ScoredTrial(trial, grid, frames, regular, stats.cpu().numpy())


def diagnostics(base, net, bank, held_out):
    # Measure a single 5 s readout from reset. This is offline prefix latency including transfer.
    trial = held_out[0]
    stop = np.searchsorted(trial.times, 5.0 + 1e-9, side="right")
    values, times = trial.values[:stop], trial.times[:stop]
    frames = np.array([stop - 1])
    elapsed = []
    for i in range(12):
        start = perf_counter()
        infer(base, net, bank, values, times, frames).cpu()
        if i >= 2:
            elapsed.append(1000 * (perf_counter() - start))
    device = base.input_mean.device
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    fine_settings = dict(
        draws=2 * CFG.draws,
        particles=2 * CFG.particles,
        steps=2 * CFG.correction_steps,
        base_steps=2 * CFG.base_steps,
    )
    frozen = Correction("frozen_gru").to(device).eval()
    scores = []
    for i, t in enumerate(held_out):
        grid, frames, _ = score_grid(t.times, CFG.score_interval)
        fine = infer(base, net, bank, t.values, t.times, frames, **fine_settings)
        ref = infer(base, frozen, bank, t.values, t.times, frames, **fine_settings)
        truth = fine.new_full((len(grid),), t.goal)
        stats = particle_scores(fine, truth).cpu().numpy()
        ref_stats = particle_scores(ref, truth).cpu().numpy()
        if not np.isfinite(stats).all() or not np.isfinite(ref_stats).all():
            raise FloatingPointError("Nonfinite high-resolution real predictions")
        if i == 0:
            select = np.isclose(grid[:, None], [1.0, 5.0, 15.0, 25.0]).any(axis=1)
            coarse = infer(base, net, bank, t.values, t.times, frames[select])
            reference = particle_scores(coarse, coarse.new_full((len(coarse),), t.goal)).cpu().numpy()
            delta = np.abs(reference - stats[select])
        for window, (lo, hi) in WINDOWS.items():
            mask = (grid > lo + 1e-9) & (grid <= hi + 1e-9)
            scores.append(
                {
                    "group": t.group,
                    "id": t.trial_id,
                    "goal_m": t.goal,
                    "window": window,
                    "crps": float(stats[mask, -1].mean(dtype=np.float64)),
                    "mae": float(np.abs(stats[mask, 2] - t.goal).mean(dtype=np.float64)),
                    "frozen_crps": float(ref_stats[mask, -1].mean(dtype=np.float64)),
                    "frozen_mae": float(np.abs(ref_stats[mask, 2] - t.goal).mean(dtype=np.float64)),
                }
            )
    return {
        "hardware": hardware,
        "torch_version": str(torch.__version__),
        "latency_p50_ms": float(np.median(elapsed)),
        "latency_p95_ms": float(np.percentile(elapsed, 95)),
        "latency_samples_ms": elapsed,
        "latency_prefix_s": 5.0,
        "device": str(device),
        "resolution_trial": [trial.group, trial.trial_id],
        "resolution_times_s": [1.0, 5.0, 15.0, 25.0],
        "resolution_max_delta_median_m": delta[:, 2].max().item(),
        "resolution_max_delta_crps_m": delta[:, -1].max().item(),
        "fine_settings": fine_settings,
        "resolution_scores": scores,
    }


def evaluate_fold(exp, seed, method, split, base, bank, *, refresh_timing=False):
    fold = split["fold"]
    folder = exp.folder(seed, method, fold)
    ident = {
        "backbone_seed": seed,
        "method": method,
        "fold": fold,
        "manifest_sha256": sha256(exp.root / "manifest.json"),
    }
    checkpoint = verify_fit(folder, ident)["sha256"]
    path = folder / "evaluation"
    real = [exp.real[k] for k in split_keys(split, "test")]
    sim = exp.data.trials("test")
    n_rows = sum(len(score_grid(t.times, CFG.score_interval)[0]) for t in real)
    n_rows += len(sim) * len(score_grid(sim[0].times, CFG.score_interval)[0])
    with stage_lock(exp.root, f"eval_{seed}_{method}_{fold}"):
        net = Correction(method).to(base.input_mean.device).eval()
        net.load_state_dict(
            torch.load(folder / "fit/correction.pt", map_location=base.input_mean.device, weights_only=True)
        )
        if path.exists():
            info = read(path / "record.json")
            if (
                info["checkpoint_sha256"] != checkpoint
                or info["predictions_sha256"] != sha256(path / "predictions.csv.gz")
                or any(info.get(k) != v for k, v in ident.items())
            ):
                raise ValueError(f"Changed evaluation archive: {path}")
            if refresh_timing or "resolution_scores" not in info:
                info.update(diagnostics(base, net, bank, real))
                info["rows"] = n_rows
                dump_json(path / "record.json", info)
            return
        with publish_directory(path) as work:
            archive = work / "predictions.csv.gz"
            start = perf_counter()
            n = save_predictions(archive, (score(base, net, bank, trial) for trial in chain(real, sim)))
            if n != len(real) + len(sim):
                raise ValueError("Incomplete calibration replay")
            check = diagnostics(base, net, bank, real)
            dump_json(
                work / "record.json",
                {
                    **ident,
                    **check,
                    "checkpoint_sha256": checkpoint,
                    "predictions_sha256": sha256(archive),
                    "rows": n_rows,
                    "real_trials": len(real),
                    "simulation_trials": len(sim),
                    "seconds": perf_counter() - start,
                },
            )
        print(f"Scored {seed}/{method}/fold_{fold} ({n_rows} readouts)", flush=True)
