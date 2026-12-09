"""Fair paired prefix sampling, checkpoint selection and frozen model reloading."""
from __future__ import annotations

import csv
import shutil
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Iterator

import numpy as np
import torch

from refine_offline_human_intent_estimation.data.core import sha256
from .datasets import Prepared
from .models import PosteriorModel, goal_coordinate
from .protocol import (DT, GOAL_MAX, GROUPS, MODELS, SPLIT_SEED, VARIANTS, MedianMAEProtocol,
                       Protocol, dump_json, publish_directory)
from .scoring import validation_scores


def epoch_batches(ids: list[int], n_envs: int | None, epoch: int, cfg: Protocol) -> Iterator[tuple]:
    """Same batch order, native readout frames and flow draws for either encoder."""
    order_rng, prefix_rng, flow_rng = [np.random.default_rng([cfg.seed, epoch, stream])
                                      for stream in range(3)]
    keys = (np.array(ids, dtype=np.int64, copy=True) if n_envs is None else
            np.concatenate([g * n_envs + np.asarray(ids) for g in range(len(GROUPS))]))
    order_rng.shuffle(keys)
    # Zero-based indices: frame 299 is the observation received at t=5 s.
    boundaries = np.rint(np.array([0, 5, 20, 30]) / DT).astype(int)
    for start in range(0, len(keys), cfg.batch_size):
        block = keys[start:start + cfg.batch_size]
        shape = (len(block), 3)
        cuts = prefix_rng.integers(boundaries[:-1], boundaries[1:], size=shape)
        yield (block, cuts, flow_rng.standard_normal(shape, dtype=np.float32),
               flow_rng.random(shape, dtype=np.float32))


def update_batch(model: PosteriorModel, optimizer: torch.optim.Optimizer, data: Prepared,
                 batch: tuple, microbatch: int, cfg: Protocol) -> float:
    keys, frames, noise, flow_times = batch
    device = model.input_mean.device
    model.train()
    optimizer.zero_grad(set_to_none=True)
    batch_loss = torch.zeros((), device=device)
    for start in range(0, len(keys), microbatch):
        sl = slice(start, start + microbatch)
        stop = int(frames[sl].max()) + 1
        observations, goals = data.read_batch(keys[sl], stop)
        history = model.encode(torch.as_tensor(observations, device=device))
        cut = torch.as_tensor(frames[sl], device=device)
        selected = history[torch.arange(len(goals), device=device)[:, None], cut].flatten(0, 1)
        goal = torch.as_tensor(goals, dtype=torch.float32, device=device)
        y = goal_coordinate(goal).repeat_interleave(cut.shape[1])
        loss = model.training_loss(selected, y, torch.as_tensor(noise[sl].ravel(), device=device),
                                   torch.as_tensor(flow_times[sl].ravel(), device=device), cfg.sigma_min)
        weighted = loss * (len(goals) / len(keys))
        weighted.backward()
        batch_loss += weighted.detach()
    if not torch.isfinite(batch_loss):
        raise FloatingPointError("Nonfinite training loss")
    optimizer.step()
    return float(batch_loss)


def _checkpoint_metadata(name: str, data: Prepared, cfg: Protocol, *, legacy: bool = False) -> dict:
    spec = VARIANTS[name]
    fields = {"model": name, "normalizer": spec.normalizer(data.audit["normalizer"]),
              "features": list(spec.features), "goal_bounds": [0., GOAL_MAX],
              "fingerprint": data.audit["fingerprint"], "protocol": asdict(cfg)}
    if name in MODELS and (cfg.seed == SPLIT_SEED or legacy):
        return {"schema": 1, **fields}
    return {"schema": 2, "spec": spec.metadata(), "split_seed": SPLIT_SEED, "train_seed": cfg.seed, **fields}


def checkpoint(model: PosteriorModel, data: Prepared, cfg: Protocol, epoch: int, crps: float) -> dict:
    return {**_checkpoint_metadata(model.name, data, cfg), "state_dict": model.state_dict(),
            "epoch": epoch, "validation_crps_m": crps}


def load_frozen(path: Path, name: str, data: Prepared, device: torch.device,
                cfg: Protocol) -> PosteriorModel:
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    expected = _checkpoint_metadata(name, data, cfg, legacy=artifact.get("schema") == 1)
    if any(artifact.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{path}: checkpoint/data/protocol mismatch")
    model = PosteriorModel(name, data.audit["normalizer"])
    model.load_state_dict(artifact["state_dict"])
    return model.to(device).eval()


def microbatch_size(name: str, requested: int | None, cfg: Protocol) -> int:
    default = min(4, cfg.batch_size) if VARIANTS[name].encoder == "transformer" else cfg.batch_size
    size = requested if requested is not None else default
    if not 1 <= size <= cfg.batch_size:
        raise ValueError(f"microbatch must be in 1..{cfg.batch_size}")
    return size


def train(run: Path, data: Prepared, name: str, device: torch.device, cfg: Protocol,
          microbatch: int | None = None) -> dict:
    micro = microbatch_size(name, microbatch, cfg)
    torch.manual_seed(cfg.seed)
    model = PosteriorModel(name, data.audit["normalizer"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    validation = data.trials("validation")
    updates, best_epoch, best_score = 0, 0, float("inf")
    by_mae = isinstance(cfg, MedianMAEProtocol)
    extra_columns = ("validation_macro_median_mae_m",) if by_mae else ()
    started = perf_counter()
    with publish_directory(run / "models" / name) as work:
        with (work / "history.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("epoch", "total_updates", "training_loss", "validation_macro_crps_m",
                             "training_seconds", "validation_seconds", *extra_columns))
            for epoch in range(1, cfg.epochs + 1):
                epoch_start = perf_counter()
                losses = []
                for batch in epoch_batches(data.ids["train"], data.paired_env_count, epoch, cfg):
                    losses.append(update_batch(model, optimizer, data, batch, micro, cfg))
                updates += len(losses)
                validation_start = perf_counter()
                crps, mae = validation_scores(model, validation, cfg, micro, data.groups)
                if not np.isfinite([crps, mae]).all():
                    raise FloatingPointError("Nonfinite simulation validation score")
                writer.writerow((epoch, updates, np.mean(losses), crps, validation_start - epoch_start,
                                 perf_counter() - validation_start, *((mae,) if by_mae else ())))
                stream.flush()
                print(f"{name} epoch {epoch}, validation CRPS {crps:.5f} m, median MAE {mae:.5f} m", flush=True)
                score = mae if by_mae else crps
                if score < best_score:
                    best_epoch, best_score, best_crps = epoch, score, crps
                    weights = checkpoint(model, data, cfg, epoch, crps)
                    if by_mae:
                        weights["validation_median_mae_m"] = mae
                    torch.save(weights, work / "best.pt")
                early_stop = epoch - best_epoch >= cfg.patience
                if by_mae and (epoch == cfg.control_epochs or
                               (epoch < cfg.control_epochs and (early_stop or epoch == cfg.epochs))):
                    shutil.copyfile(work / "best.pt", work / "best_100.pt")
                    control = {"best_epoch": best_epoch, "epochs": epoch, "validation_crps_m": best_crps,
                               "validation_median_mae_m": best_score, "checkpoint_sha256": sha256(work / "best_100.pt")}
                if early_stop:
                    break
        result = {"model": name, "seed": cfg.seed, "best_epoch": best_epoch, "epochs": epoch,
                  "optimizer_updates": updates, "validation_crps_m": best_crps,
                  "parameters": sum(p.numel() for p in model.parameters()), "device": str(device),
                  "microbatch": micro, "protocol": asdict(cfg), "fingerprint": data.audit["fingerprint"],
                  "spec": model.spec.metadata(), "split_seed": SPLIT_SEED,
                  "loss": "fm_mse" if model.spec.head == "fmpe" else "nll_y",
                  "training_validation_seconds": perf_counter() - started,
                  "checkpoint_sha256": sha256(work / "best.pt"), "history_sha256": sha256(work / "history.csv")}
        if by_mae:
            result.update(validation_median_mae_m=best_score, control_100=control,
                          stopping_reason="patience" if early_stop else "epoch_limit")
        dump_json(work / "training.json", result)
    return result
