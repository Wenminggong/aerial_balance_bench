"""Fair paired prefix sampling, checkpoint selection and frozen model reloading."""
from __future__ import annotations

import csv
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Iterator

import numpy as np
import torch

from refine_offline_human_intent_estimation.data.core import sha256
from .datasets import Prepared
from .models import PosteriorModel, goal_coordinate
from .protocol import DT, GOAL_MAX, GROUPS, MODELS, SPLIT_SEED, VARIANTS, Protocol, dump_json, publish_directory
from .scoring import validation_crps


def epoch_batches(ids: list[int], n_envs: int, epoch: int, cfg: Protocol) -> Iterator[tuple]:
    """Same batch order, native readout frames and flow draws for either encoder."""
    order_rng, prefix_rng, flow_rng = [np.random.default_rng([cfg.seed, epoch, stream])
                                      for stream in range(3)]
    keys = np.concatenate([g * n_envs + np.asarray(ids) for g in range(len(GROUPS))])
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
    n_envs = len(data.goals)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    batch_loss = torch.zeros((), device=device)
    for start in range(0, len(keys), microbatch):
        sl = slice(start, start + microbatch)
        env_ids = keys[sl] % n_envs
        stop = int(frames[sl].max()) + 1
        observations = data.features[keys[sl] // n_envs, env_ids, :stop]
        history = model.encode(torch.as_tensor(observations, device=device))
        cut = torch.as_tensor(frames[sl], device=device)
        selected = history[torch.arange(len(env_ids), device=device)[:, None], cut].flatten(0, 1)
        goal = torch.as_tensor(data.goals[env_ids], dtype=torch.float32, device=device)
        y = goal_coordinate(goal).repeat_interleave(cut.shape[1])
        loss = model.training_loss(selected, y, torch.as_tensor(noise[sl].ravel(), device=device),
                                   torch.as_tensor(flow_times[sl].ravel(), device=device), cfg.sigma_min)
        weighted = loss * (len(env_ids) / len(keys))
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
    updates, best_epoch, best_crps = 0, 0, float("inf")
    started = perf_counter()
    with publish_directory(run / "models" / name) as work:
        with (work / "history.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("epoch", "total_updates", "training_loss", "validation_macro_crps_m",
                             "training_seconds", "validation_seconds"))
            for epoch in range(1, cfg.epochs + 1):
                epoch_start = perf_counter()
                losses = []
                for batch in epoch_batches(data.ids["train"], len(data.goals), epoch, cfg):
                    losses.append(update_batch(model, optimizer, data, batch, micro, cfg))
                updates += len(losses)
                validation_start = perf_counter()
                crps = validation_crps(model, validation, cfg, micro)
                writer.writerow((epoch, updates, np.mean(losses), crps, validation_start - epoch_start,
                                 perf_counter() - validation_start))
                stream.flush()
                print(f"{name} epoch {epoch}, validation CRPS {crps:.5f} m", flush=True)
                if crps < best_crps:
                    best_epoch, best_crps = epoch, crps
                    torch.save(checkpoint(model, data, cfg, epoch, crps), work / "best.pt")
                if epoch - best_epoch >= cfg.patience:
                    break
        result = {"model": name, "seed": cfg.seed, "best_epoch": best_epoch, "epochs": epoch,
                  "optimizer_updates": updates, "validation_crps_m": best_crps,
                  "parameters": sum(p.numel() for p in model.parameters()), "device": str(device),
                  "microbatch": micro, "protocol": asdict(cfg), "fingerprint": data.audit["fingerprint"],
                  "spec": model.spec.metadata(), "split_seed": SPLIT_SEED,
                  "loss": "fm_mse" if model.spec.head == "fmpe" else "nll_y",
                  "training_validation_seconds": perf_counter() - started,
                  "checkpoint_sha256": sha256(work / "best.pt"), "history_sha256": sha256(work / "history.csv")}
        dump_json(work / "training.json", result)
    return result
