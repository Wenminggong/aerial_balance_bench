"""Deterministic two-stage training; epoch-boundary exact resume."""
from __future__ import annotations
import copy
import json
import math
import random
import time
import numpy as np
import torch
from ..config import load_config
from ..data import load_manifest, window_records, sha256_file
from ..models import create_model
from ..losses import _selection_metrics
from .objective import objective_loss
from .protocol import state_hash, write, checked_summary
from ..train import seed_all, save_checkpoint


def fit(name, variant, cfg, run, metadata, train_store, val_store, val_refs, resume=False):
    """Legacy two-stage update order, isolated output and explicit objective flags."""
    manifest = load_manifest()
    seed_all(cfg["seed"])
    run.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run / "last.pt"
    if (run / "summary.json").exists():
        checked_summary(run)
        return
    if (run / "config.json").exists() and not resume:
        raise RuntimeError(f"Incomplete run exists; use --resume: {run}")
    model = create_model(name, manifest)
    metadata = {**metadata, "configuration": cfg, "initialization_sha256": state_hash(model.state_dict())}
    if (run / "config.json").exists() and json.loads((run / "config.json").read_text()) != metadata:
        raise ValueError("Resume metadata changed")
    write(run / "config.json", metadata)
    write(run / "validation_windows.json", window_records(val_store, val_refs))
    # Match the original reseeding immediately before _fit.
    seed_all(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    best_state, best_score, best_epoch = copy.deepcopy(model.state_dict()), math.inf, None
    history, elapsed_before, start_stage, start_epoch, stale, resume_optimizer = [], 0., 0, 1, 0, None
    if resume and checkpoint_path.exists():
        saved = torch.load(checkpoint_path, weights_only=False)
        assert saved["metadata"] == metadata, "Resume metadata changed"
        model.load_state_dict(saved["state_dict"])
        best_state, best_score, best_epoch = saved["best_state"], saved["best_score"], saved["best_epoch"]
        history, elapsed_before = saved["history"], saved["elapsed_s"]
        start_stage, start_epoch, stale = saved["next_stage"], saved["next_epoch"], saved["stale"]
        resume_optimizer = saved["optimizer"]
        rng.bit_generator.state = saved["numpy_generator_state"]
        torch.set_rng_state(saved["torch_rng_state"])
        random.setstate(saved["python_rng_state"])
        np.random.set_state(saved["numpy_rng_state"])
    began = time.monotonic()
    for stage_index in range(start_stage, len(cfg["stages"])):
        stage = cfg["stages"][stage_index]
        optimizer = torch.optim.Adam(model.parameters(), lr=stage["lr"])
        if stage_index == start_stage and resume_optimizer is not None:
            optimizer.load_state_dict(resume_optimizer)
        else:
            stale = 0
        first_epoch = start_epoch if stage_index == start_stage else 1
        for epoch in range(first_epoch, stage["epochs"]+1):
            model.train()
            accumulated = 0.
            for _ in range(stage["steps"]):
                refs = train_store.sample(rng, cfg["batch_size"])
                batch = train_store.make_batch(refs, torch.device("cpu"))
                optimizer.zero_grad(set_to_none=True)
                loss = objective_loss(model, batch, load_config(), variant=variant, rollout_weight=stage["rollout_weight"])
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss: {name}, {stage_index}, {epoch}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"], error_if_nonfinite=True)
                optimizer.step()
                model.project()
                accumulated += float(loss.detach())
            model.eval()
            metrics = _selection_metrics(model, val_store, val_refs, load_config())
            if not all(math.isfinite(v) for v in metrics.values()):
                raise FloatingPointError("Nonfinite validation metric")
            if metrics["score"] < best_score - cfg["min_improvement"]:
                best_score, best_state, best_epoch = metrics["score"], copy.deepcopy(model.state_dict()), [stage["name"], epoch]
                stale = 0
            else:
                stale += 1
            history.append({"stage": stage["name"], "epoch": epoch, "train_loss": accumulated/stage["steps"],
                            **metrics, "best_score": best_score})
            end_stage = stale >= cfg["patience"] or epoch == stage["epochs"]
            if end_stage:
                model.load_state_dict(best_state)
            save_checkpoint(checkpoint_path, {"metadata": metadata, "state_dict": model.state_dict(),
                "best_state": best_state, "best_score": best_score, "best_epoch": best_epoch,
                "history": history, "elapsed_s": elapsed_before + time.monotonic()-began,
                "next_stage": stage_index+1 if end_stage else stage_index,
                "next_epoch": 1 if end_stage else epoch+1, "stale": 0 if end_stage else stale,
                "optimizer": None if end_stage else optimizer.state_dict(),
                "numpy_generator_state": rng.bit_generator.state, "torch_rng_state": torch.get_rng_state(),
                "python_rng_state": random.getstate(), "numpy_rng_state": np.random.get_state()})
            write(run / "history.json", history)
            print(f"{name} {stage['name']} {epoch}: loss={accumulated/stage['steps']:.6g} val={metrics['score']:.9f} best={best_score:.9f}", flush=True)
            if end_stage:
                break
    model.load_state_dict(best_state)
    elapsed = elapsed_before + time.monotonic()-began
    save_checkpoint(run / "best.pt", {"metadata": metadata, "state_dict": best_state,
                                     "best_score": best_score, "best_epoch": best_epoch})
    summary = {"model": name, "variant": variant, "seed": cfg["seed"], "run": str(run), "best_validation_score": best_score,
               "best_epoch": best_epoch, "elapsed_s": elapsed,
               "epochs": {s["name"]: sum(h["stage"]==s["name"] for h in history) for s in cfg["stages"]},
               "checkpoint_sha256": sha256_file(run / "best.pt"), "metadata": metadata,
               "updates": sum(next(s["steps"] for s in cfg["stages"] if s["name"]==h["stage"]) for h in history)}
    write(run / "summary.json", summary)
    print(f"COMPLETE {name}: {best_score:.12f} ({elapsed:.1f}s)", flush=True)
