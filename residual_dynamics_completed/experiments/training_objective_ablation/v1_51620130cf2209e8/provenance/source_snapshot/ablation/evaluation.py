"""One causal 60-step rollout per shared window, with no state resets."""
from __future__ import annotations
import json
from dataclasses import fields
import numpy as np
import torch
from ..config import ROOT, configuration, config_hash
from ..data import make_store, load_manifest, evaluation_references, window_hash, window_records, sha256_file
from ..dynamics import rollout_causal_dynamics, causal_features_torch
from ..models import create_model
from ..train import seed_all

from ..evaluate import write_csv, aggregate
from .protocol import (tasks, run_path, checked_summary, read, write, check_experiment)

def evaluate_one(out, name, model, model_summary, store, refs):
    windows = window_records(store, refs)
    (out / "windows.json").write_text(json.dumps(windows, indent=2)+"\n")
    all_rows, diagnostics, model_metadata = [], {}, {}
    for name in (name,):
        model_metadata[name] = model_summary
        predictions, saturated, total_stage_points, nonfinite_stage_points = [], 0, 0, 0
        with torch.no_grad():
            for offset in range(0, len(refs), 256):
                chunk = refs[offset:offset+256]
                batch = store.make_batch(chunk, torch.device("cpu"))
                rollout = rollout_causal_dynamics(model, batch.causal_state[:, 0], batch.commands,
                    batch.dt, batch.constants, batch.geometry, batch.response)
                predictions.append(rollout.states.numpy())
                expand = lambda obj: type(obj)(**{f.name: getattr(obj, f.name)[:, None, None] for f in fields(obj)})
                features, _, _ = causal_features_torch(rollout.stage_states, expand(batch.constants), expand(batch.geometry))
                residual = model(features)
                saturated += int((residual.abs() >= .99*.25).sum())
                total_stage_points += residual.numel()
                nonfinite_stage_points += int((~torch.isfinite(residual)).sum())
                for local, ref in enumerate(chunk):
                    trial = store.trials[ref.trial_index]
                    for horizon in configuration()["test"]["horizons"]:
                        errors = rollout.states[local, horizon] - batch.causal_state[local, horizon]
                        all_rows.append({"model": name, "window_id": offset+local, "trial_uid": trial.trial_uid,
                            "reference_type": trial.reference_type, "start": ref.start, "horizon": horizon,
                            "elapsed_s": float(batch.dt[local, :horizon].sum()),
                            "position_error_m": float(errors[0]), "velocity_error_mps": float(errors[1])})
            point_errors = []
            point_saturated, point_count = 0, 0
            for trial in store.trials:
                mask = trial.arrays["rbf_valid"].astype(bool)
                features = torch.as_tensor(trial.arrays["features"][mask], dtype=torch.float64)
                residual = model(features).numpy()
                point_errors.append(residual - trial.arrays["residual_target"][mask])
                point_saturated += int(np.sum(np.abs(residual) >= .99*.25))
                point_count += residual.size
        predicted = np.concatenate(predictions)
        np.savez_compressed(out / f"{name}_predictions.npz", states=predicted)
        point_errors = np.concatenate(point_errors)
        diagnostics[name] = {"point_acceleration_rmse_mps2": float(np.sqrt(np.mean(point_errors**2))),
            "point_acceleration_mae_mps2": float(np.mean(np.abs(point_errors))), "point_count": point_count,
            "point_saturation_fraction": point_saturated/point_count,
            "rollout_stage_saturation_fraction": saturated/total_stage_points,
            "nonfinite_stage_residuals": nonfinite_stage_points,
            "nonfinite_prediction_values": int(np.sum(~np.isfinite(predicted))),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)}
        print(f"Evaluated {name}: {len(refs)} shared windows", flush=True)
    write_csv(out / "window_errors.csv", all_rows)
    write_csv(out / "metrics_long.csv", aggregate(all_rows))
    metadata = {"split": "test", "windows": len(refs), "window_hash": window_hash(store, refs),
        "dataset_hash": load_manifest()["dataset_hash"], "config_hash": config_hash(),
        "protocol": configuration(), "models": model_metadata, "diagnostics": diagnostics,
        "evaluation_sources": {p: sha256_file(ROOT / p) for p in ("evaluate.py", "dynamics.py", "data.py", "ablation/evaluation.py")},
        "artifact_hashes": {p.name: sha256_file(p) for p in out.iterdir() if p.is_file()}}
    if not all(np.isfinite(d["point_acceleration_rmse_mps2"]) for d in diagnostics.values()):
        write(out / "failure.json", {"error": "Nonfinite point diagnostics; predictions and errors retained"})
        raise FloatingPointError("Nonfinite point diagnostics")
    write(out / "metadata.json", metadata)
    if any(d["nonfinite_prediction_values"] or d["nonfinite_stage_residuals"] for d in diagnostics.values()):
        raise FloatingPointError("Nonfinite outputs recorded: experiment not accepted")


def evaluate(exp):
    check_experiment(exp)
    seed_all()
    summaries = { (m,v,s): checked_summary(run_path(exp,m,v,s)) for m,v,s in tasks() }
    store = make_store("test", 60)
    refs = evaluation_references(store, 2048)
    old = read(ROOT / "results/test/metadata.json")
    if len(refs) != 2028 or window_hash(store, refs) != old["window_hash"]:
        raise ValueError("Test window protocol changed")
    out = exp / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    frozen = {f"{m}/{v}/seed_{s}": x["checkpoint_sha256"] for (m,v,s),x in summaries.items()}
    if (out / "checkpoints.json").exists() and read(out / "checkpoints.json") != frozen:
        raise ValueError("Evaluation checkpoints changed")
    write(out / "checkpoints.json", frozen)
    write(out / "windows.json", window_records(store, refs))
    if not (out / "common_inputs.npz").exists():
        batches = [store.make_batch(refs[i:i+256],torch.device("cpu")) for i in range(0,len(refs),256)]
        np.savez_compressed(out / "common_inputs.npz",
            measured_states=np.concatenate([b.causal_state.numpy() for b in batches]),
            commands=np.concatenate([b.commands.numpy() for b in batches]),
            dt=np.concatenate([b.dt.numpy() for b in batches]))
    for m,v,s in tasks():
        run = run_path(exp,m,v,s)
        target = out / m / v / f"seed_{s}"
        target.mkdir(parents=True, exist_ok=True)
        if (target / "metadata.json").exists():
            md=read(target / "metadata.json")
            if md["models"][m]["checkpoint_sha256"] != frozen[f"{m}/{v}/seed_{s}"]:
                raise ValueError("Completed evaluation has a different checkpoint")
            for name,sha in md["artifact_hashes"].items():
                if sha256_file(target/name)!=sha:
                    raise ValueError(f"Evaluation artifact changed: {target/name}")
            if any(md["diagnostics"][m][k] for k in ("nonfinite_prediction_values","nonfinite_stage_residuals")):
                raise FloatingPointError("Previously recorded nonfinite evaluation")
            continue
        model = create_model(m, load_manifest())
        model.load_state_dict(torch.load(run / "best.pt", weights_only=False)["state_dict"])
        evaluate_one(target, m, model.eval(), summaries[m,v,s], store, refs)
    write(out / "complete.json", {"tasks":24,"windows":2028,"window_hash":window_hash(store,refs),
                                 "checkpoints":frozen})
