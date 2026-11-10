"""Recompute results from predictions, check provenance and untouched legacy files."""
from __future__ import annotations
import numpy as np
import torch
from ..data import sha256_file
from ..evaluate import aggregate
from .protocol import (ROOT, MODELS, SEEDS, VARIANTS, RTOL, ATOL, tasks, run_path, read,
                       write, checked_summary, check_experiment, inventory, refresh_registry, digest)
from .reporting import rows, collect, statistics, METRICS


def equal_rows(actual, expected, numeric):
    if len(actual)!=len(expected):
        raise ValueError("Result row count mismatch")
    for a,b in zip(actual,expected):
        if set(a)!=set(b):
            raise ValueError("Result schema mismatch")
        for k in a:
            if k in numeric:
                np.testing.assert_allclose(float(a[k]),float(b[k]),rtol=RTOL,atol=ATOL)
            elif str(a[k])!=str(b[k]):
                raise ValueError(f"Result identity differs: {k}: {a[k]} != {b[k]}")


def verify(exp):
    result={"accepted":False,"rtol":RTOL,"atol":ATOL}
    try:
        p=check_experiment(exp)
        if inventory()!=read(exp/"provenance/legacy_inventory.json"):
            raise ValueError("Historical artifacts changed")
        registry=refresh_registry(exp)
        if sum(r["status"]=="reused_existing_full" for r in registry)!=2 or sum(r["status"]=="completed" for r in registry)!=22:
            raise ValueError("Incomplete 2 reused + 22 trained matrix")
        out=exp/"evaluation"
        frozen=read(out/"checkpoints.json")
        windows=read(out/"windows.json")
        if windows!=read(ROOT/"results/test/windows.json"):
            raise ValueError("Test window list changed")
        common=np.load(out/"common_inputs.npz")
        oldcommon=np.load(ROOT/"results/test/common_inputs.npz")
        for k in common.files:
            np.testing.assert_array_equal(common[k],oldcommon[k])
        targets=common["measured_states"]
        initial={}
        regression={}
        for m,v,s in tasks():
            run=run_path(exp,m,v,s); summary=checked_summary(run)
            if summary["checkpoint_sha256"]!=frozen[f"{m}/{v}/seed_{s}"]:
                raise ValueError("Selected checkpoint changed")
            ckpt=torch.load(run/"best.pt",weights_only=False)
            if ckpt["metadata"]!=read(run/"config.json"):
                raise ValueError("Checkpoint metadata differs from config")
            for value in ckpt["state_dict"].values():
                if not torch.isfinite(value).all():
                    raise FloatingPointError("Nonfinite checkpoint")
            if (run/"import.json").exists():
                ih=read(run/"import.json")["initialization_sha256_reconstructed"]
            else:
                md=summary["metadata"]
                if md["experiment_protocol_hash"] != digest(p):
                    raise ValueError("Training protocol mismatch")
                if md["model"]!=m or md["variant"]!=v or md["seed"]!=s:
                    raise ValueError("Training task mismatch")
                if md["train_window_hash"]!=read(exp/"provenance/windows.json")["train"]["hash"] or md["validation_window_hash"]!=read(exp/"provenance/windows.json")["validation"]["hash"]:
                    raise ValueError("Training windows mismatch")
                ih=md["initialization_sha256"]
            if (m,s) in initial and initial[m,s]!=ih:
                raise ValueError("Initialization differs between objectives")
            initial[m,s]=ih
            history=read(run/"history.json")
            if set(h["stage"] for h in history)!={"stage1","stage2"}:
                raise ValueError("Missing stage")
            best=float("inf"); best_epoch=None
            for h in history:
                if h["score"]<best-1e-6:
                    best=h["score"];best_epoch=[h["stage"],h["epoch"]]
            if best_epoch!=summary["best_epoch"] or best!=summary["best_validation_score"]:
                raise ValueError("Global best checkpoint selection differs")
            d=out/m/v/f"seed_{s}"
            md=read(d/"metadata.json")
            for fname,sha in md["artifact_hashes"].items():
                if sha256_file(d/fname)!=sha:
                    raise ValueError(f"Evaluation artifact hash mismatch: {d/fname}")
            diag=md["diagnostics"][m]
            if diag["nonfinite_prediction_values"] or diag["nonfinite_stage_residuals"]:
                raise FloatingPointError("Nonfinite diagnostics")
            predicted=np.load(d/f"{m}_predictions.npz")["states"]
            if not np.isfinite(predicted).all():
                raise FloatingPointError("Nonfinite predictions")
            np.testing.assert_array_equal(predicted[:,0],targets[:,0])
            wr=rows(d/"window_errors.csv")
            horizons=p["base_configuration"]["test"]["horizons"]
            if len(wr)!=len(windows)*len(horizons):
                raise ValueError("Missing window error rows")
            for i,r in enumerate(wr):
                wi,hi=divmod(i,len(horizons)); h=horizons[hi]
                if int(r["window_id"])!=wi or int(r["horizon"])!=h or r["trial_uid"]!=windows[wi]["trial_uid"] or int(r["start"])!=windows[wi]["start"]:
                    raise ValueError("Window identity mismatch")
            stored=np.array([[float(r["position_error_m"]),float(r["velocity_error_mps"])] for r in wr])
            expected=(predicted[:,horizons,:2]-targets[:,horizons,:2]).reshape(-1,2)
            np.testing.assert_allclose(stored,expected,rtol=RTOL,atol=ATOL)
            equal_rows(rows(d/"metrics_long.csv"),aggregate(wr),set(METRICS)|{"windows","horizon","nonfinite_windows"})
            if v=="full" and s==7:
                old=np.load(ROOT/f"results/test/{m}_predictions.npz")["states"]
                np.testing.assert_allclose(predicted,old,rtol=RTOL,atol=ATOL)
                regression[m]={"max_prediction_abs_difference":float(np.max(np.abs(predicted-old)))}
                oldrows=[r for r in rows(ROOT/"results/test/metrics_long.csv") if r["model"]==m]
                equal_rows(rows(d/"metrics_long.csv"),oldrows,set(METRICS)|{"windows","horizon","nonfinite_windows"})
        raw=collect(exp);stats,pairs=statistics(raw)
        equal_rows(rows(out/"per_seed_metrics.csv"),raw,set(METRICS)|{"seed","horizon","windows","nonfinite_windows"})
        equal_rows(rows(out/"seed_summary.csv"),stats,{k+suffix for k in METRICS for suffix in ("_mean","_std")}|{"seeds","horizon"})
        equal_rows(rows(out/"paired_differences.csv"),pairs,{k+"_delta_vs_full" for k in METRICS}|{"seed","horizon"})
        for name in ("report.md","figures/structured_training_objective_ablation.pdf","figures/mlp_training_objective_ablation.pdf"):
            if not (exp/name).is_file():
                raise ValueError(f"Missing report artifact: {name}")
        result.update(accepted=True,tasks=24,reused=2,trained=22,windows=2028,
                      historical_artifacts_unchanged=True,full_seed7_regression=regression,
                      verification="predictions -> window errors -> grouped metrics -> seed sample SD and paired differences")
    except Exception as exc:
        result["error"]=f"{type(exc).__name__}: {exc}"
        write(exp/"acceptance.json",result)
        raise
    write(exp/"acceptance.json",result)
    print("ACCEPTED: 24 results, 22 new runs, historical artifacts unchanged",flush=True)
