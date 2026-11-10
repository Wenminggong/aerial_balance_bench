"""Immutable protocol, historical imports, and artifact identities."""
from __future__ import annotations

import hashlib
import json
import platform
import shutil
from pathlib import Path

import numpy as np
import torch

from ..config import ROOT, configuration, config_hash
from ..data import load_manifest, sha256_file, make_store, evaluation_references, window_hash
from ..train import runtime_sources, seed_all
from ..models import create_model

MODELS = ("structured", "mlp")
SEEDS = (7, 17, 27)
VARIANTS = {
    "full": (True, True),
    "without_rollout": (True, False),
    "without_integral": (False, True),
    "without_integral_and_rollout": (False, False),
}
LABELS = dict(zip(VARIANTS, ("Full", "Without rollout", "Without integral",
                           "Without integral and rollout")))
BASE = ROOT / "experiments/training_objective_ablation"
RTOL, ATOL = 1e-10, 1e-12


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def state_hash(state):
    h = hashlib.sha256()
    for key, value in sorted(state.items()):
        h.update(key.encode())
        array = value.detach().cpu().contiguous().numpy()
        h.update(str(array.dtype).encode())
        h.update(str(array.shape).encode())
        h.update(array.tobytes())
    return h.hexdigest()


def environment():
    return {"python": platform.python_version(), "torch": str(torch.__version__),
            "numpy": np.__version__, "device": "cpu", "dtype": "float64", "threads": 1}


def sources():
    result = runtime_sources()
    result["evaluate.py"] = sha256_file(ROOT / "evaluate.py")
    for path in sorted((ROOT / "ablation").glob("*.py")):
        result[str(path.relative_to(ROOT))] = sha256_file(path)
    return result


def protocol():
    return {"version": 1, "models": MODELS, "seeds": SEEDS, "variants": VARIANTS,
            "base_configuration": configuration(), "base_config_hash": config_hash(),
            "sources": sources(), "environment": environment(),
            "manifest_sha256": sha256_file(ROOT / "data/processed/manifest.json"),
            "dataset_hash": load_manifest()["dataset_hash"],
            "selection": "unchanged legacy validation score, global best across stages",
            "aggregation": "pooled-window RMSE per seed, then sample SD ddof=1 over seeds",
            "rtol": RTOL, "atol": ATOL}


def experiment_path():
    return BASE / ("v1_" + digest(protocol())[:16])


def check_experiment(exp):
    recorded = read(exp / "protocol.json")
    if digest(recorded) != digest(protocol()):
        raise ValueError("Protocol/source/environment changed; use a new experiment directory")
    return recorded


def tasks():
    return [(m, v, s) for v in VARIANTS for m in MODELS for s in SEEDS]


def key(model, variant, seed):
    return f"{model}/{variant}/seed_{seed}"


def run_path(exp, model, variant, seed):
    if model not in MODELS or variant not in VARIANTS or seed not in SEEDS:
        raise ValueError("Task outside the approved matrix")
    return exp / "runs" / key(model, variant, seed)


def inventory():
    paths = [ROOT / "configs/comparison.json", ROOT / "data/processed/manifest.json"]
    for folder in ("runs", "results", "docs"):
        paths.extend(p for p in (ROOT / folder).rglob("*") if p.is_file())
    return {str(p.relative_to(ROOT)): sha256_file(p) for p in sorted(paths)}


def checked_summary(run):
    summary = read(run / "summary.json")
    if sha256_file(run / "best.pt") != summary["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint hash mismatch: {run}")
    if (run / "import.json").exists():
        for name, value in read(run / "import.json")["copied_hashes"].items():
            if sha256_file(run / name) != value:
                raise ValueError(f"Imported artifact changed: {run / name}")
    elif (run / "config.json").exists() and read(run / "config.json") != summary["metadata"]:
        raise ValueError(f"Configuration mismatch: {run}")
    return summary


def refresh_registry(exp):
    entries = []
    for m, v, s in tasks():
        run = run_path(exp, m, v, s)
        status = "pending"
        if (run / "summary.json").exists():
            checked_summary(run)
            status = "reused_existing_full" if (run / "import.json").exists() else "completed"
        elif (run / "failure.json").exists():
            status = "failed"
        elif (run / "last.pt").exists() or (run / "config.json").exists():
            status = "interrupted"
        entries.append({"model": m, "variant": v, "seed": s, "status": status,
                        "run": str(run.relative_to(exp))})
    write(exp / "registry.json", entries)
    return entries


def prepare(exp):
    p = protocol()
    exp.mkdir(parents=True, exist_ok=True)
    if (exp / "protocol.json").exists():
        check_experiment(exp)
    else:
        write(exp / "protocol.json", p)
    for name, sha in p["sources"].items():
        dest = exp / "provenance/source_snapshot" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and sha256_file(dest) != sha:
            raise ValueError(f"Source snapshot changed: {dest}")
        if not dest.exists():
            shutil.copy2(ROOT / name, dest)
    old_inventory = exp / "provenance/legacy_inventory.json"
    if not old_inventory.exists():
        write(old_inventory, inventory())
    elif read(old_inventory) != inventory():
        raise ValueError("Historical artifacts changed since preparation")
    # Validate every processed file through the existing loader. Do not rebuild splits.
    windows = {}
    for split, horizon, limit, count in (("train", 33, None, 136964),
                                       ("validation", 33, 512, 512), ("test", 60, 2048, 2028)):
        store = make_store(split, horizon)
        refs = store.references if limit is None else evaluation_references(store, limit)
        if len(refs) != count or len(store.trials) != {"train": 79, "validation": 6, "test": 6}[split]:
            raise ValueError(f"Unexpected {split} split/window count")
        windows[split] = {"count": len(refs), "hash": window_hash(store, refs)}
    write(exp / "provenance/windows.json", windows)
    for model in MODELS:
        summary = read(ROOT / "runs" / f"{model}_completed.json")
        md = summary["metadata"]
        if md["configuration"] != configuration() or md["sources"] != runtime_sources():
            raise ValueError(f"Legacy {model} config/source mismatch")
        if md["manifest_sha256"] != p["manifest_sha256"] or md["dataset_hash"] != p["dataset_hash"]:
            raise ValueError("Legacy dataset mismatch")
        if any(md[k] != environment()[k] for k in environment()):
            raise ValueError("Legacy runtime environment mismatch")
        for split in ("train", "validation"):
            if md[f"{split}_window_hash"] != windows[split]["hash"]:
                raise ValueError("Legacy training/validation windows mismatch")
        source = ROOT / summary["run"]
        checked_summary(source)
        dest = run_path(exp, model, "full", 7)
        dest.mkdir(parents=True, exist_ok=True)
        copied = {}
        for name in ("best.pt", "last.pt", "summary.json", "history.json", "config.json", "validation_windows.json"):
            expected = sha256_file(source / name)
            if (dest / name).exists():
                if sha256_file(dest / name) != expected:
                    raise ValueError(f"Refusing to replace imported artifact: {dest / name}")
            else:
                shutil.copy2(source / name, dest / name)
            copied[name] = expected
        seed_all(7)
        initial = create_model(model, load_manifest())
        write(dest / "import.json", {"kind": "reused_existing_full", "source": str(source),
              "copied_hashes": copied, "initialization_sha256_reconstructed": state_hash(initial.state_dict())})
    refresh_registry(exp)
    print(f"Prepared {exp}: 2 historical Full imports, 22 new training tasks", flush=True)
