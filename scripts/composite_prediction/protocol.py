"""Fixed data inventory, blocked splits, and content-addressed offline artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import yaml

from scripts.calibrate_composite_arj import ROOT, RW, SOURCES, recording
from human_prediction_impact.protocol import sha256
from .fit import Sample

STUDY_ROOT = ROOT / "human_prediction_impact/results/composite_predictor_offline"
ARJ_CONFIG = ROOT / "human_prediction_impact/configs/composite_arj.yaml"
FILES = {
    **SOURCES,
    **{
        f"rw_d{d}_reactive": RW / f"d{d:02}_tau000_n30/reactive/attempt_001/rollout.h5" for d in (0, 18)
    },
}
TRAIN = {"random-walk": ("rw_d0", "rw_d18"), "cooperative": ("coop_measured", "coop_seed1907")}
TEST = {"random-walk": "rw_seed1907", "cooperative": "coop_seed2909"}
TRANSFER = {
    "random-walk": (*TRAIN["random-walk"], "rw_d0_reactive", "rw_d18_reactive", "rw_legacy"),
    "cooperative": (*TRAIN["cooperative"], "coop_reactive"),
}
BOOTSTRAP_SEED = 3027
BOOTSTRAPS = 5000


def split_ids(n, split):
    ids = np.arange(n)
    if split == "primary":
        return ids
    residues = {"train": (0, 1, 2), "development": (3,), "transfer": (4,)}
    return ids[np.isin(ids % 5, residues[split])]


def inventory():
    data = {}
    for name, path in FILES.items():
        if path.suffix == ".h5":
            with h5py.File(path) as f:
                meta = json.loads(f.attrs["metadata"])
                if not f.attrs["complete"]:
                    raise ValueError(f"Incomplete recording {path}")
                n, seed = len(f["lengths"]), meta["protocol"]["seed"]
            resolved = None
        else:
            resolved = path.with_name("resolved_run.yaml")
            meta = yaml.safe_load(resolved.read_text())
            n, seed = meta["num_envs"], meta["seed"]
        roles = []
        if any(name in names for names in TRAIN.values()):
            roles.extend(("train", "development"))
        if any(name in names for names in TRANSFER.values()):
            roles.append("transfer")
        if name in TEST.values():
            roles.append("primary")
        data[name] = dict(
            path=str(path.relative_to(ROOT)),
            sha256=sha256(path),
            seed=seed,
            resolved_sha256=sha256(resolved) if resolved else None,
            splits={role: split_ids(n, role).tolist() for role in roles},
        )
    sources = [
        *Path(__file__).parent.glob("*.py"),
        ROOT / "scripts/calibrate_composite_arj.py",
        ARJ_CONFIG,
        ROOT / "baselines/human_motion_estimator.py",
        ROOT / "baselines/ball_beam_dynamics.py",
        ROOT / "baselines/base_policy.py",
    ]
    manifest = dict(
        data=data,
        sources={str(p.relative_to(ROOT)): sha256(p) for p in sorted(sources)},
        bootstrap_draws=BOOTSTRAPS,
        bootstrap_seed=BOOTSTRAP_SEED,
        control_hz=60,
    )
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    return digest[:16], manifest


def load_sample(name, role, manifest):
    ids = np.array(manifest["data"][name]["splits"][role], dtype=int)
    log = recording(name, ids, path=FILES[name])
    return Sample.prepare(name, ids, log)


def fit_models(manifest):
    from .fit import fit_cooperative, fit_random_walk

    result = {}
    for mode, names in TRAIN.items():
        train = [load_sample(k, "train", manifest) for k in names]
        dev = [load_sample(k, "development", manifest) for k in names]
        fit = fit_random_walk if mode == "random-walk" else fit_cooperative
        result[mode] = fit(train, dev)
        print(mode, "development loss ratios", result[mode]["development_loss"], flush=True)
    return result


def freeze(fit, identity):
    arj = yaml.safe_load(ARJ_CONFIG.read_text())
    return dict(
        identity=identity,
        step_dt=1 / 60,
        max_lead_steps=60,
        modes={
            mode: dict(selected=row["selected"], candidates=row["candidates"], arj=arj[mode])
            for mode, row in fit.items()
        },
    )
