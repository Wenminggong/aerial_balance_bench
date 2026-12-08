"""Prepare, fit and publish independent operator folds."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
import fcntl
import json
from pathlib import Path

import numpy as np
import pandas as pd

from refine_offline_human_intent_estimation.data.core import sha256
from ..behavior_replay import strength_profiles
from ..protocol import REAL_GROUPS, dump_json, publish_directory
from .data import SOURCES, Record, fingerprint, load_operator, splits
from .metrics import action_shape, errors
from .models import CORES, MODES, VARIANTS, Gains, Timing, predict, protocol_spec
from .search import best_index, inner_search, make_banks

DEFAULT_RUN = "human_model_by_operator_v1"
FORMAL = tuple(f"{core}_{v}" for core in CORES for v in VARIANTS)
BASELINES = ("zero", "archive_weak", "archive_middle", "archive_strong")
NAMES = (*FORMAL, *(f"{m}_blind" for m in FORMAL), *BASELINES)


@contextmanager
def lock(root: Path, name: str):
    root.mkdir(parents=True, exist_ok=True)
    with (root / f".operator_{name}.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def read_json(path: Path):
    return json.loads(path.read_text())


def prepare(root: Path) -> Path:
    with lock(root, "prepare"):
        file = root / "manifest.json"
        if not file.exists() and any(not p.name.startswith(".operator_") for p in root.iterdir()):
            raise ValueError(f"Use a new operator-fit run directory: {root}")
        spec = protocol_spec()
        operators = {}
        for group in REAL_GROUPS:
            records, audit = load_operator(group)
            membership = splits(records)
            operators[group] = dict(
                audit=audit, splits=membership, signature=fingerprint([spec, audit, membership])
            )
        manifest = dict(
            experiment="human_model_by_operator",
            protocol=spec,
            operators=operators,
            predictions=list(NAMES),
            sources=list(SOURCES),
        )
        if file.exists() and fingerprint(read_json(file)) != fingerprint(manifest):
            raise ValueError("Data or protocol changed; use a new run ID")
        if not file.exists():
            dump_json(file, manifest)
    return file


def manifest_for(root: Path) -> dict:
    m = read_json(root / "manifest.json")
    if m.get("experiment") != "human_model_by_operator" or fingerprint(m["protocol"]) != fingerprint(
        protocol_spec()
    ):
        raise ValueError("Prepared protocol mismatch; prepare a new run ID")
    if (
        set(m["operators"]) != set(REAL_GROUPS)
        or m["sources"] != list(SOURCES)
        or m["predictions"] != list(NAMES)
    ):
        raise ValueError("Prepared operator or prediction layout mismatch")
    for group, op in m["operators"].items():
        if op["signature"] != fingerprint([m["protocol"], op["audit"], op["splits"]]):
            raise ValueError(f"Prepared inputs or splits changed for {group}")
    return m


def seal(directory: Path, signature: str):
    files = {p.name: sha256(p) for p in directory.iterdir() if p.is_file() and p.name != "complete.json"}
    dump_json(directory / "complete.json", dict(signature=signature, files=files))


def verify(directory: Path, signature: str):
    seal_info = read_json(directory / "complete.json")
    if seal_info["signature"] != signature or not seal_info["files"]:
        raise ValueError(f"Input signature mismatch: {directory}")
    for name, digest in seal_info["files"].items():
        if sha256(directory / name) != digest:
            raise ValueError(f"Changed artifact: {directory / name}")


def baselines() -> dict:
    base = {"zero": {"core": "zero"}}
    for name, (kp, kv, ti, td) in zip(BASELINES[1:], strength_profiles()):
        base[name] = dict(
            core="pid",
            mode="goal",
            gains=asdict(Gains(kp, kv, 1 / ti, td, None)),
            timing=asdict(Timing(0.0, 0.0, 0)),
            bias=0.0,
        )
    return base


def save_predictions(directory: Path, records: list[Record], test: list[int], settings: dict) -> None:
    arrays, rows, goals = {}, [], []
    for i in test:
        r = records[i]
        prefix = f"trial_{r.trial}"
        predicted = np.empty((len(NAMES), len(r.time), len(SOURCES)))
        swaps = np.empty((len(FORMAL), 2, len(r.time), len(SOURCES)))
        for s, source in enumerate(SOURCES):
            observed = action_shape(r, r.velocity[:, s])
            for j, name in enumerate(NAMES):
                c = settings[source][name]
                v = predict(r, c, s)
                if not np.isfinite(v).all():
                    raise ValueError(f"Nonfinite prediction in {source}/{name}/{i}")
                predicted[j, :, s] = v
                row = dict(
                    group=r.group,
                    trial=r.trial,
                    repeat=r.repeat,
                    goal=r.goal,
                    source=source,
                    model=name,
                    **errors(r.time, r.velocity[:, s], v),
                )
                row.update({f"pred_{k}": x for k, x in action_shape(r, v).items()})
                row.update({f"obs_{k}": x for k, x in observed.items()})
                rows.append(row)
                if name in FORMAL:
                    for z, g in enumerate((0.25, 0.45)):
                        swaps[j, z, :, s] = v if r.goal == g else predict(r, c, s, g)
                    diff = swaps[j, 0, :, s] - swaps[j, 1, :, s]
                    early = r.time <= 5.0
                    first = r.time <= 1.0
                    goals.append(
                        dict(
                            group=r.group,
                            trial=r.trial,
                            repeat=r.repeat,
                            goal=r.goal,
                            source=source,
                            model=name,
                            rms_delta_mps=np.sqrt(np.mean(diff[early] ** 2)),
                            mean_delta_mps=np.mean(diff[early]),
                            first_delta_m=np.sum(diff[first] * np.diff(r.time, prepend=r.init_time)[first]),
                        )
                    )
        arrays.update(
            {
                prefix + "_time": r.time,
                prefix + "_observed": r.velocity,
                prefix + "_pred": predicted,
                prefix + "_swap": swaps,
            }
        )
    np.savez_compressed(directory / "predictions.npz", **arrays)
    pd.DataFrame(rows).to_csv(directory / "scores.csv", index=False)
    pd.DataFrame(goals).to_csv(directory / "goal_swap.csv", index=False)


def fit_split(directory, records, split, banks, signature, full):
    settings = {source: baselines() for source in SOURCES}
    surfaces, complete = {}, {}
    for bank in banks:
        risk, se, beta = inner_search(bank, split["train"], standard_error=full)
        key = f"{bank.core}_{bank.mode}"
        surfaces[key] = risk
        if full:
            complete[key + "_se"] = se
            complete[key + "_coef"] = beta
        for variant in VARIANTS:
            method = f"{bank.core}_{variant}" + ("_blind" if bank.mode == "blind" else "")
            for s, source in enumerate(SOURCES):
                t, p = best_index(risk[:, :, s], bank.timings, variant)
                c = bank.config(t, p, s, beta)
                c.update(timing_index=t, parameter_index=p, inner_rmse=float(risk[t, p, s]))
                settings[source][method] = c
    with publish_directory(directory) as tmp:
        dump_json(tmp / "settings.json", dict(**split, sources=settings))
        np.savez_compressed(tmp / "inner_scores.npz", **surfaces)
        if full:
            np.savez_compressed(tmp / "refits.npz", **complete)
        else:
            save_predictions(tmp, records, split["test"], settings)
        seal(tmp, signature)


def fit_operator(root: Path, group: str) -> None:
    m = manifest_for(root)["operators"][group]
    with lock(root, group):
        records, audit = load_operator(group)
        if fingerprint(audit) != fingerprint(m["audit"]) or splits(records) != m["splits"]:
            raise ValueError(f"Physical data or split membership changed in {group}")
        tasks = {**m["splits"], "full": dict(train=list(range(len(records))), test=[])}
        pending = []
        for name, split in tasks.items():
            directory = root / group / name
            if directory.exists():
                verify(directory, m["signature"])
            else:
                pending.append((name, directory, split))
        if not pending:
            print(f"{group}: all verified", flush=True)
            return
        banks = list(make_banks(records))
        for name, directory, split in pending:
            print(f"Fitting {group}/{name}", flush=True)
            fit_split(directory, records, split, banks, m["signature"], name == "full")
