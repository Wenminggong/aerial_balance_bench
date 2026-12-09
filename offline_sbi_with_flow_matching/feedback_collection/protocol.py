"""Generate the frozen joint-parameter and independent scenario manifests."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import qmc
import yaml

from offline_sbi_with_flow_matching.protocol import dump_json, publish_directory
from refine_offline_human_intent_estimation.data.core import sha256

PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT.parent
ARCHIVE = REPO / "logs/human_behavior/middle_cooperative_human_random_target_03"
FIT = REPO / "offline_sbi_with_flow_matching/results/human_model_by_operator_v1/analysis"
ROOT = PROJECT / "results/feedback_startup_24k_v1_seed2026"
SEED = 2026
N = 2000
STEPS = 1800
DT = 1 / 60
GROUPS = tuple(f"G{i:02d}" for i in range(1, 13))
PARAMS = ["kp", "kv", "ktheta", "bias", "delay_frames", "tau_s", "startup_s"]
BANDS = [(0., 0.), (0., .001), (.001, .004), (.004, .012), (.012, .020)]
SPLITS = ("train", "validation", "test")
OBS = ["pb", "vb", "ab", "theta", "omega", "alpha", "drz", "vrz", "arz", "pg", "a_prev"]


def rng_for(group: int, stream: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([SEED, group, stream]))


def sim_seeds(group: int) -> tuple[int, int]:
    return tuple(int(rng_for(group, i).integers(1, 2**31 - 3)) for i in (4, 5))


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, float_precision="round_trip")


def npz_schema(path: Path) -> dict:
    """Read only .npy headers, without allocating the rollout arrays."""
    schema = {}
    with ZipFile(path) as archive:
        for name in archive.namelist():
            with archive.open(name) as f:
                version = np.lib.format.read_magic(f)
                reader = {(1, 0): np.lib.format.read_array_header_1_0,
                          (2, 0): np.lib.format.read_array_header_2_0}[version]
                shape, _, dtype = reader(f)
            schema[name.removesuffix(".npy")] = {"shape": list(shape), "dtype": dtype.str}
    return schema


def fitted_rows(group: int) -> pd.DataFrame:
    rng = rng_for(group, 1)
    person = ("zero_action", "zero_action_mj")[group - 1]

    def selected(filename):
        frame = read_csv(FIT / filename)
        return frame[(frame.group == person) & (frame.source == "logged")
                     & (frame.model == "feedback_startup")]

    bank = selected("near_optimal_parameters.csv.gz").drop_duplicates(PARAMS).sort_values("kp")
    rep = selected("personal_refits.csv")
    if len(bank) != (184, 519)[group - 1] or len(rep) != 1:
        raise ValueError(f"Unexpected fit archive for {person}")
    matches = bank.index[(bank[PARAMS] == rep[PARAMS].iloc[0]).all(axis=1)]
    if len(matches) != 1:
        raise ValueError(f"Missing representative for {person}")
    rep_id = matches[0]
    # Block on kp to give each partition coverage of the fitted range.
    partitions = {s: [] for s in SPLITS}
    for start in range(0, len(bank), 10):
        ids = rng.permutation(bank.index[start:start + 10])
        if len(ids) >= 3:
            partitions["validation"].append(ids[0])
            partitions["test"].append(ids[1])
            ids = ids[2:]
        partitions["train"].extend(ids)
    for s in ("validation", "test"):
        if rep_id in partitions[s]:
            i = partitions[s].index(rep_id)
            j = min(range(len(partitions["train"])),
                    key=lambda k: abs(bank.loc[partitions["train"][k], "kp"] - bank.loc[rep_id, "kp"]))
            partitions[s][i], partitions["train"][j] = partitions["train"][j], rep_id
    chunks = []
    for split, count in zip(SPLITS, (800, 100, 100)):
        ids = partitions[split]
        choices = np.concatenate([rng.permutation(ids) for _ in range((count + len(ids)-1)//len(ids))])[:count]
        part = bank.loc[choices, PARAMS].copy()
        part["source_row"] = choices
        part["representative"] = choices == rep_id
        part["base_id"] = [f"G{group:02d}-fit-{i}" for i in choices]
        part["split"] = split
        chunks.append(part)
    return pd.concat(chunks, ignore_index=True)


def expanded_rows(group: int) -> pd.DataFrame:
    rng = rng_for(group, 1)
    band = (group - 3) // 2
    copies = 1 if band == 0 else 2
    n = N // copies
    u = qmc.LatinHypercube(d=6, seed=rng).random(n)
    # Stratify within each nonempty interval, including the small near-zero interval.
    def segments(specs):
        return rng.permutation(np.concatenate([
            high - (high-low) * (rng.permutation(count) + rng.random(count)) / count
            for count, low, high in specs]))
    if group % 2:
        kp = segments([(200//copies, -.035, 0.), (200//copies, 0., 0.), (1600//copies, 0., .06)])
    else:
        kp = segments([(1000//copies, .06, .22), (1000//copies, .22, .35)])
    lo, hi = BANDS[band]
    if band == 1:
        bias = segments([(500, 0., .0001), (500, .0001, .001)])
    else:
        bias = hi - (hi-lo) * u[:, 5]
    timing = rng.permutation(np.repeat(np.arange(4), np.array([200, 200, 200, 1400])//copies))
    delay = np.where(np.isin(timing, [1, 3]), 1 + (48*u[:, 2]).astype(int), 0)
    tau = np.where(np.isin(timing, [2, 3]), 1.2*(1-u[:, 3]), 0.)
    startup = 4*(1-u[:, 4])
    for i in range(4):
        chosen = rng.choice(np.flatnonzero(timing == i), 50//copies, replace=False)
        startup[chosen] = 0.
    split = rng.permutation(np.repeat(SPLITS, np.array([1600, 200, 200])//copies))
    return pd.DataFrame(dict(kp=kp, kv=u[:, 0], ktheta=-2.4*u[:, 1], bias=bias,
                             delay_frames=delay, tau_s=tau, startup_s=startup,
                             source_row=-1, representative=False, split=split,
                             base_id=[f"G{group:02d}-base-{i:04d}" for i in range(n)]))


def generate_group(group: int) -> pd.DataFrame:
    base = fitted_rows(group) if group <= 2 else expanded_rows(group)
    base["direction"] = "original" if group <= 2 else "zero" if group <= 4 else "positive"
    base["pair_id"] = [f"G{group:02d}-draw-{i:04d}" for i in range(len(base))]
    if len(base) == N//2:
        mirror = base.assign(bias=-base.bias,
                             direction="mirror" if group <= 2 else "negative")
        base = pd.concat([base, mirror], ignore_index=True)
    rows = base.iloc[rng_for(group, 6).permutation(N)].reset_index(drop=True)
    rows["group"] = f"G{group:02d}"
    rows["env_id"] = np.arange(N)
    rows["uid"] = [f"G{group:02d}-{i:04d}" for i in range(N)]
    rows["goal_m"] = rng_for(group, 2).uniform(.1, .6, N).astype("float32").astype("float64")
    rows["initial_pb_m"] = rng_for(group, 3).uniform(.05, .65, N).astype("float32").astype("float64")
    rows["delay_frames"] = rows.delay_frames.astype(int)
    return rows


def signature(data: dict) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_prepared(root: Path):
    folder = root / "prepared"
    m = json.loads((folder / "manifest.json").read_text())
    if signature({k: v for k, v in m.items() if k != "signature"}) != m["signature"]:
        raise ValueError("Manifest signature mismatch")
    if sha256(folder / "episodes.csv") != m["episodes_sha256"]:
        raise ValueError("Episode table differs from the frozen manifest")
    return m, read_csv(folder / "episodes.csv")


def prepare(root: Path):
    files = [ARCHIVE / "resolved_config.yaml", FIT / "personal_refits.csv", FIT / "near_optimal_parameters.csv.gz"]
    sources = {str(p.relative_to(REPO)): sha256(p) for p in files}
    receipt = json.loads((FIT / "complete.json").read_text())["files"]
    if any(receipt[p.name] != sources[str(p.relative_to(REPO))] for p in files if p.parent == FIT):
        raise ValueError("Source fit table fingerprint mismatch")
    schema = npz_schema(ARCHIVE / "rollout.npz")
    if len(schema) != 149 or schema["observations"]["shape"] != [STEPS, N, 11]:
        raise ValueError("Unexpected _03 rollout schema")
    if (root / "prepared").exists():
        m, _ = read_prepared(root)
        if m["sources"] != sources or m["schema"] != schema:
            raise ValueError("Frozen source mismatch")
        return
    with publish_directory(root / "prepared") as out:
        rows = pd.concat([generate_group(i) for i in range(1, 13)], ignore_index=True)
        rows.to_csv(out / "episodes.csv", index=False)
        m = dict(version=1, seed=SEED, n=N, steps=STEPS, dt=DT, sources=sources, schema=schema,
                 config=yaml.safe_load(files[0].read_text()), episodes_sha256=sha256(out / "episodes.csv"),
                 streams={"parameters": 1, "goal": 2, "initial_ball": 3, "plant": 4, "drone": 5, "slots": 6},
                 units=dict(kp="1/s", kv="1", ktheta="m/s/rad", bias="m/s", delay_frames="60 Hz frames",
                            tau_s="s", startup_s="s", goal_m="m", initial_pb_m="m"))
        dump_json(out / "manifest.json", {**m, "signature": signature(m)})
