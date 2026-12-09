"""Prepare the formal, preassigned feedback_startup episodes for posterior estimation."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from refine_offline_human_intent_estimation.data.core import load_dataset, sha256
from ..datasets import Prepared, Trial, _fingerprint, train_scaler
from ..feedback_collection.archive import verified
from ..feedback_collection.protocol import GROUPS, ROOT as COLLECTION, SPLITS, read_csv, read_prepared
from ..protocol import (DT, FEATURES, GOAL_MAX, MODELS, N_ENVS, N_STEPS, PRIOR_BOUNDS, MedianMAEProtocol,
                        Protocol, SPLIT_SEED, TRAIN_SEEDS, dump_json, publish_directory, run_directory)

RUN_ID = "feedback_startup_fmpe_3seed_v1"
MAE_RUN_ID = "feedback_startup_fmpe_mae150_3seed_v2"
BASELINE_SHA = "1d7cc3586c358ed3baffe7711a42dca53d3ea68d7e1562b3fd9777da25f71d3b"


def experiment(fingerprint: str) -> dict:
    return {"profile": "feedback_startup_fmpe_v1", "fingerprint": fingerprint,
            "collection": COLLECTION.name, "models": list(MODELS), "seeds": list(TRAIN_SEEDS),
            "training_protocols": [asdict(Protocol(seed=s)) for s in TRAIN_SEEDS],
            "checkpoint_selection": "minimum simulated validation CRPS, equal group weights",
            "architecture_selection": "minimum equally weighted real-group regular-grid full MAE",
            "ties": ["mean best validation macro CRPS across seeds", "gru_fmpe"],
            "baseline_pointwise_sha256": BASELINE_SHA}


def mae_experiment(audit: dict) -> dict:
    return {**experiment(audit["fingerprint"]), "profile": "mae150", "prepared_source": RUN_ID,
            "source_experiment_sha256": sha256(run_directory(RUN_ID) / "experiment.json"),
            "training_protocols": [asdict(MedianMAEProtocol(seed=s)) for s in TRAIN_SEEDS],
            "checkpoint_selection": "minimum simulated validation macro median MAE; earliest strict minimum",
            "protocols": {"A": "archived CRPS/100", "B": "MAE/100", "C": "MAE/150"}}


def index_episodes(planned: pd.DataFrame, observed: pd.DataFrame) -> pd.DataFrame:
    """Validate assignments before applying the physical completion filter."""
    assignment = ["uid", "group", "env_id", "base_id", "pair_id", "split", "goal_m", "initial_pb_m"]
    identity = ["uid", "group", "env_id"]
    for table in (planned, observed):
        if table.uid.duplicated().any() or table.duplicated(["group", "env_id"]).any():
            raise ValueError("Duplicate formal episode identity")
    a, b = (t.sort_values(identity).reset_index(drop=True) for t in (planned, observed))
    pd.testing.assert_frame_equal(a[assignment], b[assignment], check_exact=True)
    for key in ("pair_id", "base_id"):
        if a.groupby(key).split.nunique().ne(1).any():
            raise ValueError(f"{key} crosses preassigned partitions")
    if (b[assignment].isna().any().any() or not b.split.isin(SPLITS).all()
            or b.episode_id.ne(0).any() or b.start_step.ne(0).any()
            or b.stop_step_exclusive.ne(b.length_steps).any()
            or not b.length_steps.between(1, N_STEPS).all()
            or any(b[k].dtype != bool for k in ("terminated", "truncated"))):
        raise ValueError("Invalid formal episode boundary or split")
    endings = np.where(b.terminated, "terminated", np.where(b.truncated, "timeout", "unfinished"))
    if not np.array_equal(endings, b.ending):
        raise ValueError("Physical terminal flags disagree with the indexed ending")
    np.testing.assert_allclose(b.goal_m, b.actual_goal_m, atol=1e-7, rtol=0)
    if not b.goal_m.between(*PRIOR_BOUNDS).all():
        raise ValueError("Acquisition goal outside the specified support")
    kept = (~b.terminated & b.truncated & b.ending.eq("timeout") & b.length_steps.eq(N_STEPS))
    fields = [*assignment, "actual_initial_pb_m", "episode_id", "start_step", "stop_step_exclusive",
              "length_steps", "terminated", "truncated", "ending"]
    index = b[fields].assign(included=kept, cache_row=-1)
    index.loc[kept, "cache_row"] = np.arange(kept.sum())
    return index


def _cache_group(group: str, rows: pd.DataFrame, cache: np.ndarray, receipt: dict) -> int:
    episodes, raw = load_dataset(COLLECTION / group)
    if (raw["num_envs"] != N_ENVS or not np.isclose(raw["step_dt"], DT, rtol=0, atol=1e-9)
            or any(receipt["files"].get(k) != v for k, v in raw["files"].items())):
        raise ValueError(f"{group}: raw data or sampling period disagrees with receipt")
    formal = [e for e in episodes if e.episode_id == 0]
    rows = rows.sort_values("env_id")
    np.testing.assert_array_equal(rows.env_id, np.arange(N_ENVS))
    np.testing.assert_array_equal([e.env_id for e in formal], rows.env_id)
    for e, row in zip(formal, rows.itertuples()):
        if (e.values.shape != (row.length_steps, len(FEATURES)) or e.ending != row.ending
                or e.goal != np.float32(row.goal_m) or abs(e.values[0, 0] - row.actual_initial_pb_m) > 1e-6):
            raise ValueError(f"{row.uid}: recorded formal first episode disagrees with index")
        if row.included:
            cache[row.cache_row] = e.values
    return len(episodes)


def prepare(run: Path, profile: str = "original") -> dict:
    if run.exists():
        data = FeedbackPrepared.open(run)
        if data.profile != profile:
            raise ValueError("The requested profile differs from the existing experiment")
        return data.audit
    if profile == "mae150":
        data = FeedbackPrepared.open(run_directory(RUN_ID))
        with publish_directory(run) as work:
            dump_json(work / "experiment.json", mae_experiment(data.audit))
        return data.audit
    if profile != "original":
        raise ValueError(f"Unknown experiment profile {profile}")
    manifest, planned = read_prepared(COLLECTION)
    audit_path = COLLECTION / "audit.json"
    acquisition = json.loads(audit_path.read_text())
    source_files = {k: sha256(COLLECTION / k) for k in
                    ("audit.json", "prepared/manifest.json", "prepared/episodes.csv", "episodes.csv")}
    if (manifest["signature"] != acquisition["signature"] or manifest["seed"] != SPLIT_SEED
            or acquisition["groups"] != list(GROUPS) or acquisition["formal_count"] != len(planned)
            or source_files["episodes.csv"] != acquisition["files"]["episodes.csv"]):
        raise ValueError("Acquisition receipts and formal episode index disagree")
    rows = index_episodes(planned, read_csv(COLLECTION / "episodes.csv"))
    sizes = rows.groupby(["group", "split"]).size().unstack()
    if tuple(sizes.index) != GROUPS or sizes[list(SPLITS)].to_numpy().tolist() != [[1600, 200, 200]] * len(GROUPS):
        raise ValueError("Expected 1,600/200/200 preassigned episodes per acquisition group")
    counts = rows.groupby(["group", "split"]).included.agg(assigned="size", included="sum")
    counts["excluded"] = counts.assigned - counts.included
    retained = rows[rows.included]
    ids = {part: retained.loc[retained.split == part, "cache_row"].tolist() for part in SPLITS}
    with publish_directory(run) as work:
        path = work / "prepared"
        path.mkdir()
        shape = (len(retained), N_STEPS, len(FEATURES))
        features = np.lib.format.open_memmap(path / "features.npy", mode="w+", dtype="float32", shape=shape)
        native_segments = {}
        for group in GROUPS:
            folder = COLLECTION / group
            receipt_sha = sha256(folder / "complete.json")
            if receipt_sha != acquisition["group_receipts"][group]:
                raise ValueError(f"{group}: collection receipt changed")
            receipt = verified(folder, manifest)
            source_files[f"{group}/complete.json"] = receipt_sha
            source_files.update({f"{group}/{k}": v for k, v in receipt["files"].items()})
            native_segments[group] = _cache_group(group, rows[rows.group == group], features, receipt)
            print(f"Prepared {group}: {int(counts.loc[group, 'included'].sum())} complete episodes", flush=True)
        features.flush()
        normalizer = train_scaler(features[None], ids["train"])
        del features
        rows.to_csv(path / "episodes.csv", index=False)
        counts.to_csv(path / "group_splits.csv")
        totals = counts.groupby("split").sum().to_dict("index")
        audit = {"profile": "feedback_startup_fmpe_v1", "features": list(FEATURES), "groups": list(GROUPS),
                 "shape": list(shape), "goal_bounds_m": [0., GOAL_MAX], "goal_prior_m": list(PRIOR_BOUNDS),
                 "dt": DT, "split_seed": SPLIT_SEED, "partitions": totals, "normalizer": normalizer,
                 "native_segments": native_segments, "collection_signature": manifest["signature"],
                 "source_sha256": source_files, "cache_sha256": {k: sha256(path / k) for k in
                 ("features.npy", "episodes.csv", "group_splits.csv")}}
        audit["fingerprint"] = _fingerprint(audit)
        dump_json(path / "audit.json", audit)
        dump_json(work / "experiment.json", experiment(audit["fingerprint"]))
    return audit


@dataclass
class FeedbackPrepared(Prepared):
    rows: pd.DataFrame
    profile: str = "original"
    groups = GROUPS

    def protocol(self, seed: int) -> Protocol:
        return MedianMAEProtocol(seed=seed) if self.profile == "mae150" else Protocol(seed=seed)

    @property
    def paired_env_count(self) -> None:
        return None

    @classmethod
    def open(cls, run: Path) -> FeedbackPrepared:
        manifest = json.loads((run / "experiment.json").read_text())
        if manifest["profile"] == "mae150":
            source = run_directory(RUN_ID)
            if source == run:
                raise ValueError("The original data snapshot is required for the MAE profile")
            data = cls.open(source)
            if manifest != mae_experiment(data.audit):
                raise ValueError("MAE protocol or data fingerprint mismatch")
            data.profile = "mae150"
            return data
        path = run / "prepared"
        audit = json.loads((path / "audit.json").read_text())
        if (audit.get("profile") != "feedback_startup_fmpe_v1" or audit["fingerprint"] != _fingerprint(audit)
                or manifest != experiment(audit["fingerprint"])):
            raise ValueError("Run does not match the frozen feedback_startup FMPE experiment")
        for folder, field in ((path, "cache_sha256"), (COLLECTION, "source_sha256")):
            for name, digest in audit[field].items():
                if sha256(folder / name) != digest:
                    raise ValueError(f"Changed input: {folder / name}")
        rows = read_csv(path / "episodes.csv").query("included").sort_values("cache_row").reset_index(drop=True)
        np.testing.assert_array_equal(rows.cache_row, np.arange(len(rows)))
        features = np.load(path / "features.npy", mmap_mode="r", allow_pickle=False)
        if features.shape != (len(rows), N_STEPS, len(FEATURES)) or features.dtype != np.float32:
            raise ValueError("Invalid cached feature shape or precision")
        ids = {part: rows.loc[rows.split == part, "cache_row"].tolist() for part in SPLITS}
        return cls(features, rows.goal_m.to_numpy(dtype=np.float32), ids, audit, rows)

    def read_batch(self, keys: np.ndarray, stop: int) -> tuple[np.ndarray, np.ndarray]:
        return self.features[keys, :stop], self.goals[keys]

    def trials(self, part: str) -> list[Trial]:
        times = (np.arange(self.features.shape[1]) + 1) * DT
        return [Trial("simulation", r.group, r.env_id, self.features[r.cache_row], times, float(self.goals[r.cache_row]))
                for r in self.rows.iloc[self.ids[part]].itertuples()]
