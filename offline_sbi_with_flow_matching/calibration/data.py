"""Frozen data identities, real splits and conditional simulator donor sampling."""

from __future__ import annotations

import errno
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from refine_offline_human_intent_estimation.data.core import sha256
from refine_offline_human_intent_estimation.data.splits import stratified_folds
from ..datasets import Prepared, Trial, real_trials
from ..models import PosteriorModel
from ..protocol import (
    DT,
    GROUPS,
    REAL_GROUPS,
    REPO,
    ROOT,
    SUITE_ID,
    TRAIN_SEEDS,
    Protocol,
    dump_json,
    publish_directory,
)
from ..suite import stage_lock
from ..training import load_frozen


SUITE = ROOT / "results" / SUITE_ID
BAYES = REPO / "refine_offline_human_intent_estimation/results/real/formal_001"
SCREEN = ("affine", "g_only", "x_raw", "x_latent", "joint_raw", "joint_latent")
REPLICATE = ("g_only", "joint_raw", "joint_latent")
PHASES = {"screen": ((2026,), SCREEN), "replicate": ((2027, 2028), REPLICATE)}


@dataclass(frozen=True)
class Settings:
    score_interval: float = 0.2
    candidates: tuple[int, ...] = (100, 300, 600)
    batch_size: int = 12
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    noise: float = 0.1
    draws: int = 8
    particles: int = 128
    base_steps: int = 16
    correction_steps: int = 8
    random_seed: int = 2026
    donor_radius: float = 0.010
    goal_bandwidth: float = 0.005
    start_bandwidth: float = 0.10
    affine_ridge: float = 0.01


CFG = Settings()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def key(t: Trial) -> tuple[str, int]:
    return t.group, t.trial_id


def split_keys(split: dict, part: str) -> list[tuple[str, int]]:
    return [(group, i) for group in REAL_GROUPS for i in split["groups"][group][part]]


def bayes_file(group: str, i: int) -> Path:
    return BAYES / "methods/bayes_continuous/response" / group / "predictions" / f"{i:04d}_0.npz"


def donors(data: Prepared, goal: float, p0: float) -> dict:
    ids = np.asarray(data.ids["train"])
    delta = data.goals[ids].astype(float) - goal
    ids = ids[np.abs(delta) <= CFG.donor_radius]
    if not len(ids):
        raise ValueError(f"No training donor within {CFG.donor_radius} m of {goal}")
    dg = data.goals[ids].astype(float) - goal
    dp = data.features[0, ids, 0, 0].astype(float) - p0
    logw = -0.5 * ((dg / CFG.goal_bandwidth) ** 2 + (dp / CFG.start_bandwidth) ** 2)
    weights = np.exp(logw - logw.max())
    weights /= weights.sum()
    return {
        "ids": ids.tolist(),
        "probabilities": weights.tolist(),
        "n_ids": len(ids),
        "effective_ids": float(1 / np.sum(weights**2)),
        "closest_p0_m": float(np.abs(dp).min()),
        "weighted_abs_p0_gap_m": float(weights @ np.abs(dp)),
        "max_goal_gap_m": float(np.abs(dg).max()),
        "outside_initial_range": not 0.05 <= p0 <= 0.65,
    }


@dataclass
class Experiment:
    root: Path
    data: Prepared
    real: dict
    manifest: dict

    @classmethod
    def open(cls, root: Path, *, initialize: bool = False) -> Experiment:
        suite = read(SUITE / "suite_manifest.json")
        source = SUITE.parent / suite["source_run"]
        prepared = Prepared.open(source)
        trials, audit = real_trials()
        real = {key(t): t for t in trials}
        if (
            prepared.audit["fingerprint"] != suite["fingerprint"]
            or audit != read(BAYES / "data_audit.json")
            or audit != read(source / "evaluation/manifest.json")["real_sources"]
        ):
            raise ValueError("Simulation or real data do not match the source experiment")
        cells = [c for c in read(SUITE / "evaluation/manifest.json")["cells"] if c["model"] == "gru_fmpe"]
        weights = {}
        for c in cells:
            seed = c["seed"]
            folder = source if seed == 2026 else SUITE / "seeds" / str(seed)
            ckpt = folder / "models/gru_fmpe/best.pt"
            pred = (SUITE / c["path"]).resolve()
            if sha256(ckpt) != c["checkpoint_sha256"] or sha256(pred) != c["predictions_sha256"]:
                raise ValueError(f"Frozen source changed for {seed}")
            weights[str(seed)] = {
                "path": str(ckpt.relative_to(REPO)),
                "sha256": c["checkpoint_sha256"],
                "predictions": str(pred.relative_to(REPO)),
                "predictions_sha256": c["predictions_sha256"],
            }
        if sorted(map(int, weights)) != list(TRAIN_SEEDS) or len(cells) != len(weights):
            raise ValueError("Incomplete frozen backbones")
        splits = read(BAYES / "splits.json")
        tests = []
        pools = {}
        for split in splits:
            train, test = split_keys(split, "train"), split_keys(split, "test")
            if set(train) & set(test) or len(train) != 14 or len(test) != 7 or set(train + test) != set(real):
                raise ValueError("Invalid real outer fold")
            tests.extend(test)
            labeled = {
                g: [SimpleNamespace(env_id=i, goal=real[g, i].goal) for group, i in train if group == g]
                for g in REAL_GROUPS
            }
            split["inner"] = stratified_folds(labeled, 2, 2028)
            pools[str(split["fold"])] = {
                f"{g}/{i}": donors(prepared, real[g, i].goal, float(real[g, i].values[0, 0]))
                for g, i in train
            }
        if sorted(tests) != sorted(real):
            raise ValueError("Outer holdouts must partition all real trials exactly once")
        manifest = {
            "schema": 1,
            "settings": json.loads(json.dumps(asdict(CFG))),
            "suite_sha256": sha256(SUITE / "suite_manifest.json"),
            "fingerprint": suite["fingerprint"],
            "weights": weights,
            "splits": splits,
            "real_audit_sha256": sha256(BAYES / "data_audit.json"),
            "donors": pools,
            "bayes_sha256": {f"{g}/{i}": sha256(bayes_file(g, i)) for g, i in real},
        }
        path = root / "manifest.json"
        if initialize and not path.exists():
            try:
                with publish_directory(root) as work:
                    dump_json(work / path.name, manifest)
            except OSError as exc:
                if (
                    not (isinstance(exc, FileExistsError) or exc.errno == errno.ENOTEMPTY)
                    or not path.is_file()
                ):
                    raise
        if not path.exists() or read(path) != manifest:
            raise ValueError(
                "Missing or changed calibration manifest. Initialize a distinct run for changed inputs."
            )
        return cls(root, prepared, real, manifest)

    def base(self, seed: int, device: torch.device) -> PosteriorModel:
        path = REPO / self.manifest["weights"][str(seed)]["path"]
        return load_frozen(path, "gru_fmpe", self.data, device, Protocol(seed=seed)).requires_grad_(False)

    def folder(self, seed: int, method: str, fold: int) -> Path:
        return self.root / str(seed) / method / f"fold_{fold}"


@torch.no_grad()
def projection_bank(exp: Experiment, seed: int, base: PosteriorModel) -> dict:
    """PCA uses only simulation training readouts. Donor native frames are retained in four dimensions."""
    folder = exp.root / str(seed) / "projection"
    device = base.input_mean.device
    with stage_lock(exp.root, f"projection_{seed}"):
        if not folder.exists():
            ids = np.asarray(exp.data.ids["train"])
            step = round(CFG.score_interval / DT)
            total = np.zeros(64)
            gram = np.zeros((64, 64))
            count = 0
            for group in exp.data.features:
                for batch in np.array_split(ids, max(1, (len(ids) + 63) // 64)):
                    h = base.encode(torch.as_tensor(group[batch], device=device))[:, step - 1 :: step]
                    samples = h.reshape(-1, 64).cpu().numpy().astype(np.float64)
                    total += samples.sum(0)
                    gram += samples.T @ samples
                    count += len(samples)
            mean = total / count
            eigenvalues, basis = np.linalg.eigh(gram / count - np.outer(mean, mean))
            basis = basis[:, -4:][:, ::-1].copy()
            basis *= np.sign(basis[np.abs(basis).argmax(0), np.arange(4)])
            scale = np.sqrt(np.maximum(eigenvalues[-4:][::-1], 1e-10)).copy()
            ids_used = sorted(
                {i for fold in exp.manifest["donors"].values() for d in fold.values() for i in d["ids"]}
            )
            arrays = {
                k: torch.as_tensor(v, device=device, dtype=torch.float32)
                for k, v in (("mean", mean), ("basis", basis), ("scale", scale))
            }
            with publish_directory(folder) as work:
                bank = np.lib.format.open_memmap(
                    work / "donors.npy",
                    mode="w+",
                    dtype=np.float32,
                    shape=(len(GROUPS), len(ids_used), exp.data.features.shape[2], 4),
                )
                for j, group in enumerate(exp.data.features):
                    for start in range(0, len(ids_used), 32):
                        h = base.encode(torch.as_tensor(group[ids_used[start : start + 32]], device=device))
                        bank[j, start : start + len(h)] = (
                            ((h - arrays["mean"]) @ arrays["basis"] / arrays["scale"]).cpu().numpy()
                        )
                del bank
                np.savez(work / "pca.npz", ids=ids_used, mean=mean, basis=basis, scale=scale, count=count)
                dump_json(work / "hashes.json", {n: sha256(work / n) for n in ("pca.npz", "donors.npy")})
    if any(sha256(folder / n) != h for n, h in read(folder / "hashes.json").items()):
        raise ValueError("Projection cache checksum mismatch")
    with np.load(folder / "pca.npz") as pca:
        out = {
            k: torch.as_tensor(pca[k], dtype=torch.float32, device=device) for k in ("mean", "basis", "scale")
        }
        out["id_index"] = {int(i): j for j, i in enumerate(pca["ids"])}
    out["donors"] = np.load(folder / "donors.npy", mmap_mode="r")
    return out
