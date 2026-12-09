"""Frozen experiment settings, local artifact publication and theoretical budget."""
from __future__ import annotations

import json
import re
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Iterator


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
GROUPS = ("weak", "middle", "strong")
REAL_GROUPS = ("zero_action", "zero_action_mj")
MODELS = ("gru_fmpe", "transformer_fmpe")
FEATURES = ("pb_before", "vb_before", "theta_before", "pb_after", "human_vel_z_after")
GOAL_MAX = 0.70
DT = 1.0 / 60.0
N_ENVS = 2000
N_STEPS = 1800
SPLIT_SEED = 2026
TRAIN_SEEDS = (2026, 2027, 2028)
BOOTSTRAP_SEED = 2026
SUITE_ID = "sbi_03_ablation_3seed_v1"
SOURCE_RUN = "sbi_03_seed2026"
PRIOR = "uniform_prior"
PRIOR_BOUNDS = (0.10, 0.60)
SPLINE_BINS = 8
SPLINE_BOUND = 4.
MIN_BIN_FRACTION = 1e-3
MIN_DERIVATIVE = 1e-3
EPOCH_MINUTES = {"gru_fmpe": (1.5, 4.), "transformer_fmpe": (2., 6.)}
OTHER_MINUTES = (30, 120)


@dataclass(frozen=True)
class ModelSpec:
    encoder: str
    head: str
    features: tuple[str, ...] = FEATURES

    def metadata(self) -> dict:
        spec = {"encoder": self.encoder, "head": self.head, "features": list(self.features)}
        if self.head == "rqs":
            spec["spline"] = {"bins": SPLINE_BINS, "bound": SPLINE_BOUND,
                              "min_bin_fraction": MIN_BIN_FRACTION, "min_derivative": MIN_DERIVATIVE,
                              "tails": "identity", "hidden_sizes": [128, 128]}
        return spec

    def normalizer(self, full: dict) -> dict:
        indices = [FEATURES.index(name) for name in self.features]
        return {**full, **{key: [full[key][i] for i in indices] for key in ("mean", "std")}}


VARIANTS = {
    "gru_fmpe": ModelSpec("gru", "fmpe"),
    "transformer_fmpe": ModelSpec("transformer", "fmpe"),
    "gru_fmpe_no_vh": ModelSpec("gru", "fmpe", FEATURES[:-1]),
    "transformer_fmpe_no_vh": ModelSpec("transformer", "fmpe", FEATURES[:-1]),
    "gru_rqs": ModelSpec("gru", "rqs"),
    "transformer_rqs": ModelSpec("transformer", "rqs"),
}

# Coefficients applied to paired CRPS values in metres, in every domain and window.
CRPS_CONTRASTS = {
    "velocity_gru": {"gru_fmpe_no_vh": 1, "gru_fmpe": -1},
    "velocity_transformer": {"transformer_fmpe_no_vh": 1, "transformer_fmpe": -1},
    "head_gru": {"gru_rqs": 1, "gru_fmpe": -1},
    "head_transformer": {"transformer_rqs": 1, "transformer_fmpe": -1},
    **{f"encoder_{suffix}": {f"transformer_{suffix}": 1, f"gru_{suffix}": -1}
       for suffix in ("fmpe", "fmpe_no_vh", "rqs")},
    "interaction_velocity": {"transformer_fmpe_no_vh": 1, "transformer_fmpe": -1,
                             "gru_fmpe_no_vh": -1, "gru_fmpe": 1},
    "interaction_head": {"transformer_rqs": 1, "transformer_fmpe": -1, "gru_rqs": -1, "gru_fmpe": 1},
    **{f"skill_{name}": {PRIOR: 1, name: -1} for name in VARIANTS},
}


@dataclass(frozen=True)
class Protocol:
    # This archived field denotes the training seed. Split and bootstrap use their own constants.
    seed: int = 2026
    batch_size: int = 32
    learning_rate: float = 0.001
    weight_decay: float = 0.01
    epochs: int = 100
    patience: int = 10
    sigma_min: float = 0.001
    validation_interval_s: float = 1.0
    validation_particles: int = 64
    score_interval_s: float = 0.2
    score_particles: int = 128
    heun_steps: int = 16
    bootstrap_draws: int = 2000


@dataclass(frozen=True)
class MedianMAEProtocol(Protocol):
    epochs: int = 150
    control_epochs: int = 100
    selection_metric: str = "validation_macro_median_mae_m"


def run_directory(run_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise ValueError("run-id must be a single directory name beginning with a letter or digit")
    return ROOT / "results" / run_id


def dump_json(path: Path, data: object) -> None:
    write_text(path, json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_text(path: Path, content: str) -> None:
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as stream:
        stream.write(content)
    Path(stream.name).replace(path)


@contextmanager
def publish_directory(target: Path) -> Iterator[Path]:
    """Publish a complete stage in one rename. Never replace a previous completed stage."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(f"{target} already exists")
    with TemporaryDirectory(dir=target.parent, prefix=f".{target.name}-") as tmp:
        staging = Path(tmp)
        yield staging
        staging.rename(target)


def budget(epochs: list[int]) -> list[dict]:
    if not epochs or any(e < 1 or e > Protocol.epochs for e in epochs):
        raise ValueError(f"Choose epoch counts between 1 and {Protocol.epochs}")
    updates_per_epoch = len(GROUPS) * (8 * N_ENVS // 10) // Protocol.batch_size
    low, high = map(sum, zip(*(EPOCH_MINUTES[name] for name in MODELS)))
    return [{"epochs_per_model": e, "updates_per_model": updates_per_epoch * e,
             "training_validation_minutes": [low * e, high * e],
             "total_minutes": [low * e + OTHER_MINUTES[0], high * e + OTHER_MINUTES[1]]} for e in epochs]
