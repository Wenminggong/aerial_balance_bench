"""Record held-out first episodes with measured control for same-trajectory forecast scoring."""

import argparse
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "human_prediction_impact/results/arj_composite_calibration"
sys.path.insert(0, str(ROOT))
from human_prediction_impact.protocol import Condition, generate_configs, load_protocol
from human_prediction_impact.scripts.run_study import child_environment, invoke
from human_prediction_impact.storage import SpaceBudget, write_json

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--seed", type=int, choices=(1907, 2909), required=True)
seed = parser.parse_args().seed
study = OUT / f"seed{seed}"
study.mkdir(parents=True, exist_ok=True)
limit, reserve = 1024**3, 2 * 1024**3
write_json(study / "budget.json", {"limit_bytes": limit, "reserve_bytes": reserve})
for mode in ("cooperative", "random-walk") if seed == 1907 else ("cooperative",):
    attempt = study / mode
    if (attempt / "rollout.h5").exists():
        continue
    attempt.mkdir(exist_ok=False)
    cfg = load_protocol(human_behavior=mode)
    cfg.update(seed=seed, num_envs=48, episodes=48)
    task = {
        "id": "d18_tau000_n30/measured_velocity",
        "condition": vars(Condition(delay=18)),
        "method": "measured_velocity",
    }
    env, run = generate_configs(cfg, task, study, attempt)
    for name, data in [("environment", env), ("run", run)]:
        (attempt / f"{name}.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    invoke(
        [
            sys.executable,
            str(ROOT / "scripts/acados_nmpc_unified_eval.py"),
            "--config",
            str(attempt / "run.yaml"),
            "--headless",
        ],
        child_environment(),
        attempt / "console.log",
        SpaceBudget(study, limit, reserve),
    )
    if not (attempt / "rollout.h5").exists():
        raise RuntimeError(f"Missing completed recording: {attempt}")
