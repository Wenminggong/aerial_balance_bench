"""Replay archived measurements through one unchanged estimator, without Isaac.

Run from the repository root. Imports, archive IO, warmup, and diagnostics checks
are outside the per-update timing. This is a CPU latency measurement, not an
end-to-end control deadline test. Use a fresh output directory for each run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from refine_offline_human_intent_estimation.data import ObservableStep
from refine_offline_human_intent_estimation.registry import create
from online_human_intent_control.scheduling import TargetScheduleCfg, TargetScheduler
from online_human_intent_control.velocity_weighting import VelocityWeightCfg, VelocityWeightScheduler


def summarize(values: np.ndarray, deadline_ms: float) -> dict:
    values = np.asarray(values)
    return {
        "samples": values.size, "mean_ms": float(values.mean()),
        **{f"p{q}_ms": float(np.percentile(values, q)) for q in (50, 95, 99, 99.9)},
        "max_ms": float(values.max()),
        "deadline_misses": int(np.count_nonzero(values > deadline_ms)),
        "deadline_miss_rate": float(np.mean(values > deadline_ms)),
    }


def replay_group(directory: Path, random_episodes: int, seed: int, warmup: int) -> tuple[dict, dict]:
    config = yaml.safe_load((directory / "resolved_config.yaml").read_text())
    frozen = yaml.safe_load((directory / "frozen_estimator.yaml").read_text())
    dt = float(config["step_dt"])
    spec = frozen["spec"]
    assert frozen["method"] == "bayes_continuous" and frozen["variant"] == "response"
    with np.load(directory / "rollout.npz", allow_pickle=False) as archive:
        archived_estimate = archive["estimate"]
        archived_covariance = archive["posterior_covariance"]
        size = archived_estimate.shape[1]
        # Random samples plus difficult/narrow/broad posterior trajectories.
        special = {
            "minimum_final_variance": int(np.argmin(archived_covariance[-1, :, 0, 0])),
            "maximum_final_variance": int(np.argmax(archived_covariance[-1, :, 0, 0])),
            "maximum_estimate_total_variation": int(np.argmax(np.abs(np.diff(archived_estimate, axis=0)).sum(axis=0))),
        }
        rng = np.random.default_rng(seed)
        remaining = np.setdiff1d(np.arange(size), list(special.values()))
        random_ids = rng.choice(remaining, min(random_episodes, len(remaining)), replace=False)
        ids = list(dict.fromkeys([*map(int, random_ids), *special.values()]))
        fields = archive["observation_fields"].tolist()
        observations = archive["observations"][:, ids].astype(np.float64)
        values = np.stack([
            observations[:, :, fields.index("pb")], observations[:, :, fields.index("vb")],
            observations[:, :, fields.index("theta")], archive["step_pb"][:, ids],
            archive["step_human_vel_z"][:, ids],
        ], axis=-1)
        estimates = archived_estimate[:, ids]
        covariance = archived_covariance[:, ids]
        quantiles = archive["posterior_quantiles"][:, ids]
        weights = archive["policy_velocity_weight_weight"][:, ids]
        assert np.all(archive["sample_valid"][:, ids])
        assert not np.any(archive["terminated"][:, ids])
        assert not np.any(archive["truncated"][:-1, ids])

    active = np.ones(1, dtype=bool)
    samples = [[ObservableStep(*(row[j:j+1] for j in range(5)), active)
                for row in values[:, i]] for i in range(len(ids))]
    start = time.perf_counter_ns()
    estimator = create(frozen["method"], 1, dt, spec)
    constructor_ms = (time.perf_counter_ns() - start) / 1e6
    for sample in samples[0][:warmup]:
        estimator.update(sample)

    shape = (len(ids), len(values))
    records = {key: np.empty(shape) for key in (
        "estimator_ms", "estimator_cpu_ms", "estimator_and_scheduling_ms",
        "panels", "conditional_evaluations", "retried",
    )}
    reset_ms, errors = [], dict(estimate=0., covariance=0., quantiles=0., weight=0.)
    for i, env_id in enumerate(ids):
        start = time.perf_counter_ns()
        estimator.reset()
        reset_ms.append((time.perf_counter_ns() - start) / 1e6)
        target = TargetScheduler(TargetScheduleCfg(**config["experiment"]["control"]), 1, dt)
        weight = VelocityWeightScheduler(VelocityWeightCfg(**config["experiment"]["velocity_weighting"]), 1, dt)
        actual = {key: [] for key in errors}
        for k, sample in enumerate(samples[i]):
            start = time.perf_counter_ns()
            _, mask = target.reference(sample.pb)
            selected = weight.select(mask)
            cpu_start = time.process_time_ns()
            estimate_start = time.perf_counter_ns()
            result = estimator.update(sample)
            estimate_end = time.perf_counter_ns()
            cpu_end = time.process_time_ns()
            target.publish(result.estimate)
            weight.publish(result.diagnostics, target.steps * dt)
            end = time.perf_counter_ns()
            records["estimator_ms"][i, k] = (estimate_end - estimate_start) / 1e6
            records["estimator_cpu_ms"][i, k] = (cpu_end - cpu_start) / 1e6
            records["estimator_and_scheduling_ms"][i, k] = (end - start) / 1e6
            post = estimator.posteriors[0]
            records["panels"][i, k] = len(post.panels)
            records["conditional_evaluations"][i, k] = post.evaluations
            records["retried"][i, k] = post.retried
            actual["estimate"].append(result.estimate[0])
            actual["covariance"].append(result.diagnostics["covariance"][0])
            actual["quantiles"].append(result.diagnostics["quantiles"][0])
            actual["weight"].append(selected[0] if mask[0] else weight.alpha[0])
        for key, expected in (("estimate", estimates[:, i]), ("covariance", covariance[:, i]),
                              ("quantiles", quantiles[:, i]), ("weight", weights[:, i])):
            difference = float(np.max(np.abs(np.asarray(actual[key]) - expected)))
            errors[key] = max(errors[key], difference)
            # Archive weights are float32; posterior diagnostics are float64.
            np.testing.assert_allclose(actual[key], expected, rtol=0, atol=1e-7 if key == "weight" else 1e-9)
        print(f"{directory.parent.name}: env={env_id}, p99={np.percentile(records['estimator_ms'][i, 1:], 99):.3f} ms", flush=True)

    deadline_ms = 1000 * dt
    timed_keys = [key for key in records if key.endswith("ms")]
    summary = {
        "source": str(directory.resolve()), "dt_s": dt, "spec": spec,
        "selected_env_ids": ids, "special_selection": special, "seed": seed,
        "warmup_steps": min(warmup, len(values)), "constructor_ms": constructor_ms,
        "reset_ms": summarize(np.array(reset_ms), deadline_ms),
        "archive_max_absolute_difference": errors,
        "steady_updates": {key: summarize(records[key][:, 1:], deadline_ms) for key in timed_keys},
        "first_observation": {key: summarize(records[key][:, 0], deadline_ms) for key in timed_keys},
        "time_windows": {
            f"{lo}_{hi}s": summarize(records["estimator_ms"][:, max(1, round(lo/dt)):round(hi/dt)], deadline_ms)
            for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 30))
        },
        "quadrature": {
            "max_panels": int(records["panels"].max()),
            "max_conditional_evaluations": int(records["conditional_evaluations"].max()),
            "retried_updates": int(records["retried"][:, 1:].sum()),
        },
        "archived_batch_timing": yaml.safe_load((directory / "summary.yaml").read_text())["timing"],
    }
    records["env_ids"] = np.array(ids)
    return summary, records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--random-episodes", type=int, default=7)
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--warmup", type=int, default=200)
    args = parser.parse_args()
    if args.random_episodes < 0 or args.warmup < 0:
        parser.error("Episode count and warmup must be nonnegative")
    args.output.mkdir(parents=True, exist_ok=False)
    from threadpoolctl import threadpool_info
    summary = {
        "command": sys.argv, "python": sys.version, "executable": sys.executable,
        "platform": platform.platform(), "numpy": np.__version__, "scipy": scipy.__version__,
        "cpu": next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                     if line.startswith("model name")), "unknown"),
        "threadpools": threadpool_info(), "affinity": sorted(os.sched_getaffinity(0)),
        "load_average_at_start": os.getloadavg(),
        "scope": "Single-system synchronous CPU replay, no Isaac, NMPC, IO, GPU copies, or paced scheduling; GC enabled; no CPU pinning",
        "source_sha256": {}, "groups": {},
    }
    for relative in (
        "scripts/benchmark_human_intent_latency.py",
        "refine_offline_human_intent_estimation/methods/estimators.py",
        "refine_offline_human_intent_estimation/methods/bayesian/continuous.py",
        "refine_offline_human_intent_estimation/methods/bayesian/conditional.py",
        "online_human_intent_control/scheduling.py", "online_human_intent_control/velocity_weighting.py",
    ):
        summary["source_sha256"][relative] = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
    for group in ("weak", "middle", "strong"):
        result, records = replay_group(args.source / f"runs/raw__{group}/attempt_001",
                                       args.random_episodes, args.seed, args.warmup)
        summary["groups"][group] = result
        np.savez_compressed(args.output / f"{group}_timings.npz", **records)
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({g: v["steady_updates"] for g, v in summary["groups"].items()}, indent=2))


if __name__ == "__main__":
    main()
