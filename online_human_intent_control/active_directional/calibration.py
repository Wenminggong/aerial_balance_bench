"""Re-extract the fresh-window protocol and freeze train-only probability models."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, nnls
from scipy.special import expit

from ..config import ROOT, resolve_path, digest, read_yaml
from ..reporting import save_yaml
from .belief import DirectionModel
from .config import GROUPS, derived_seed
from .feedback import FeedbackConfig, FeedbackCollector
from .selection import VisitModel


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8")


def read_events(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def extract_history(cfg, output: Path):
    source = resolve_path(cfg["source_manifest"])
    manifest = json.loads(source.read_text())
    samples, sources = [], []
    # The same related environment ID stays in the same split, across all sources.
    ids = np.random.default_rng(cfg["seed"]).permutation(500)
    training = set(int(i) for i in ids[:350])
    split = {"historical_train_ids": sorted(training), "historical_holdout_ids": sorted(set(range(500)) - training),
             "active": {}}
    for group in GROUPS:
        n = cfg["experiment"]["calibration_envs"]
        order = np.random.default_rng(derived_seed(cfg["seed"], "calibrate", group)).permutation(n)
        k = cfg["experiment"]["calibration_train"]
        split["active"][group] = {"train": sorted(int(i) for i in order[:k]),
                                  "holdout": sorted(int(i) for i in order[k:])}
    write_json(output / "splits.json", split)
    for item in manifest["sources"]:
        if not item["path"].endswith("rollout.npz"):
            continue
        path = Path(item["path"])
        if not path.exists():
            suffix = path.parts[path.parts.index("online_human_intent_control"):]
            path = ROOT.joinpath(*suffix)
        if digest(path) != item["sha256"]:
            raise ValueError(f"Historical source hash changed: {path}")
        sources.append({"path": str(path), "sha256": item["sha256"]})
        group = path.parent.name.split("__")[-1]
        method = path.parent.name.split("__")[0]
        with np.load(path, allow_pickle=False) as archive:
            pb, human = archive["step_pb"], archive["step_human_vel_z"]
            states = np.stack([pb, archive["step_vb"], archive["step_theta"], archive["step_omega"], human], axis=-1)
            active = archive["policy_control_active"].astype(bool)
            target = archive["policy_robot_target"]
            times = archive["policy_time_s"].astype(float)
            episodes = archive["episode_id"]
            valid = archive["sample_valid"].astype(bool) if "sample_valid" in archive else episodes == 0
            status, fallback = archive["acados_nmpc_solver_status"], archive["acados_nmpc_fallback"]
            done = archive["terminated"] | archive["truncated"]
            goals = archive["step_pg"][0]
            initial = archive["observations"][..., 0]
        # Use the archived physical period, never ceil a float32 clock difference.
        dt = float(read_yaml(path.parent / "resolved_config.yaml")["step_dt"])
        collector = FeedbackCollector(pb.shape[1], dt, FeedbackConfig(**cfg["feedback"]))
        started = np.zeros(pb.shape[1], dtype=bool)
        finished = np.zeros(pb.shape[1], dtype=bool)
        starts, positions, queries = (np.zeros(pb.shape[1]) for _ in range(3))
        stable_end = np.full(pb.shape[1], np.nan)
        def record(i, t, reason, result=None):
            completed = reason in ("answered", "no_answer")
            row = {"source": "historical", "source_run": method, "group": group, "env_id": int(i),
                   "split": "train" if i in training else "holdout", "goal": float(goals[i]),
                   "query": float(queries[i]), "start_time": float(starts[i]), "end_time": float(t),
                   "distance": abs(float(queries[i] - positions[i])), "reversal": False,
                   "duration": float(t - starts[i]) if started[i] else 0., "reason": reason,
                   "censored": reason in ("horizon", "not_activated"),
                   "answer": int(result["answer"][i]) if completed else 0,
                   "position": float(result["position"][i]) if completed else None,
                   "human_velocity": float(result["human_velocity"][i]) if completed else None,
                   "stable_end": float(stable_end[i]) if completed else None,
                   "collect_start": float(t - collector.nc * dt) if completed else None}
            samples.append(row)
            finished[i] = True
        for k in range(len(pb)):
            fresh = active[k] & valid[k] & (episodes[k] == 0) & ~started & ~finished
            starts[fresh] = k * dt
            positions[fresh], queries[fresh] = initial[k, fresh], target[k, fresh]
            started[fresh] = True
            at = (k + 1) * dt
            participating = started & ~finished & valid[k] & (episodes[k] == 0)
            result = collector.observe(states[k], queries, (status[k] == 0) & (fallback[k] == 0) & valid[k], participating)
            stable_end[result["stable_ready"]] = at
            for i in np.flatnonzero(result["complete"]):
                record(i, at, "answered" if result["answer"][i] else "no_answer", result)
            for i in np.flatnonzero(participating & ~finished & (at - starts >= 10 - 1e-7)):
                record(i, at, "timeout")
            for i in np.flatnonzero(done[k] & valid[k] & ~finished):
                record(i, at, "terminated" if started[i] else "not_activated")
            if finished.all():
                break
        for i in np.flatnonzero(~finished):
            record(i, len(pb) * dt, "horizon" if started[i] else "not_activated")
        print(f"[prepare] {method}/{group}: {sum(r['reason'] == 'answered' for r in samples if r['group'] == group and r['source_run'] == method)} answered", flush=True)
    write_json(output / "historical_samples.json", samples)
    write_json(output / "historical_sources.json", sources)
    return samples, split


def balanced_weights(rows):
    """Equal sources, groups within source, and episodes within group."""
    sources = set(row["source"] for row in rows)
    groups = {s: {r["group"] for r in rows if r["source"] == s} for s in sources}
    episode_counts = Counter((r["source"], r["group"], r["env_id"]) for r in rows)
    group_counts = Counter((s, g) for s, g, _ in episode_counts)
    return np.array([1 / len(sources) / len(groups[r["source"]]) / group_counts[r["source"], r["group"]]
                     / episode_counts[r["source"], r["group"], r["env_id"]] for r in rows])


def fit_direction(samples):
    rows = [r for r in samples if r["split"] == "train" and r["reason"] == "answered"]
    if len(rows) < 10:
        raise ValueError("Insufficient training answers for direction model")
    weights = balanced_weights(rows)
    goal, position, y = (np.array([r[key] for r in rows]) for key in ("goal", "position", "answer"))
    def loss(v):
        p = DirectionModel(*v).plus(goal, position)
        return float(-np.sum(weights * np.log(np.where(y == 1, p, 1 - p))))
    result = minimize(loss, [.15, .05, 0.], bounds=[(.01, .49), (.002, .35), (-.1, .1)],
                      method="L-BFGS-B", options={"ftol": 1e-12, "maxiter": 1000})
    if not result.success:
        raise RuntimeError(f"Direction fit failed: {result.message}")
    model = DirectionModel(*map(float, result.x))
    return model, {"training_answers": len(rows), "weighted_log_loss": float(result.fun),
                   "optimizer": "L-BFGS-B", "message": str(result.message), "source_weights": "equal source/group/episode"}


def fit_visits(samples, *, historical=False):
    rows = [r for r in samples if r["split"] == "train" and not r["censored"]]
    if not rows:
        raise ValueError("No uncensored training visits")
    y = np.array([r["reason"] == "answered" for r in rows], dtype=float)
    duration = np.array([r["duration"] for r in rows])
    if historical:
        rate = float(np.clip(y.mean(), .01, .99))
        return VisitModel((float(np.log(rate / (1 - rate))), 0., 0.), (float(np.clip(duration.mean(), 1, 10)), 0., 0.))
    x = np.array([[1., r["distance"], float(r["reversal"])] for r in rows])
    weights = balanced_weights(rows)
    def objective(v):
        z = x @ v
        return float(np.sum(weights * (np.logaddexp(0, z) - y * z)) + .001 * np.sum(v[1:] ** 2) / 2)
    result = minimize(objective, np.zeros(3), method="L-BFGS-B", bounds=[(-15, 15), (-100, 100), (-15, 15)],
                      options={"ftol": 1e-12, "maxiter": 1000})
    if not result.success:
        raise RuntimeError(f"Availability fit failed: {result.message}")
    coeff, _ = nnls(x * np.sqrt(weights)[:, None], duration * np.sqrt(weights))
    return VisitModel(tuple(map(float, result.x)), tuple(map(float, coeff)))


def diagnostic_rows(samples, model):
    output = []
    partitions = [("all", lambda r: True)]
    partitions += [("group=" + g, lambda r, g=g: r["group"] == g) for g in GROUPS]
    partitions += [("side=" + side, lambda r, side=side: r["position"] is not None and
                    (r["goal"] >= r["position"]) == (side == "right")) for side in ("left", "right")]
    for lo, hi in ((0, .005), (.005, .01), (.01, .02), (.02, .05), (.05, .1), (.1, .7)):
        partitions.append((f"distance=[{lo},{hi})", lambda r, lo=lo, hi=hi: r["position"] is not None
                           and lo <= abs(r["goal"] - r["position"]) < hi))
    for source in sorted({r["source"] for r in samples}):
        for split in ("train", "holdout"):
            for label, condition in partitions:
                rows = [r for r in samples if r["source"] == source and r["split"] == split and condition(r)]
                answers = [r for r in rows if r["reason"] == "answered"]
                result = {"source": source, "split": split, "partition": label, "visits": len(rows),
                          "answers": len(answers), "answer_rate": len(answers) / len(rows) if rows else None}
                if answers:
                    p = model.plus(np.array([r["goal"] for r in answers]), np.array([r["position"] for r in answers]))
                    y = np.array([r["answer"] == 1 for r in answers])
                    correct = [r["answer"] == np.sign(r["goal"] - r["position"]) for r in answers]
                    result.update(log_loss=float(-np.log(np.where(y, p, 1 - p)).mean()),
                                  brier=float(np.square(p - y).mean()), direction_accuracy=float(np.mean(correct)),
                                  predicted_plus=float(p.mean()), observed_plus=float(y.mean()))
                output.append(result)
    return output


def collect_active_samples(root: Path, splits):
    samples = []
    for group in GROUPS:
        run = root / "calibration" / group
        with np.load(run / "rollout.npz", allow_pickle=False) as archive:
            goals = archive["step_pg"][0]
        for event in read_events(run / "query_events.jsonl"):
            if event["kind"] != "query_end" or event["episode_id"] != 0:
                continue
            i = event["env_id"]
            samples.append({"source": "active", "source_run": group, "group": group, "env_id": i,
                "split": "train" if i in splits["active"][group]["train"] else "holdout", "goal": float(goals[i]),
                **{key: event.get(key) for key in ("query", "distance", "reversal", "duration", "reason", "censored",
                                                 "position", "human_velocity", "stable_end", "collect_start")},
                "answer": event.get("answer", 0), "start_time": event["start_time"], "end_time": event["time"]})
    return samples


def freeze_models(root, cfg, samples, *, initialized=False):
    directory = root / "calibration"
    model, fit = fit_direction(samples)
    visit = fit_visits([r for r in samples if r["source"] == ("historical" if initialized else "active")], historical=initialized)
    name = "initial_model.yaml" if initialized else "frozen_model.yaml"
    value = {"direction": asdict(model), "visit": asdict(visit), "fit": fit, "initialized_only": initialized,
             "temperature": cfg["control"]["temperature"], "feature_order": ["intercept", "distance_m", "reversal"],
             "availability_l2": .001, "duration_bounds_seconds": [1., 10.],
             "splits_sha256": digest(directory / "splits.json"), "config_sha256": digest(root / "config.yaml")}
    save_yaml(value, directory / name)
    write_json(directory / ("initial_diagnostics.json" if initialized else "frozen_diagnostics.json"), diagnostic_rows(samples, model))
    return value
