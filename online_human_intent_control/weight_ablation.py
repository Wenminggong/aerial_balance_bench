"""Run the reactive fixed-goal and hidden-goal-switch weight ablations."""
from __future__ import annotations

import argparse
import fcntl
import json
from itertools import product
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from .config import ROOT, load_experiment, read_yaml
from .reactive_suite import GROUPS, RESULTS, checkpoint
from .reporting import save_yaml
from .velocity_audit import audit_velocity_archive, file_digest
from .velocity_suite import source_manifest

PROTOCOL = ROOT / "online_human_intent_control/configs/reactive_weight_ablation_100.yaml"
DEFAULT_OUTPUT = RESULTS / "reactive_weight_ablation_100_20261202_001"


def scenarios(protocol):
    weights = [f"fixed_{w:.2f}" for w in protocol["fixed_weights"]] + ["time", "raw"]
    yield ("smoke", "switch", "weak", "raw")
    for group, task, weight in product(GROUPS, ("fixed", "switch"), weights):
        yield ("runs", task, group, weight)


def configuration(protocol, row, output, attempt):
    stage, task, group, weight = row
    template = ROOT / protocol["template"]
    cfg = read_yaml(template)
    smoke = stage == "smoke"
    count = 2 if smoke else protocol["episodes"]
    cfg.update(seed=202699 if smoke else protocol["seed"], human_group=group)
    cfg["env_overrides"]["env"].update(num_envs=count, episode_length_s=protocol[task + "_seconds"])
    cfg["runner"].update(target_episodes=count, estimator_workers=1 if smoke else 8)
    cfg["policy_overrides"]["human_motion"]["enabled"] = False
    if protocol.get("estimator") == "bayes_changepoint":
        cfg["estimator"].update(method="bayes_changepoint", changepoint_selection=str(
            Path(protocol["replay"]) / "protocol/selection.yaml"))
    if task == "switch":
        cfg["goal_switch"] = protocol["goal_switch"]
    settings = cfg["velocity_weighting"]
    if weight.startswith("fixed_"):
        constant = float(weight.split("_")[1])
        settings.update(mode="full" if constant == 1. else "constant", constant=constant, c_full=1.)
    else:
        settings.update(mode=weight, c_full=.6 if weight == "raw" else 1.)
    cfg["logging"] = dict(root_dir=str(output / stage / "__".join(row[1:])), run_name=attempt)
    return load_experiment(template, cfg)


def identity(protocol, output):
    inputs = {str(path): file_digest(path) for path in (PROTOCOL, ROOT / protocol["template"])}
    cases = {}
    for row in scenarios(protocol):
        cfg = configuration(protocol, row, output, "attempt_001")
        policy = cfg["policy"]
        if (policy["human_motion"]["enabled"] or policy["state_predictor"]["delay_step"] != 4
                or cfg["control"]["strategy"] != "follow" or cfg["experiment"]["estimator"]["method"] != protocol.get("estimator", "bayes_continuous")
                or not np.isclose(cfg["step_dt"], 1 / 60)):
            raise ValueError(f"Unexpected controller configuration: {row}")
        cases["/".join((row[0], "__".join(row[1:])))] = list(row)
        inputs.update({x["path"]: x["sha256"] for x in cfg["sources"].values()})
        frozen = cfg["estimator_source"]
        inputs.update({frozen["source_file"]: frozen["sha256"], frozen["source_config_file"]: frozen["source_config_sha256"]})
    if protocol.get("estimator") == "bayes_changepoint":
        history = ROOT / protocol["historical"] / "protocol"
        previous = read_yaml(history / "manifest.yaml")
        if previous["identity"]["protocol"] != read_yaml(PROTOCOL):
            raise ValueError("Historical ablation protocol differs")
        for row in cases.values():
            key = row[0] + "/" + "__".join(row[1:])
            attempt = previous["attempts"][key][-1]
            archived = ROOT / protocol["historical"] / attempt["directory"] / "resolved_config.yaml"
            old = read_yaml(archived)
            new = configuration(protocol, row, output, "attempt_001")
            for field in ("environment", "policy", "control", "hover", "step_dt"):
                if old[field] != json.loads(json.dumps(new[field])):
                    raise ValueError(f"Historical {field} differs in {key}")
            for field in ("seed", "human_group", "goal_switch", "velocity_weighting", "runner"):
                if old["experiment"].get(field) != new["experiment"].get(field):
                    raise ValueError(f"Historical experiment.{field} differs in {key}")
            if attempt["status"] != "complete":
                raise ValueError(f"Incomplete historical run: {key}")
        for path in [history / "manifest.yaml", *history.glob("*__cohort.npz"),
                     Path(frozen["selection_path"]), Path(frozen["replay_sources_path"])]:
            inputs[str(path)] = file_digest(path)
    sources = source_manifest()
    sources.pop("online_human_intent_control/changepoint_report.py", None)
    sources.pop("online_human_intent_control/ablation_report.py", None)
    return dict(inputs=inputs, runtime=sources, protocol=protocol, cases=cases)


def audit_goals(directory, row, protocol):
    """Check even autoreset episodes against their own step counter."""
    with np.load(directory / "rollout.npz", allow_pickle=False) as archive:
        goals = archive["step_pg"]
        episodes = archive["episode_id"]
        start = np.ones(episodes.shape, dtype=bool)
        start[1:] = episodes[1:] != episodes[:-1]
        ticks = np.arange(len(goals))[:, None]
        first = np.maximum.accumulate(np.where(start, ticks, 0), axis=0)
        initial = np.take_along_axis(goals, first, axis=0)
        obs = archive["observations"][0]
        fields = archive["observation_fields"].tolist()
        np.testing.assert_array_equal(obs[:, fields.index("pg")], goals[0])
        values = {"initial_goal": goals[0], "ball": obs[:, fields.index("pb")]}
        expected = initial
        if row[1] == "switch":
            second = archive["schedule_second_goal"]
            np.testing.assert_array_equal(second, np.take_along_axis(second, first, axis=0))
            if (np.any(abs(second - initial) < protocol["goal_switch"]["min_jump_m"] - 1e-7)
                    or np.any((second < .2 - 1e-7) | (second > .5 + 1e-7))):
                raise ValueError("Invalid second goal")
            expected = np.where(ticks - first >= round(protocol["goal_switch"]["seconds"] * 60), second, initial)
            values["second_goal"] = second[0]
        np.testing.assert_array_equal(goals, expected)
        return values


def run_cell(output, manifest, key, retry):
    path = output / "protocol/manifest.yaml"
    row = manifest["identity"]["cases"][key]
    attempts = manifest["attempts"].setdefault(key, [])
    if attempts and attempts[-1]["status"] == "complete":
        last = attempts[-1]
        if file_digest(output / last["directory"] / "rollout.npz") != last["archive_sha256"]:
            raise ValueError(f"Archive changed: {key}")
        return
    if attempts and not retry:
        raise RuntimeError(f"Use --resume --retry-failed for {key}")
    for section in ("runtime", "inputs"):
        for name, digest in manifest["identity"][section].items():
            if file_digest(ROOT / name) != digest:
                raise RuntimeError(f"Frozen source/input changed: {name}")
    attempt = f"attempt_{len(attempts) + 1:03d}"
    protocol = manifest["identity"]["protocol"]
    cfg = configuration(protocol, row, output, attempt)
    directory = output / key / attempt
    stem = key.replace("/", "__") + "__" + attempt
    config = output / "protocol" / (stem + ".yaml")
    save_yaml(cfg["experiment"], config)
    record = dict(directory=str(directory.relative_to(output)), status="running")
    attempts.append(record)
    checkpoint(manifest, path)
    print(f"Starting {key}/{attempt}", flush=True)
    try:
        with (output / "console" / (stem + ".log")).open("x") as log:
            subprocess.run([sys.executable, "-B", str(ROOT / "scripts/online_human_intent_eval.py"),
                            "--config", str(config), "--headless"], cwd=ROOT, stdout=log,
                           stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUNBUFFERED": "1"}, check=True)
        status = read_yaml(directory / "run_status.yaml")
        audit = audit_velocity_archive(directory)
        expected = cfg["experiment"]["runner"]["target_episodes"]
        if (status["status"], status["completed_episodes"], audit["first_episodes"]) != ("complete", expected, expected):
            raise ValueError(f"Incomplete cohort: {key}")
        cohort = audit_goals(directory, row, protocol)
        cohort_file = output / "protocol" / ("__".join(row[:3]) + "__cohort.npz")
        if protocol.get("historical"):
            reference = ROOT / protocol["historical"] / "protocol" / cohort_file.name
            with np.load(reference, allow_pickle=False) as historical:
                for name, values in cohort.items():
                    np.testing.assert_array_equal(values, historical[name], err_msg=f"Historical cohort: {key}")
            if row[0] == "smoke":
                from .changepoint_validation import audit_smoke
                audit["blind_replay"] = audit_smoke(directory, cfg)
        if cohort_file.exists():
            with np.load(cohort_file, allow_pickle=False) as frozen:
                for name, values in cohort.items():
                    np.testing.assert_array_equal(values, frozen[name], err_msg=f"Unmatched {name}: {key}")
        else:
            np.savez(cohort_file, **cohort)
        save_yaml(audit, directory / "archive_audit.yaml")
        record.update(status="complete", first_episodes=expected, archive_sha256=audit["archive_sha256"],
                      first_transitions=audit["first_episode_transitions"])
    except BaseException as exc:
        record.update(status="failed", error=repr(exc))
        raise
    finally:
        checkpoint(manifest, path)
    print(f"Audited {key}: {expected} first episodes", flush=True)


def main(argv=None, *, protocol=None, default_output=DEFAULT_OUTPUT):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("validate", "smoke", "runs", "report", "all"), default="all")
    parser.add_argument("--output", type=Path, default=default_output)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    protocol = read_yaml(PROTOCOL) if protocol is None else protocol
    path = output / "protocol/manifest.yaml"
    if args.stage == "validate":
        print(f"Validated {len(identity(protocol, output)['cases']) - 1} formal cells and one smoke cell.")
        return
    if args.stage == "report" and not path.exists():
        raise FileNotFoundError(path)
    output.mkdir(exist_ok=True, parents=True)
    with (output / ".suite.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage != "report":
            spec = identity(protocol, output)
            if path.exists():
                if not args.resume:
                    raise FileExistsError(f"{output} exists, use --resume or another output")
                manifest = read_yaml(path)
                if spec != manifest["identity"]:
                    raise ValueError("Run definition changed")
            else:
                if any(p.name != ".suite.lock" for p in output.iterdir()):
                    raise FileExistsError(output)
                for folder in ("protocol", "console"):
                    (output / folder).mkdir()
                for section in ("runtime", "inputs"):
                    for name in spec[section]:
                        source = ROOT / name
                        target = output / "protocol" / section / source.relative_to(ROOT)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(source, target)
                manifest = dict(identity=spec, attempts={})
                checkpoint(manifest, path)
            if protocol.get("estimator") == "bayes_changepoint":
                from .changepoint_validation import validate_history
                validation = output / "protocol/historical_parity.yaml"
                if not validation.exists():
                    save_yaml(validate_history(ROOT / protocol["replay"]), validation)
            smoke_key = next(iter(spec["cases"]))
            if args.stage in ("all", "smoke"):
                run_cell(output, manifest, smoke_key, args.retry_failed)
            if args.stage in ("all", "runs"):
                if not manifest["attempts"].get(smoke_key) or manifest["attempts"][smoke_key][-1]["status"] != "complete":
                    raise ValueError("Run the switch smoke before the formal cells")
                for key in spec["cases"]:
                    if key.startswith("runs/"):
                        run_cell(output, manifest, key, args.retry_failed)
        if args.stage in ("report", "all"):
            if protocol.get("estimator") == "bayes_changepoint":
                from .changepoint_report import generate
            else:
                from .ablation_report import generate
            generate(output)


if __name__ == "__main__":
    main()
