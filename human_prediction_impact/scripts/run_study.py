#!/usr/bin/env python3
"""One-command study launcher. --dry-run never imports the Isaac runner."""
from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
from dataclasses import asdict, replace
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from human_prediction_impact.protocol import (DEFAULT_CONFIG, GRID_CONFIG, GRID_DESIGN, HUMAN_BEHAVIORS, ROOT,
                                              fingerprint, generate_configs, load_protocol, preflight_tasks,
                                              study_methods, tasks)
from human_prediction_impact.storage import (GIB, SpaceBudget, complete_artifacts, mark_complete,
                                             tree_bytes, verify_pairing, write_json)
from human_prediction_impact.process_supervisor import ProgressTimeout, ShutdownSettings, run_supervised
from human_prediction_impact.execution_progress import PHASES, WatchdogSettings
from human_prediction_impact.protocol import sha256


# Explicit continuation may upgrade the launcher, but never the experiment's
# config generator, runtime, collector, analysis, environment, or controllers.
RESUME_LAUNCHER_FILES = frozenset({
    "human_prediction_impact/run_all.sh",
    "human_prediction_impact/scripts/run_study.py",
    "human_prediction_impact/process_supervisor.py",
    "human_prediction_impact/execution_progress.py",
})

PROGRESS_INSTRUMENTED_FILES = frozenset({
    "human_prediction_impact/runtime.py", "scripts/acados_nmpc_unified_eval.py",
})

# Reviewed single-factor migration: the protocol's grid branch and report
# dispatch preserve the legacy conditions, generated configs and comparisons.
# Approve only these exact before/after pairs, never the files in general.
LEGACY_GRID_MIGRATION = {
    "human_prediction_impact/protocol.py": (
        "6b81a31ac2d364a683fd40b8fbc5ec14ba6e134b2d0833cafd28be342d64e768",
        "9aba32e8186618e78e49b1cbdb42de1af02461ee5c3cd016e9984501ffcfefa5"),
    "human_prediction_impact/evaluation/report.py": (
        "66223f2e8fd7f9b5163be4dd38ebda424d9643e6f8e5999ba873c7f65cb05005",
        "51f48d3f354d48d40f3fc6a0c87b647f3f03fdd495089fe1ac816928977d10f2"),
}

# Exact scientific source inventories for the reviewed sine-only continuation.
# These omit only RESUME_LAUNCHER_FILES, already covered by the launcher rule.
# The generated plant and run configs were compared with all 64 + 36 archived runs.
SINE_PROFILE_MIGRATION = {
    # Single-factor snapshots before and after the grid extension.
    "7becc24ff10e8c108172fbc9045daac4324c2bf7616872a21f16f1205ee2dbd3":
        "444feac4f602f7758d988f48154991f68aaf97d8f2f5bb02cbfdfe4b18df3821",
    "1c73f6a084cbe076099a1ac6fe4f87a943ef17ef288b7af68b0f8611a5be7545":
        "444feac4f602f7758d988f48154991f68aaf97d8f2f5bb02cbfdfe4b18df3821",
    # Delay × response grid.
    "68f1e975348879f94137dea07a912a39b9dd9a3e562f3ffa1a251dd0c2c1e5d1":
        "8c829ad8bb770cfb91e9872c47df094f3f79fe8bca3229e3cbcd16d8975a83b2",
}

# With the ARJ opt-in absent, all generated plant/run configs were compared
# with their predecessors (279 formal and preflight tasks across six schedules).
OPTIONAL_ARJ_MIGRATION = {
    "444feac4f602f7758d988f48154991f68aaf97d8f2f5bb02cbfdfe4b18df3821":
        "98fccb4748142c27723df34ea338f4a5cad48872fb0913714aa5c2d7f79a55dd",
    "8c829ad8bb770cfb91e9872c47df094f3f79fe8bca3229e3cbcd16d8975a83b2":
        "fb164d5061e118d0838a9500f6cb449413164b559e6042931a7741d5e8faa4e5",
    "8008cb516b616b3da1ad3dec31f2c3bea5c12232643b44f15419507400bd2259":
        "48f35b019fd78f6603d7472e71f66a2d5c75ec54340325e6cf737130c49bf7d2",
    "0c2eb196108ce75f8585e9c7f42a0882f7bd07db067eb8ee480f2c0c3d7341ae":
        "f0cdbe8e788ab529f72c00f6bfda0ac1c70da9668e4420082c8ce0d774bf5569",
}

# Previously resolved protocols keep their recorded three/four-method schedules.
# Compared all 447 generated preflight/formal plant and policy configs before
# admitting these exact source inventories (including calibrated ARJ studies).
FROZEN_PREDICTOR_MIGRATION = {
    "98fccb4748142c27723df34ea338f4a5cad48872fb0913714aa5c2d7f79a55dd":
        "cff704e0f7bbcfb6a63ddba5a7709c41896edfc2e182a6a2159f39f82eebe5a2",
    "fb164d5061e118d0838a9500f6cb449413164b559e6042931a7741d5e8faa4e5":
        "9d053e0a7c7c053c433e8105dffa983c211b8528fa1232380d269f5af7e1c591",
    "48f35b019fd78f6603d7472e71f66a2d5c75ec54340325e6cf737130c49bf7d2":
        "9a4c9c38dba81beb721716e1f129551495473e612469d170d9129762bf8ce663",
    "f0cdbe8e788ab529f72c00f6bfda0ac1c70da9668e4420082c8ce0d774bf5569":
        "316290f853c7ef268316b40ff9c93d8296cb58fb9b491ece01f21a19b9f32c71",
    "e6aa2bef29ae8279dc05e05acb457d86703c6f255c8d36407da56c78b17ca1e2":
        "a8ffaa6116b70a7aaec2136b949866cb3c4a03bded1bef103602d31e00312a64",
    "16b9d790892c33e90efddb156e111b7f4db57c6244c1db9399a3568f5650f90b":
        "6b10ff4a8012ef96fa31cd5a272da95a10d8ad3364aaf9570eed03bc59c28d80",
}


def scientific_inventory(hashes: dict) -> str:
    sources = {k: v for k, v in hashes.items() if k not in RESUME_LAUNCHER_FILES}
    return hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()


def progress_only_change(study: Path, relative: str, previous_hash: str | None) -> bool:
    """Permit telemetry insertions only; all existing executable AST must match."""
    before = study / "provenance/sources" / relative
    after = ROOT / relative
    if not before.is_file() or not after.is_file() or sha256(before) != previous_hash:
        return False

    class StripProgress(ast.NodeTransformer):
        def visit_ImportFrom(self, node):
            if (node.module in ("execution_progress", "aerial_balance_bench.human_prediction_impact.execution_progress")
                    and len(node.names) == 1 and node.names[0].name == "report_progress"
                    and node.names[0].asname == "_hpi_progress"):
                return None
            return node

        def visit_Expr(self, node):
            call = node.value
            if (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                    and call.func.id == "_hpi_progress" and len(call.args) == 1
                    and isinstance(call.args[0], ast.Constant) and call.args[0].value in PHASES):
                allowed_steps = {ast.dump(ast.parse(expr, mode="eval").body) for expr in ("0", "step + 1")}
                if not call.keywords or (len(call.keywords) == 1 and call.keywords[0].arg == "step"
                                        and ast.dump(call.keywords[0].value) in allowed_steps):
                    return None
            return self.generic_visit(node)

    try:
        return ast.dump(StripProgress().visit(ast.parse(before.read_text()))) == ast.dump(
            StripProgress().visit(ast.parse(after.read_text())))
    except (OSError, SyntaxError):
        return False


def read_study(study: Path, cfg: dict, hashes: dict, identity: str | None = None) -> tuple[dict, dict]:
    """Validate existing provenance before writing or reusing any result."""
    required = ("manifest.yaml", "protocol_resolved.yaml", "provenance/source_hashes.json")
    for name in required:
        if not (study / name).is_file():
            raise ValueError(f"Cannot resume study: missing {study / name}")
    manifest = yaml.safe_load((study / "manifest.yaml").read_text())
    if not isinstance(manifest, dict) or not isinstance(manifest.get("identity"), str):
        raise ValueError("Invalid study manifest identity")
    if identity is not None and manifest["identity"] != identity:
        raise ValueError("Study identity mismatch")
    if load_protocol(study / "protocol_resolved.yaml") != cfg:
        raise ValueError("Protocol changed; use a new study instead of mixing experiment settings")
    for key, expected in (("tasks", tasks(cfg)), ("preflight", preflight_tasks(cfg))):
        saved = manifest.get(key, [])
        if len(saved) != len(expected) or any(
            any(actual.get(k) != v for k, v in task.items())
            for actual, task in zip(saved, expected)
        ):
            raise ValueError(f"Study {key} differ from the protocol; cannot resume")
    previous = json.loads((study / "provenance/source_hashes.json").read_text())
    changes = {name: {"before": previous.get(name), "after": hashes.get(name)}
               for name in sorted(previous.keys() | hashes.keys())
               if previous.get(name) != hashes.get(name)}
    incompatible = changes.keys() - RESUME_LAUNCHER_FILES
    if cfg.get("design") != GRID_DESIGN:
        incompatible -= {name for name, pair in LEGACY_GRID_MIGRATION.items()
                         if (previous.get(name), hashes.get(name)) == pair}
    incompatible -= {name for name in incompatible & PROGRESS_INSTRUMENTED_FILES
                     if progress_only_change(study, name, previous.get(name))}
    original = scientific_inventory(previous)
    current = scientific_inventory(hashes)
    reviewed = original
    if reviewed != current and cfg.get("human_behavior", "sine") == "sine":
        reviewed = SINE_PROFILE_MIGRATION.get(reviewed, reviewed)
    if reviewed != current and "arj_parameters" not in cfg:
        reviewed = OPTIONAL_ARJ_MIGRATION.get(reviewed, reviewed)
    if reviewed != current and "prediction_method" not in cfg:
        reviewed = FROZEN_PREDICTOR_MIGRATION.get(reviewed, reviewed)
    if incompatible and reviewed != current:
        raise ValueError("Experiment source changed; cannot resume this study. Use a new study. Files: "
                         + ", ".join(sorted(incompatible)))
    return manifest, changes


def completed_attempt(study: Path, task: dict, identity: str) -> str | None:
    """Recover committed results, including a crash before manifest commit."""
    root = study / (task["id"] if task.get("preflight") else "runs/" + task["id"])
    # An explicit selection takes precedence over older attempts. If corrupt,
    # rerun it instead of silently substituting another historical result.
    selected = task.get("completed_path") or task.get("current_path")
    candidates = [study / selected] if selected else sorted(root.glob("attempt_*"), reverse=True)
    for attempt in candidates:
        if attempt.resolve().parent != root.resolve():
            raise ValueError(f"Attempt is outside its task directory: {attempt}")
        if complete_artifacts(attempt, identity + ":" + task["id"]):
            return str(attempt.relative_to(study))
    return None


def reconcile_results(study: Path, manifest: dict) -> None:
    """Update only the in-memory manifest; dry-run never writes it back."""
    for task in manifest["preflight"] + manifest["tasks"]:
        prior = completed_attempt(study, task, manifest["identity"])
        if prior:
            task.update(status="complete", completed_path=prior)
            task.pop("error", None)
        elif task.get("status") == "complete":
            task["status"] = "invalid_artifacts"


def child_environment() -> dict:
    env = os.environ.copy()
    acados = Path(env.get("ACADOS_SOURCE_DIR", str(ROOT.parent / "acados"))).expanduser().resolve()
    env["ACADOS_SOURCE_DIR"] = str(acados)
    for key, prefix in (("PYTHONPATH", os.pathsep.join((str(ROOT.parent), str(ROOT)))),
                        ("LD_LIBRARY_PATH", str(acados / "lib"))):
        env[key] = prefix + (os.pathsep + env[key] if env.get(key) else "")
    env["OMP_NUM_THREADS"] = "1"
    return env


def check_runtime(env: dict) -> dict:
    missing = [name for name in ("torch", "numpy", "yaml", "h5py", "matplotlib", "casadi", "gymnasium", "acados_template")
               if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError(f"Missing dependencies in {sys.executable}: {missing}")
    if not (Path(env["ACADOS_SOURCE_DIR"]) / "lib/libacados.so").exists():
        raise RuntimeError("Cannot find libacados.so; set ACADOS_SOURCE_DIR")
    if importlib.util.find_spec("omni.isaac.lab") is None:
        raise RuntimeError("Isaac Lab is unavailable in the selected interpreter")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for this study")
    packages = {}
    for name in ("numpy", "h5py", "matplotlib", "casadi", "gymnasium", "torch", "isaacsim", "acados_template"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "unavailable distribution metadata"
    return {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
            "packages": packages, "gpu": torch.cuda.get_device_name(0),
            "acados_source": env["ACADOS_SOURCE_DIR"], "OMP_NUM_THREADS": env["OMP_NUM_THREADS"]}


@contextmanager
def study_lock(study: Path):
    with (study / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another launcher owns this study") from exc
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def save_manifest(study: Path, manifest: dict) -> None:
    temp = study / "manifest.yaml.tmp"
    temp.write_text(yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True))
    os.replace(temp, study / "manifest.yaml")


def invoke(command: list[str], env: dict, log: Path, budget: SpaceBudget) -> float:
    settings = replace(ShutdownSettings(), watchdog=watchdog_settings(env))
    return run_supervised(command, env, log, budget, ROOT, settings)


def watchdog_settings(env: dict) -> WatchdogSettings | None:
    raw = env.get("HPI_WATCHDOG_SETTINGS")
    return WatchdogSettings(**json.loads(raw)) if raw else None


def estimate_remaining_bytes(study: Path, manifest: dict, cfg: dict) -> int | None:
    sizes = {}
    for task in manifest["tasks"]:
        if task.get("status") == "complete":
            summary = json.loads((study / task["completed_path"] / "summary.json").read_text())
            sizes.setdefault(task["method"], []).append(summary["raw_bytes"])
    if len(sizes) < len(study_methods(cfg)):
        return None
    remaining = 0
    for task in manifest["tasks"]:
        if task.get("status") != "complete":
            # Conservative upper estimate: largest observed method file plus
            # uncompressed five-column delay prediction and ancillary output.
            # Every measured grid run already includes all five delayed-state columns.
            allow_for_delay = task["condition"]["delay"] and cfg.get("design") != GRID_DESIGN
            extra = cfg["num_envs"] * 1200 * 5 * 4 if allow_for_delay else 0
            remaining += 1.25 * (max(sizes[task["method"]]) + extra + 1024**2)
    return int(remaining + 16 * 1024**2)  # reports and manifests


def run_task(study: Path, task: dict, cfg: dict, manifest: dict, env: dict,
             budget: SpaceBudget, identity: str) -> None:
    settings = watchdog_settings(env)
    if settings is None or completed_attempt(study, task, identity):
        return _run_attempt(study, task, cfg, manifest, env, budget, identity)
    if task.get("watchdog_failures", 0) > settings.max_retries:
        raise RuntimeError(f"Watchdog retries exhausted for {task['id']}; inspect retained attempts "
                           "before explicitly increasing --watchdog-max-retries")
    while True:
        try:
            return _run_attempt(study, task, cfg, manifest, env, budget, identity)
        except ProgressTimeout as exc:
            task["watchdog_failures"] = task.get("watchdog_failures", 0) + 1
            task.setdefault("timeout_history", []).append({
                "attempt": task["current_path"], "diagnostic": exc.diagnostic,
                "settings": asdict(settings)})
            exhausted = task["watchdog_failures"] > settings.max_retries
            task["status"] = "watchdog_exhausted" if exhausted else "retry_pending"
            save_manifest(study, manifest)
            if exhausted:
                raise
            print(f"[HPI] No progress: retrying {task['id']} in a new attempt "
                  f"({task['watchdog_failures']}/{settings.max_retries} retries); "
                  "previous process cleaned up and cooldown completed.", flush=True)


def _run_attempt(study: Path, task: dict, cfg: dict, manifest: dict, env: dict,
                 budget: SpaceBudget, identity: str) -> None:
    prior = completed_attempt(study, task, identity)
    if prior:
        task.update(status="complete", completed_path=prior)
        task.pop("error", None)
        print(f"SKIP {task['id']} (integrity verified)", flush=True)
        return
    task["status"] = "pending"
    budget.check(16 * 1024**2)
    root = study / (task["id"] if task.get("preflight") else "runs/" + task["id"])
    root.mkdir(parents=True, exist_ok=True)
    index = 1
    while (root / f"attempt_{index:03d}").exists():
        index += 1
    attempt = root / f"attempt_{index:03d}"
    attempt.mkdir()
    settings = watchdog_settings(env)
    write_json(attempt / "watchdog_settings.json", asdict(settings) if settings else {"enabled": False})
    if task.get("completed_path"):
        task["invalid_completed_path"] = task.pop("completed_path")
    task["execution_provenance"] = manifest.get("active_continuation", "provenance")
    env_cfg, run_cfg = generate_configs(cfg, task, study, attempt)
    (attempt / "environment.yaml").write_text(yaml.safe_dump(env_cfg, sort_keys=False))
    (attempt / "run.yaml").write_text(yaml.safe_dump(run_cfg, sort_keys=False))
    task.update(status="running", current_path=str(attempt.relative_to(study)))
    save_manifest(study, manifest)
    print(f"RUN {task['id']} -> {attempt.relative_to(study)}", flush=True)
    command = [sys.executable, str(ROOT / "scripts/acados_nmpc_unified_eval.py"),
               "--config", str(attempt / "run.yaml"), "--headless"]
    try:
        task["process_wall_s"] = invoke(command, env, attempt / "console.log", budget)
        from human_prediction_impact.evaluation.analyze import analyze_run
        analyze_run(attempt)
        mode = cfg.get("human_behavior", "sine")
        if task.get("preflight") and (cfg.get("design") == GRID_DESIGN or mode != "sine"):
            from human_prediction_impact.evaluation.grid_preflight import verify_grid_preflight
            verify_grid_preflight(attempt, cfg, task["condition"])
        if not task.get("preflight") or mode != "sine":
            group = manifest["preflight"] if task.get("preflight") else manifest["tasks"]
            peers = [p for p in group if p["condition"] == task["condition"]
                     and p["id"] != task["id"] and p.get("status") == "complete"]
            for peer in peers:
                verify_pairing(study / peer["completed_path"], attempt, mode)
        budget.check()
        mark_complete(attempt, identity + ":" + task["id"])
        task.update(status="complete", completed_path=str(attempt.relative_to(study)))
        task.pop("error", None)
    except BaseException as exc:
        task.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
        raise
    finally:
        save_manifest(study, manifest)


def launch(cfg: dict, study: Path, identity: str, hashes: dict, env: dict, runtime: dict,
           *, skip_preflight: bool = False) -> None:
    study.mkdir(parents=True, exist_ok=True)
    with study_lock(study):
        manifest_path = study / "manifest.yaml"
        if manifest_path.exists():
            manifest, changes = read_study(study, cfg, hashes, identity)
        else:
            # Partial provenance without a manifest must not be overwritten.
            if (study / "provenance/source_hashes.json").exists():
                raise ValueError("Study provenance exists without a manifest; cannot safely resume")
            manifest = {"identity": identity, "tasks": tasks(cfg), "preflight": preflight_tasks(cfg)}
            changes = {}
        provenance = study / "provenance"
        runtime_file = provenance / "runtime_environment.json"
        if runtime_file.exists() and json.loads(runtime_file.read_text()) != runtime:
            raise RuntimeError("Runtime environment changed; do not mix dependencies/hardware in a resumed study")
        if manifest_path.exists() and not runtime_file.is_file():
            raise ValueError("Cannot resume study without provenance/runtime_environment.json")
        # Preserve the original snapshot and complete.json identities. Launcher
        # upgrades have their own snapshot, linked from the manifest and tasks.
        snapshot = provenance
        if changes:
            digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]
            snapshot = provenance / "continuations" / digest
            manifest["active_continuation"] = str(snapshot.relative_to(study))
        else:
            manifest.pop("active_continuation", None)
        if not (snapshot / "source_hashes.json").exists():
            write_json(snapshot / "runtime_environment.json", runtime)
            for relative in (changes if changes else hashes):
                if relative not in hashes:
                    continue
                target = snapshot / "sources" / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / relative, target)
            for args, name in ((["rev-parse", "HEAD"], "git_head.txt"), (["diff", "--binary", "HEAD"], "working_tree.patch")):
                result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True)
                (snapshot / name).write_bytes(result.stdout)
            if changes:
                write_json(snapshot / "resume.json", {"study_identity": identity, "launcher_changes": changes})
            write_json(snapshot / "source_hashes.json", hashes)
        if not (study / "protocol_resolved.yaml").exists():
            (study / "protocol_resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        reconcile_results(study, manifest)
        save_manifest(study, manifest)
        budget_path = study / "budget.json"
        # Account for already retained study bytes on resume. Releasing other
        # files can restore headroom, but never raises the configured hard cap.
        free = shutil.disk_usage(study).free
        write_json(budget_path, {"limit_bytes": int(min(cfg["budget_gib"]*GIB,
                                                       tree_bytes(study)+free-cfg["reserve_gib"]*GIB)),
                                 "reserve_bytes": int(cfg["reserve_gib"]*GIB)})
        budget_cfg = json.loads(budget_path.read_text())
        budget = SpaceBudget(study, budget_cfg["limit_bytes"], budget_cfg["reserve_bytes"])
        manifest.update(status="running", message="",
                        preflight_mode="skipped_by_request" if skip_preflight else "enabled")
        save_manifest(study, manifest)
        from human_prediction_impact.evaluation.report import generate_report
        try:
            budget.check()
            if skip_preflight:
                print("SKIP preflight (--skip-preflight requested; no new preflight validation claimed)", flush=True)
            else:
                for task in manifest["preflight"]:
                    run_task(study, task, cfg, manifest, env, budget, identity)
            schedule = manifest["tasks"]
            report_dirty = False
            for index, task in enumerate(schedule):
                already_complete = task.get("status") == "complete"
                if not already_complete:
                    predicted = estimate_remaining_bytes(study, manifest, cfg)
                    if predicted is not None:
                        print(f"Estimated remaining storage: {predicted/GIB:.2f} GiB", flush=True)
                        budget.check(predicted)
                run_task(study, task, cfg, manifest, env, budget, identity)
                report_dirty |= not already_complete
                done = [t for t in manifest["tasks"] if t.get("status") == "complete"]
                average = sum(t.get("process_wall_s", 0) for t in done)/max(len(done), 1)
                eta_h = average*(len(manifest["tasks"])-len(done))/3600
                print(f"{len(done)}/{len(schedule)} complete; measured-average ETA {eta_h:.2f} h; disk {tree_bytes(study)/GIB:.2f} GiB", flush=True)
                if not report_dirty or index + 1 == len(schedule):
                    continue  # final report below
                following = schedule[index+1]
                if cfg.get("design") == GRID_DESIGN:
                    checkpoint = following["condition"] != task["condition"]
                else:
                    checkpoint = (task["condition"] == schedule[0]["condition"]
                                  and following["condition"] != task["condition"]
                                  or task["coarse"] and not following["coarse"])
                if checkpoint:
                    generate_report(study, manifest, cfg)
                    report_dirty = False
            manifest.update(status="complete", message=f"All {len(schedule)} evaluations validated.")
        except BaseException as exc:
            manifest.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "stopped", message=str(exc))
            raise
        finally:
            save_manifest(study, manifest)
            generate_report(study, manifest, cfg)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", choices=("single_factor", GRID_DESIGN), default="single_factor")
    parser.add_argument("--human-behavior", choices=HUMAN_BEHAVIORS,
                        help="Human model (default sine; on resume, use the saved model)")
    parser.add_argument("--calibrated-arj", action="store_true",
                        help="Use the 60 Hz ARJ calibration for this composite human in a separate study")
    parser.add_argument("--physics-hz", type=int, choices=(180, 360),
                        help="Physics substeps per second, with 60 Hz control and matched rotor lag")
    parser.add_argument("--physics-failure-mode", choices=("raise", "isolate"),
                        help="Stop on the first invalid physics state (default) or count individual failed episodes")
    parser.add_argument("--passive-joint-armature", type=float,
                        help="Additional diagonal inertia of the passive rope joints (kg m², default from USD)")
    parser.add_argument("--config", type=Path, help="Protocol YAML (on resume, defaults to the saved protocol)")
    parser.add_argument("--resume", type=Path,
                        help="Continue an existing study directory after protocol, source, and artifact checks")
    parser.add_argument("--dry-run", action="store_true", help="Validate/list only; no Isaac/GPU import or output writes")
    parser.add_argument("--skip-preflight", action="store_true",
                        help="Skip this design's simulation preflights; retain runtime and data checks")
    parser.add_argument("--no-watchdog", action="store_true", help="Disable progress-stall detection and automatic retries")
    defaults = WatchdogSettings()
    for field, value in asdict(defaults).items():
        parser.add_argument("--watchdog-" + field.replace("_", "-"), dest="watchdog_" + field,
                            type=int if field == "max_retries" else float, default=value,
                            help=f"Progress watchdog {field}; default {value}")
    args = parser.parse_args(argv)
    watchdog = None if args.no_watchdog else WatchdogSettings(**{
        field: getattr(args, "watchdog_" + field) for field in asdict(defaults)})
    study = args.resume.expanduser().resolve() if args.resume is not None else None
    if study is not None and not (study / "manifest.yaml").is_file():
        raise ValueError(f"Cannot resume study: missing {study / 'manifest.yaml'}")
    default_config = GRID_CONFIG if args.design == GRID_DESIGN else DEFAULT_CONFIG
    config_path = args.config or (study / "protocol_resolved.yaml" if study else default_config)
    cfg = load_protocol(config_path, human_behavior=None if study else args.human_behavior,
                        calibrated_arj=args.calibrated_arj, physics_hz=args.physics_hz,
                        physics_failure_mode=args.physics_failure_mode, passive_joint_armature=args.passive_joint_armature)
    mode = cfg.get("human_behavior", "sine")
    if args.human_behavior and args.human_behavior != mode:
        raise ValueError(f"Human behavior mismatch: saved {mode}, requested {args.human_behavior}")
    if args.design != cfg.get("design", "single_factor"):
        raise ValueError(f"Study design mismatch: this entry point expects {args.design}")
    identity, hashes = fingerprint(cfg)
    if study is None:
        study = ROOT / "human_prediction_impact/results" / identity
    changes = {}
    if (study / "manifest.yaml").exists():
        manifest, changes = read_study(study, cfg, hashes, None if args.resume else identity)
        identity = manifest["identity"]
        reconcile_results(study, manifest)
    else:
        manifest = {"identity": identity, "tasks": tasks(cfg), "preflight": preflight_tasks(cfg)}
    schedule = manifest["tasks"]
    # Resolve every generated config even in dry-run. Paths are not created.
    for task in manifest["preflight"] + schedule:
        generate_configs(cfg, task, study, study / "dry_run_placeholder")
    print(f"Study: {study}\n{len(schedule)} evaluations; {cfg['episodes']} first episodes each; "
          f"{len(schedule)*cfg['episodes']} episodes total; 20 s each.")
    print("Preflight: " + ("skipped by request (--skip-preflight)." if args.skip_preflight
                            else f"{len(manifest['preflight'])} small runs."))
    print(f"Human behavior: {mode}; methods: {', '.join(study_methods(cfg))}")
    if "arj_parameters" in cfg:
        print(f"ARJ parameters: calibrated for {mode} at 60 Hz")
    if mode != "sine":
        print("OU inputs paired by control step and environment; time and storage calibrated from completed runs.")
        if args.design != GRID_DESIGN:
            coarse = sum(t["coarse"] for t in schedule)
            print(f"Formal: coarse {coarse}, then remaining {len(schedule)-coarse}.")
    elif args.design == GRID_DESIGN:
        print("Delay × response grid; initial extrapolation for 300 environments: 6.1 h, 1.17 GiB raw HDF5.")
    else:
        coarse = sum(t["coarse"] for t in schedule)
        print(f"Formal: coarse {coarse}, then remaining {len(schedule)-coarse}. Prior estimate: 9.8 h, 2–2.5 GiB.")
    print(f"Storage cap {cfg['budget_gib']} GiB; reserve {cfg['reserve_gib']} GiB.")
    done = sum(t.get("status") == "complete" for t in schedule)
    print(f"Verified complete: {done}/{len(schedule)}; pending: {len(schedule)-done} evaluations "
          f"({(len(schedule)-done)*cfg['episodes']} episodes).")
    if changes:
        print("Compatible source changes: " + ", ".join(changes)
              + "; preserving the existing study identity.")
    print("Progress watchdog: " + (json.dumps(asdict(watchdog)) + "; no total runtime limit."
                                  if watchdog else "disabled."))
    if args.dry_run:
        for task in schedule:
            action = "SKIP" if task.get("status") == "complete" else "RUN "
            phase = "grid" if args.design == GRID_DESIGN else ("coarse" if task["coarse"] else "fine  ")
            print(f"  {action} {phase} {task['id']}")
        print("DRY RUN: no simulation, GPU checks, preflight, or result files created.")
        return 0
    env = child_environment()
    env.pop("HPI_WATCHDOG_SETTINGS", None)
    if watchdog is not None:
        env["HPI_WATCHDOG_SETTINGS"] = json.dumps(asdict(watchdog))
    runtime = check_runtime(env)
    if shutil.disk_usage(ROOT).free < cfg["reserve_gib"]*GIB + 16*1024**2:
        raise OSError("Insufficient space for the study while retaining the configured free-space reserve")
    launch(cfg, study, identity, hashes, env, runtime, skip_preflight=args.skip_preflight)
    print(f"Report: {study / 'report.md'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted. Committed data retained; rerun the same command to restart unfinished tasks.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"Study stopped: {exc}", file=sys.stderr)
        raise SystemExit(1)
