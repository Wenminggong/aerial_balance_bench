"""Source verification, blind sensor streams, and separate scoring/audit views."""
from __future__ import annotations

import hashlib
from itertools import product
from pathlib import Path
import shutil

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = Path(__file__).resolve().parent
CONFIG = PACKAGE / "config.yaml"
GROUPS = ("weak", "middle", "strong")
CELLS = tuple(f"{task}__{group}" for task, group in product(("fixed", "switch"), GROUPS))


def read(path):
    return yaml.safe_load(Path(path).read_text())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    tmp.replace(path)


def digest(path):
    with Path(path).open("rb") as stream:
        h = hashlib.sha256()
        for part in iter(lambda: stream.read(1024*1024), b""):
            h.update(part)
        return h.hexdigest()


def runtime_files():
    method_root = ROOT/"refine_offline_human_intent_estimation"
    return [CONFIG, PACKAGE/"estimators.py", PACKAGE/"io.py", PACKAGE/"inference.py",
            ROOT/"online_human_intent_control/velocity_weighting.py", method_root/"methods/estimators.py",
            *sorted((method_root/"methods/bayesian").glob("*.py")), method_root/"data/core.py"]


def prepare(out, resume):
    cfg = read(CONFIG)
    source = ROOT / cfg["source"]
    manifest_path = source/"protocol/manifest.yaml"
    manifest = read(manifest_path)
    protocol = out/"protocol"
    path = protocol/"sources.yaml"
    rng = np.random.default_rng(cfg["split_seed"])
    ids = rng.permutation(100)
    count = cfg["development_ids"]
    split = dict(develop=sorted(ids[:count].tolist()), evaluate=sorted(ids[count:].tolist()))
    sources = {}
    common = None
    for cell in CELLS:
        attempt = manifest["attempts"][f"runs/{cell}__raw"][-1]
        folder = source/attempt["directory"]
        archive = folder/"rollout.npz"
        audit = read(folder/"archive_audit.yaml")
        if (attempt["status"] != "complete" or audit["status"] != "passed" or audit["first_episodes"] != 100
                or attempt["archive_sha256"] != audit["archive_sha256"] or digest(archive) != audit["archive_sha256"]):
            raise ValueError(f"Unverified source: {cell}")
        resolved = read(folder/"resolved_config.yaml")
        settings = dict(dt=resolved["step_dt"], spec=resolved["estimator_spec"],
                        weighting=resolved["experiment"]["velocity_weighting"])
        if common is not None and settings != common:
            raise ValueError("Sources use different estimator or scheduler settings")
        common = settings
        sources[cell] = dict(path=str(archive.relative_to(ROOT)), sha256=audit["archive_sha256"],
                             config_sha256=digest(folder/"resolved_config.yaml"))
    identity = dict(protocol=cfg, sources=sources, settings=common, split=split,
                    source_manifest_sha256=digest(manifest_path),
                    runtime={str(p.relative_to(ROOT)): digest(p) for p in runtime_files()})
    if path.exists():
        if not resume or read(path) != identity:
            raise ValueError("Use a new output directory, or resume the identical frozen protocol")
    else:
        if any(p.name != ".lock" for p in out.iterdir()):
            raise FileExistsError(out)
        for p in runtime_files():
            dest = protocol/"source"/p.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
        save(path, identity)
    for cell, meta in sources.items():
        folder = out/"inputs"/cell
        marker = folder/"sha256.yaml"
        if marker.exists():
            for name, sha in read(marker).items():
                if digest(folder/name) != sha:
                    raise ValueError(f"Changed input: {cell}/{name}")
            continue
        folder.mkdir(parents=True, exist_ok=True)
        with np.load(ROOT/meta["path"], allow_pickle=False) as a:
            obs = a["observations"]
            names = a["observation_fields"].tolist()
            h = a["step_human_vel_z"]
            steps = 1800 if cell.startswith("fixed") else 2400
            if (h.shape != (steps, 100) or not a["sample_valid"].all() or a["episode_id"].any()
                    or not np.all((a["terminated"]|a["truncated"]).sum(0)==1)
                    or not np.all(a["truncated"][-1]) or a["terminated"].any()):
                raise ValueError(f"Unexpected first-episode layout: {cell}")
            sensors = np.stack([obs[:,:,names.index("pb")], obs[:,:,names.index("vb")], h], axis=-1)
            if not np.isfinite(sensors).all():
                raise ValueError(f"Missing measurements: {cell}")
            np.save(folder/"measurements.npy", np.ascontiguousarray(sensors.transpose(1,0,2)))
            np.save(folder/"truth.npy", a["step_pg"].T.copy())
            audit_data = np.stack([a["estimate"], a["posterior_covariance"][:,:,0,0],
                                   a["policy_velocity_weight_target"], a["velocity_weight_weight"]], axis=-1)
            np.save(folder/"baseline_audit.npy", np.ascontiguousarray(audit_data.transpose(1,0,2)))
            if a["policy_control_active"][0].any() or not a["policy_control_active"][1:].all():
                raise ValueError("Unexpected follow activation")
        save(marker, {p.name:digest(p) for p in sorted(folder.glob("*.npy"))})
    return identity
