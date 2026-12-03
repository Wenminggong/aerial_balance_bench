"""Fit, freeze and score human action predictors on existing recordings."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path

import numba
from threadpoolctl import threadpool_limits
import torch

from human_prediction_impact.protocol import sha256
from human_prediction_impact.storage import write_json
from .protocol import STUDY_ROOT, fit_models, freeze, inventory
from .evaluate import score
from .report import report


@contextmanager
def study_lock(out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def run(stage, root):
    identity, manifest = inventory()
    out = root / identity
    print(f"Offline study {out}", flush=True)
    with study_lock(out):
        manifest_path, fit_path, frozen_path = [
            out / name for name in ("manifest.json", "fit.json", "frozen.json")
        ]
        if manifest_path.exists():
            if json.loads(manifest_path.read_text()) != manifest:
                raise ValueError("Study manifest differs from the data or code")
        else:
            write_json(manifest_path, manifest)
        if stage in ("fit", "all") and not fit_path.exists():
            write_json(fit_path, fit_models(manifest))
        if stage == "fit":
            return
        if not fit_path.is_file():
            raise ValueError("Run the fit stage first")
        fit = json.loads(fit_path.read_text())
        snapshot = freeze(fit, identity)
        snapshot["fit_sha256"] = sha256(fit_path)
        if frozen_path.exists():
            if json.loads(frozen_path.read_text()) != snapshot:
                raise ValueError("Frozen models and fit artifact disagree")
        elif stage in ("freeze", "all"):
            write_json(frozen_path, snapshot)
        else:
            raise ValueError("Run the freeze stage before scoring")
        if stage == "freeze":
            return
        marker = out / "complete.json"
        if marker.exists():
            files = json.loads(marker.read_text())
            if not all(
                (out / p).is_file() and sha256(out / p) == digest for p, digest in files.items()
            ):
                raise ValueError("Completed score artifact failed its checksum")
            print("Verified existing report", out / "report.md")
            return
        frozen = json.loads(frozen_path.read_text())
        curves, bands, summaries = score(frozen, manifest, out)
        report(out, fit, frozen, curves, bands, summaries)
        write_json(
            marker,
            {
                p.name: sha256(p)
                for p in sorted(out.iterdir())
                if p.is_file() and not p.name.startswith(".")
            },
        )
        print("Report", out / "report.md", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "freeze", "score", "all"))
    parser.add_argument("--results", type=Path, default=STUDY_ROOT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    numba.set_num_threads(min(4, numba.get_num_threads()))
    with threadpool_limits(1):
        run(args.stage, args.results)
