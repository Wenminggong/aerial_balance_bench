"""Run or rebuild the offline goal-change estimator comparison."""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import shutil

for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[name] = "1"

from .io import CONFIG, ROOT, PACKAGE, digest, prepare, read, save
from .inference import validate_grids, run_stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all","validate","develop","evaluate","report"), default="all")
    parser.add_argument("--output", type=Path, default=ROOT/read(CONFIG)["output"])
    parser.add_argument("--workers",type=int,default=min(12,os.cpu_count() or 1))
    parser.add_argument("--resume",action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.stage not in ("all","validate") and not (out/"protocol/sources.yaml").exists():
        parser.error("Validate the new experiment first")
    out.mkdir(exist_ok=True,parents=True)
    with (out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.stage == "report":
            from .report import report
            report(out)
            return
        manifest = prepare(out,args.resume)
        if args.stage in ("validate","all"):
            validate_grids(out,manifest,args.workers)
            print(read(out/"validation/grid.yaml"),flush=True)
        if args.stage == "validate":
            return
        from .scoring import select_parameters, verify_selection
        validation = read(out/"validation/grid.yaml")
        grid = validation["selected"]
        limits = (1e-3, 1e-3, .01)
        reference_passed = all(x <= limit for x,limit in zip(validation["maxima"][-1],limits))
        if not grid or not reference_passed:
            raise ValueError("A passing numerical validation is required")
        cfg = manifest["protocol"]
        frozen = out/"protocol/selection.yaml"
        score_source = out/"protocol/source/scoring.py"
        if score_source.exists() and digest(score_source) != digest(PACKAGE/"scoring.py"):
            raise ValueError("Frozen scoring code changed")
        if not score_source.exists():
            shutil.copy2(PACKAGE/"scoring.py",score_source)
        if args.stage in ("all","develop") and not frozen.exists():
            candidates = [("original",None),*(("window",x) for x in cfg["window_seconds"]),
                          *(("changepoint",x) for x in cfg["holding_seconds"])]
            run_stage(out,manifest,"develop",candidates,grid,args.workers)
            select_parameters(out,manifest,candidates,grid)
        verify_selection(out,manifest)
        if args.stage in ("all","evaluate"):
            chosen = read(frozen)["methods"]
            run_stage(out,manifest,"evaluate",list(chosen.items()),grid,args.workers)
            from .report import report
            report(out)


if __name__=="__main__":
    main()
