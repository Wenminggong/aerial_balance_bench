"""Run an episode without labels, then seal its distribution and decision traces."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import traceback

import numpy as np

from online_human_intent_control.velocity_weighting import VelocityWeightCfg, VelocityWeightScheduler
from .estimators import CDF_GRID, Original, Window, Changepoint
from .io import CELLS, digest, read, save

COLUMNS = ("q05", "median", "q95", "variance", "target_weight", "applied_weight")
BRANCHES = ("log_predict_stay", "log_predict_jump", "jump_probability", "between_variance")


def replay(measurements, estimator, settings):
    scheduler = VelocityWeightScheduler(VelocityWeightCfg(**settings["weighting"]), 1, settings["dt"])
    trace = np.empty((len(measurements),len(COLUMNS)))
    cdf = np.empty((len(measurements),len(CDF_GRID)), dtype=np.float32)
    branches = np.full((len(measurements),len(BRANCHES)), np.nan) if isinstance(estimator, Changepoint) else None
    for k,(p,v,h) in enumerate(measurements):
        weight = scheduler.select(np.array([k>0]))[0]
        result = estimator.update(float(p), float(v), float(h))
        trace[k] = (*result.quantiles, result.variance, scheduler.target[0], weight)
        scheduler.publish_variance(np.array([result.variance]), np.array([(k+1)*settings["dt"]]))
        cdf[k] = result.cdf
        if branches is not None:
            branches[k] = result.branches
    if (not np.isfinite(trace).all() or not np.isfinite(cdf).all() or np.any(np.diff(cdf,axis=1)<-1e-6)
            or np.any(np.diff(trace[:,:3],axis=1)<0) or np.any(trace[:,3]<-1e-12)):
        raise ValueError("Invalid streamed posterior")
    payload = dict(trace=trace, cdf=cdf)
    if branches is not None:
        if not np.isfinite(branches[1:]).all():
            raise ValueError("Invalid change diagnostics")
        payload["branches"] = branches
    return payload


def grid_checks(args):
    out, cell, i, holding, settings, grids = args
    dest = out/"validation"/cell/f"env{i:03d}_T{holding}.yaml"
    if dest.exists():
        return read(dest)
    measurements = load_input(out, cell, i)
    values = []
    for grid in grids:
        f = Changepoint(settings["dt"], settings["spec"], holding or 1, grid,
                        hazard=0. if holding == 0 else None)
        payload = replay(measurements, f, settings)["trace"]
        values.append(np.column_stack((payload[:,1], np.sqrt(payload[:,3]), payload[:,4])))
    reference = values[-1]
    if holding == 0:
        audit = np.load(out/"inputs"/cell/"baseline_audit.npy",mmap_mode="r")[i]
        reference = np.column_stack([audit[:,0],np.sqrt(audit[:,1]),audit[:,2]])
    errors = [np.max(abs(trace-reference),axis=0).tolist() for trace in values]
    row = dict(cell=cell, env_id=i, holding_seconds=holding, maxima=errors)
    save(dest,row)
    return row


def load_input(out, cell, i):
    return np.load(out/"inputs"/cell/"measurements.npy",mmap_mode="r")[i]


def validate_grids(out, manifest, workers):
    cfg = manifest["protocol"]
    grids = cfg["grids"]
    jobs = [(out,c,i,h,manifest["settings"],grids) for c in CELLS for i in manifest["split"]["develop"][:2]
            for h in [0,*cfg["holding_seconds"]]]
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(grid_checks,jobs))
    max_errors = np.max([row["maxima"] for row in results],axis=0)
    # The finest grid is a reference, not a selectable self-comparison.
    choices = np.flatnonzero((max_errors[:-1] <= [1e-3,1e-3,.01]).all(axis=1))
    report = dict(columns=["median_m","sd_m","target_weight"], grids=grids, maxima=max_errors.tolist(),
                  selected=grids[int(choices[0])] if len(choices) else None, cases=len(results))
    save(out/"validation/grid.yaml",report)
    if not len(choices) or np.any(max_errors[-1] > [1e-3,1e-3,.01]):
        raise ValueError(f"Grid validation failed: {report}")
    return report


def method_key(method, param):
    return method if param is None else f"{method}_{param}"


def shard_path(out, stage, cell, i, method, param):
    return out/"posterior"/stage/cell/method_key(method,param)/f"env{i:03d}.npz"


def run_episode(job):
    out, stage, cell, i, methods, settings, grid = job
    measurements = load_input(out, cell, i)
    for method, param in methods:
        dest = shard_path(out,stage,cell,i,method,param)
        marker = dest.with_suffix(".yaml")
        if marker.exists():
            if read(marker)["sha256"] != digest(dest):
                raise ValueError(f"Changed posterior: {dest}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            args = (settings["dt"],settings["spec"])
            if method == "original":
                estimator = Original(*args)
            elif method == "window":
                estimator = Window(*args,param)
            elif method == "changepoint":
                estimator = Changepoint(*args,param,grid)
            else:
                raise ValueError(method)
            payload = replay(measurements,estimator,settings)
            with dest.with_suffix(".tmp").open("wb") as stream:
                np.savez_compressed(stream, **payload)
            dest.with_suffix(".tmp").replace(dest)
            info = dict(sha256=digest(dest), steps=len(measurements))
            if method == "original":
                # Verification only after blind inference has produced the file.
                expected = np.load(out/"inputs"/cell/"baseline_audit.npy",mmap_mode="r")[i]
                errors = abs(payload["trace"][:,[1,3,4,5]] - expected).max(axis=0)
                if np.any(errors > [1e-6,1e-8,1e-6,1e-6]):
                    raise ValueError(f"Baseline differs from archive: {errors}")
                info["baseline_max_errors"] = errors.tolist()
            save(marker,info)
        except BaseException:
            error = dest.parent / f"{dest.stem}.error.{len(list(dest.parent.glob(dest.stem+'.error.*')))+1}.txt"
            error.write_text(traceback.format_exc())
            raise
    return cell, i


def run_stage(out, manifest, stage, methods, grid, workers):
    jobs = [(out,stage,c,i,methods,manifest["settings"],grid) for c in CELLS for i in manifest["split"][stage]]
    with ProcessPoolExecutor(workers) as pool:
        for n,_ in enumerate(pool.map(run_episode,jobs),1):
            if n%15 == 0 or n == len(jobs):
                print(f"{stage}: verified {n}/{len(jobs)} episode sets", flush=True)
