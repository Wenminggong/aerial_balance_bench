"""Truth is joined only to sealed posterior traces; development selection is held separate."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .estimators import CDF_GRID
from .inference import shard_path, method_key
from .io import CELLS, PACKAGE, read, digest, save


def event_index(truth):
    changes = np.flatnonzero(np.diff(truth) != 0) + 1
    if len(changes) > 1:
        raise ValueError("Scoring protocol expects at most one true switch")
    return int(changes[0]) if len(changes) else None


def crps(cdf, truth):
    """Exact integral of the squared difference for the saved piecewise-linear CDF."""
    d = CDF_GRID[1]
    index = np.minimum((truth / d).astype(int),len(CDF_GRID)-2)
    if np.any((truth < CDF_GRID[0]) | (truth > CDF_GRID[-1])):
        raise ValueError("Truth lies outside the estimator support")
    left, right = cdf[:,:-1].astype(float), cdf[:,1:].astype(float)
    integral_square = d/3 * np.sum(left*left + left*right + right*right,axis=1)
    tail = np.cumsum((.5*d*(left+right))[:,::-1],axis=1)[:,::-1]
    ix = (np.arange(len(truth)), index)
    width = truth-CDF_GRID[index]
    before = width*(left[ix] + .5*(right[ix]-left[ix])*width/d)
    score = integral_square - 2*(tail[ix]-before) + CDF_GRID[-1] - truth
    if np.any(score < -1e-6):
        raise ValueError("Invalid CDF integration")
    return np.maximum(score,0.)


def first_confirmation(mask, hold):
    if len(mask) < hold:
        return None
    cumulative = np.r_[0, np.cumsum(mask,dtype=np.int32)]
    hits = np.flatnonzero(cumulative[hold:] - cumulative[:-hold] == hold)
    return int(hits[0]+hold-1) if len(hits) else None


def false_drops(weights, dt):
    """First command at t=0 is hover; use only active decisions in each trailing reference."""
    width, hold = round(1/dt), round(.1/dt)
    sums = np.r_[0.,np.cumsum(weights)]
    latched = None
    streak = 0
    events = []
    for k in range(width+1,len(weights)):
        if latched is not None:
            if weights[k] >= latched-.05:
                latched = None
            continue
        baseline = (sums[k]-sums[k-width])/width
        if weights[k] <= baseline-.10+1e-12:
            if streak == 0:
                initial = baseline
            streak += 1
            if streak == hold:
                events.append(k*dt)
                latched = initial
                streak = 0
        else:
            streak = 0
    return np.asarray(events)


def score_episode(trace,cdf,truth,dt):
    idx = event_index(truth)
    q05, median, q95, variance, target, weight = trace.T
    error = np.abs(median-truth)*100
    crps_cm = crps(cdf,truth)*100
    previous = np.r_[np.nan,median[:-1]]
    previous_sd = np.r_[np.nan,np.sqrt(variance[:-1])*100]
    decision_error = 100*abs(previous-truth)
    previous_lo, previous_hi = np.r_[np.nan,q05[:-1]], np.r_[np.nan,q95[:-1]]
    covered = (q05 <= truth) & (truth <= q95)
    curves = dict(mae_cm=error,decision_error_cm=decision_error,decision_sd_cm=previous_sd,
                  decision_width90_cm=(previous_hi-previous_lo)*100,
                  decision_coverage90=np.where(np.isfinite(previous),(previous_lo<=truth)&(truth<=previous_hi),np.nan),
                  crps_cm=crps_cm, target_weight=target,weight=weight)
    windows = dict(entire=slice(None),last5=slice(-round(5/dt),None))
    if idx is not None:
        windows.update(pre=slice(0,idx),pre1=slice(idx-round(1/dt),idx),
                       post1=slice(idx,idx+round(1/dt)),post5=slice(idx,idx+round(5/dt)),post=slice(idx,None))
    window_rows = []
    for name, mask in windows.items():
        window_rows.append(dict(window=name,samples=len(error[mask]),mae_cm=error[mask].mean(),
            crps_cm=crps_cm[mask].mean(),width90_cm=(q95[mask]-q05[mask]).mean()*100,
            coverage90=covered[mask].mean(),posterior_sd_cm=np.sqrt(variance[mask]).mean()*100,
            decision_error_cm=np.nanmean(decision_error[mask]),target_weight=target[mask].mean(),
            weight=weight[mask].mean()))
    row = dict(steps=len(trace),duration_s=len(trace)*dt)
    for prefix, values in (("weight",weight),("target",target)):
        if idx is None:
            alarms = false_drops(values, dt)
            for label, selected, duration in (("startup",alarms[alarms<5],5),
                                               ("steady",alarms[alarms>=5],row["duration_s"]-5)):
                row.update({f"{prefix}_{label}_ever":int(len(selected)>0), f"{prefix}_{label}_count":len(selected),
                            f"{prefix}_{label}_per_minute":len(selected)*60/duration})
        else:
            base = values[idx-round(1/dt):idx].mean()
            eligible = base-.3 >= .1-1e-12
            hit = first_confirmation(values[idx:] <= base-.10+1e-12,round(.1/dt)) if eligible else None
            # Commands are stamped at the start of a transition, including the boundary decision.
            delay = hit*dt if hit is not None else np.nan
            row.update({f"{prefix}_base":base,f"{prefix}_eligible":int(eligible),
                        f"{prefix}_confirmed":int(hit is not None), f"{prefix}_delay_s":delay})
            for horizon in (1,3,5):
                row[f"{prefix}_by{horizon}s"] = int(delay<=horizon)
    if idx is not None:
        hit = first_confirmation(error[idx:]<=2.,round(1/dt))
        row.update(recovered=int(hit is not None), recovery_s=(hit+1)*dt if hit is not None else np.nan)
    return row,window_rows,curves


def collect(out, manifest, stage, methods, curves=False):
    episodes,windows,averages = [],[],[]
    dt = manifest["settings"]["dt"]
    for cell in CELLS:
        task, group = cell.split("__")
        truth = np.load(out/"inputs"/cell/"truth.npy",mmap_mode="r")
        for method,param in methods:
            totals, counts = {}, {}
            for i in manifest["split"][stage]:
                path = shard_path(out,stage,cell,i,method,param)
                marker = read(path.with_suffix(".yaml"))
                if marker["sha256"] != digest(path):
                    raise ValueError(f"Unsealed or changed posterior: {path}")
                idx = event_index(truth[i])
                if idx != (1200 if task=="switch" else None):
                    raise ValueError(f"Unexpected goal schedule: {cell}/{i}")
                with np.load(path,allow_pickle=False) as saved:
                    row, parts, series = score_episode(saved["trace"],saved["cdf"],truth[i],dt)
                    if "branches" in saved:
                        b = saved["branches"]
                        series.update(log_predict_stay=b[:,0],log_predict_jump=b[:,1],
                                      jump_probability=b[:,2],between_variance_m2=b[:,3])
                keys = dict(task=task,group=group,method=method,candidate=method_key(method,param))
                episodes.append(dict(**keys,env_id=i,**row))
                windows.extend(dict(**keys,env_id=i,**part) for part in parts)
                if curves:
                    for name,values in series.items():
                        if name not in totals:
                            totals[name] = np.zeros(len(values))
                            counts[name] = np.zeros(len(values),int)
                        totals[name] += np.nan_to_num(values,nan=0.)
                        counts[name] += np.isfinite(values)
            if curves:
                ticks = np.arange(len(truth[0]))
                averaged = {k:np.divide(v,counts[k],out=np.full(len(v),np.nan),where=counts[k]>0)
                            for k,v in totals.items()}
                averages.append(pd.DataFrame(dict(**keys,decision_s=ticks*dt,endpoint_s=(ticks+1)*dt,
                                            episodes=len(manifest["split"][stage]),**averaged)))
    return pd.DataFrame(episodes),pd.DataFrame(windows),pd.concat(averages,ignore_index=True) if curves else None


def select_parameters(out,manifest,methods,grid):
    cfg = manifest["protocol"]
    e,w,_ = collect(out,manifest,"develop",methods)
    folder = out/"development"
    folder.mkdir(exist_ok=True)
    e.to_csv(folder/"episodes.csv",index=False)
    w.to_csv(folder/"windows.csv",index=False)
    # Group means give equal weight to all three human profiles.
    maes = w.groupby(["task","window","candidate","group"]).mae_cm.mean().groupby(level=[0,1,2]).mean()
    alarms = e[e.task=="fixed"].groupby(["candidate","group"]).weight_steady_ever.mean().groupby(level=0).mean()
    rows = []
    for method,param in methods:
        name = method_key(method,param)
        fixed = maes["fixed","entire",name]
        steady_over = max(0.,fixed-maes["fixed","entire","original"]-cfg["steady_mae_allowance_cm"])
        alarm_over = max(0.,alarms[name]-alarms["original"]-cfg["false_alarm_allowance"])
        violation = steady_over/cfg["steady_mae_allowance_cm"] + alarm_over/cfg["false_alarm_allowance"]
        rows.append(dict(method=method,param=param,candidate=name,fixed_mae_cm=fixed,false_alarm_rate=alarms[name],
                         post5_mae_cm=maes["switch","post5",name],violation=violation,feasible=violation<1e-12))
    table = pd.DataFrame(rows)
    table.to_csv(folder/"candidates.csv",index=False)
    chosen = {"original":None}
    feasible = {}
    for method in ("window","changepoint"):
        candidates = table[table.method==method].copy()
        candidates.loc[candidates.feasible,"violation"] = 0.
        best = candidates.sort_values(["violation","post5_mae_cm","param"],ascending=[True,True,False]).iloc[0]
        chosen[method] = int(best.param)
        feasible[method] = bool(best.feasible)
    save(out/"protocol/selection.yaml", dict(methods=chosen, constraints_met=feasible, grid=grid,
         sources_sha256=digest(out/"protocol/sources.yaml"),scoring_sha256=digest(PACKAGE/"scoring.py"),
         grid_sha256=digest(out/"validation/grid.yaml"),candidates_sha256=digest(folder/"candidates.csv")))


def verify_selection(out,manifest):
    frozen = read(out/"protocol/selection.yaml")
    for name,path in (("sources_sha256",out/"protocol/sources.yaml"),("scoring_sha256",PACKAGE/"scoring.py"),
                      ("grid_sha256",out/"validation/grid.yaml"),("candidates_sha256",out/"development/candidates.csv")):
        if frozen[name] != digest(path):
            raise ValueError(f"Frozen selection input changed: {path}")
    if set(manifest["split"]["develop"]) & set(manifest["split"]["evaluate"]):
        raise ValueError("Development and holdout overlap")
