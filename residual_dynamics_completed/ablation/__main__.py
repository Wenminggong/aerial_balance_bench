"""Run the fixed Structured/MLP training-objective ablation in isolation."""
from __future__ import annotations
import argparse
import copy
import fcntl
import subprocess
import sys
import traceback
from pathlib import Path

from ..config import configuration
from ..data import make_store, evaluation_references, window_hash
from .protocol import (MODELS, SEEDS, VARIANTS, ROOT, BASE, experiment_path, check_experiment,
    tasks, run_path, prepare, read, write, refresh_registry, checked_summary, digest)


def train_one(exp, model, variant, seed, resume):
    from .trainer import fit
    p=check_experiment(exp)
    run=run_path(exp,model,variant,seed)
    if (run/"summary.json").exists():
        checked_summary(run)
        return
    run.mkdir(parents=True,exist_ok=True)
    with (run/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg=copy.deepcopy(configuration());cfg["seed"]=seed
        if not VARIANTS[variant][1]:
            for stage in cfg["stages"]:
                stage["rollout_weight"]=0
        train_store,val_store=make_store("train",33),make_store("validation",33)
        refs=evaluation_references(val_store,512)
        metadata={"model":model,"variant":variant,"seed":seed,
                  "experiment_protocol_hash":digest(p),"dataset_hash":p["dataset_hash"],
                  "sources":p["sources"],"environment":p["environment"],
                  "integral_enabled":VARIANTS[variant][0],"rollout_enabled":VARIANTS[variant][1],
                  "train_window_hash":window_hash(train_store,train_store.references),
                  "validation_window_hash":window_hash(val_store,refs),
                  "initialization":"from_scratch; original model initialization"}
        try:
            fit(model,variant,cfg,run,metadata,train_store,val_store,refs,resume=resume)
        except BaseException as exc:
            write(run/"failure.json",{"type":type(exc).__name__,"error":str(exc),"traceback":traceback.format_exc()})
            raise


def train_tasks(exp,args):
    check_experiment(exp)
    for m,v,s in tasks():
        if args.model not in ("all",m) or args.variant not in ("all",v) or args.seed not in (None,s):
            continue
        run=run_path(exp,m,v,s)
        if (run/"summary.json").exists():
            checked_summary(run)
            continue
        run.mkdir(parents=True,exist_ok=True)
        cmd=[sys.executable,"-u","-m","residual_dynamics_completed.ablation","_train_one",
             "--experiment",str(exp),"--model",m,"--variant",v,"--seed",str(s)]
        if args.resume:
            cmd.append("--resume")
        print(f"TRAIN {m} {v} seed={s}",flush=True)
        with (run/"train.log").open("a") as log:
            completed=subprocess.run(cmd,cwd=ROOT.parent,stdout=log,stderr=subprocess.STDOUT)
        refresh_registry(exp)
        if completed.returncode:
            if not (run/"failure.json").exists():
                write(run/"failure.json",{"type":"ProcessExit","returncode":completed.returncode})
            raise RuntimeError(f"Training failed: {run}; inspect train.log")
        summary=checked_summary(run)
        print(f"DONE {m} {v} seed={s}: val={summary['best_validation_score']:.8f}, {summary['elapsed_s']:.1f}s",flush=True)


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("command",choices=("prepare","train","evaluate","report","verify","status","run","_train_one"))
    parser.add_argument("--experiment",type=Path)
    parser.add_argument("--model",choices=(*MODELS,"all"),default="all")
    parser.add_argument("--variant",choices=(*VARIANTS,"all"),default="all")
    parser.add_argument("--seed",type=int,choices=SEEDS)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    exp=(args.experiment or experiment_path()).resolve()
    if not exp.is_relative_to(BASE.resolve()):
        parser.error("Experiment must be under the isolated training_objective_ablation directory")
    if args.command=="run" and (args.model!="all" or args.variant!="all" or args.seed is not None):
        parser.error("run executes the complete matrix; use train for task selection")
    if args.command in ("prepare","run"):
        prepare(exp)
    elif not (exp/"protocol.json").exists():
        parser.error(f"Experiment not prepared: {exp}")
    if args.command=="_train_one":
        if args.model=="all" or args.variant=="all" or args.seed is None:
            parser.error("Internal worker requires an exact task")
        train_one(exp,args.model,args.variant,args.seed,args.resume)
    if args.command in ("train","run"):
        train_tasks(exp,args)
    if args.command in ("evaluate","run"):
        from .evaluation import evaluate
        evaluate(exp)
    if args.command in ("report","run"):
        check_experiment(exp)
        from .reporting import report
        report(exp)
    if args.command in ("verify","run"):
        from .verification import verify
        verify(exp)
    if args.command=="status":
        for entry in refresh_registry(exp):
            print(f"{entry['model']:10} {entry['variant']:30} seed={entry['seed']:2} {entry['status']}")


if __name__=="__main__":
    main()
