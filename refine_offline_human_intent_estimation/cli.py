"""Command-line lifecycle without simulation initialization."""
from __future__ import annotations

import argparse
import os


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    for command in ('audit','run'):
        p=sub.add_parser(command)
        p.add_argument('--suite',required=True,choices=('simulation_02','real'))
        p.add_argument('--config'); p.add_argument('--smoke',action='store_true')
        if command=='run':
            p.add_argument('--run-id',required=True); p.add_argument('--methods',nargs='+')
            p.add_argument('--workers',type=int); p.add_argument('--resume',action='store_true'); p.add_argument('--frozen')
    for command in ('summarize','verify'):
        p=sub.add_parser(command); p.add_argument('--run',required=True)
        if command=='verify':
            p.add_argument('--workers',type=int,default=4); p.add_argument('--limit',type=int)
    args=parser.parse_args(argv)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ[key]='1'
    from .config import load_config
    from .registry import METHODS
    from .data.datasets import load
    from .evaluation.runner import run,verify
    from .evaluation.reporting import summarize
    if args.command in ('audit','run'):
        cfg=load_config(args.suite,args.config)
        if args.command=='audit':
            datasets,audit,timings,folds=load(cfg,args.smoke)
            print({g:len(es) for g,es in datasets.items()})
            return
        if args.workers is not None:
            if args.workers<1: parser.error('--workers must be positive')
            cfg['workers']=args.workers
        run(cfg,args.run_id,methods=args.methods or METHODS,smoke=args.smoke,resume=args.resume,frozen=args.frozen)
    elif args.command=='summarize': summarize(args.run)
    else:
        if args.workers<1 or (args.limit is not None and args.limit<1): parser.error('workers/limit must be positive')
        print(verify(args.run,workers=args.workers,limit=args.limit))
