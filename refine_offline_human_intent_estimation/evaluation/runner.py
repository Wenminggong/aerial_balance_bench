"""Independent experiment lifecycle: select, freeze, replay, archive, report."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
from importlib.metadata import version
import multiprocessing
from pathlib import Path
import platform
import sys
import time
import numpy as np
import scipy
import yaml

from ..config import ROOT
from ..data.datasets import load, subset
from ..registry import METHODS, POSITION, RLS, BAYES, ABLATIONS, variants, ablation
from .artifacts import json_write, yaml_write, write_csv, digest, source_digest, save_prediction, read_prediction
from .selection import select_positions_rls, select_bayesian
from .replay import replay
from .reporting import summarize
from .metrics import trial_metrics, summaries


def prediction_task(task):
    path, group, episode, timing, method, variant, spec, fold = task
    if Path(path).exists():
        data=read_prediction(path)
        if str(data['spec_json']) != json.dumps(spec,sort_keys=True) or int(data['fold']) != fold:
            raise ValueError('Existing prediction configuration mismatch')
        return path
    result=replay([episode],method,spec)
    single={k:v[:len(episode.values),0] for k,v in result.items()}
    save_prediction(path,single,episode,timing,method,variant,spec,fold)
    return path


def evaluate_partition(directory, datasets, timings, specs, fold, methods, executor):
    for method in methods:
        for variant in variants(method):
            spec=specs[method+'/'+variant]
            variants_to_run=(variant, *ABLATIONS) if method in RLS else (variant,)
            for v in variants_to_run:
                setting=ablation(spec,v) if method in RLS else spec
                base=directory/'methods'/method/v
                for group,episodes in datasets.items():
                    if method in BAYES:
                        tasks=[(str(base/group/'predictions'/f'{e.env_id:04d}_{e.episode_id}.npz'),group,e,
                                timings[group,e.env_id],method,v,setting,fold) for e in episodes]
                        iterator=map(prediction_task,tasks) if executor is None else executor.map(prediction_task,tasks,chunksize=1)
                        for i,_ in enumerate(iterator,1):
                            if i % max(1,len(tasks)//10)==0:
                                print(f'{method}/{v}/{group}: archived {i}/{len(tasks)}',flush=True)
                    else:
                        missing=[e for e in episodes if not (base/group/'predictions'/f'{e.env_id:04d}_{e.episode_id}.npz').exists()]
                        if not missing: continue
                        result=replay(missing,method,setting)
                        for i,e in enumerate(missing):
                            single={k:a[:len(e.values),i] for k,a in result.items()}
                            save_prediction(base/group/'predictions'/f'{e.env_id:04d}_{e.episode_id}.npz',
                                            single,e,timings[group,e.env_id],method,v,setting,fold)
                        print(f'{method}/{v}/{group}: archived {len(missing)} episodes',flush=True)


def run(cfg, run_id, *, methods=METHODS, smoke=False, resume=False, frozen=None):
    if not run_id or Path(run_id).name != run_id or run_id in ('.','..'):
        raise ValueError('run-id must be one directory name')
    methods=tuple(methods)
    if not methods or set(methods)-set(METHODS) or len(set(methods)) != len(methods):
        raise ValueError('Unknown/duplicate/empty method list')
    directory=ROOT/'results'/cfg['suite']/run_id
    if directory.exists() and not resume:
        raise FileExistsError(f'{directory}; use a new run-id or --resume')
    datasets,audit,timings,folds=load(cfg,smoke)
    identity={'config':{k:v for k,v in cfg.items() if k!='workers'}, 'smoke':smoke,
              'methods':list(methods),'data_digest':digest(audit),'source_digest':source_digest(),'folds':folds}
    if directory.exists():
        manifest=json.loads((directory/'manifest.json').read_text())
        if manifest['identity'] != identity:
            raise ValueError('Resume requires unchanged source, data, configuration and splits')
        if manifest['status']=='complete':
            print(f'Already complete: {directory}',flush=True)
            return directory
    else:
        directory.mkdir(parents=True)
        manifest={'status':'running','smoke':smoke,'identity':identity,
                  'started_utc':datetime.now(timezone.utc).isoformat(),'python':platform.python_version(),
                  'numpy':np.__version__,'scipy':scipy.__version__,'command_suite':cfg['suite'],
                  'command':list(getattr(sys,'orig_argv',[sys.executable,*sys.argv])),
                  'working_directory':str(Path.cwd()),
                  'dependencies':{name:version(name) for name in ('numpy','scipy','PyYAML','matplotlib')}}
        json_write(directory/'manifest.json',manifest)
        json_write(directory/'data_audit.json',audit)
        json_write(directory/'splits.json',folds)
        yaml_write(directory/'resolved_config.yaml',cfg)
    selection_path=directory/'selection.json'
    state=json.loads(selection_path.read_text()) if selection_path.exists() else {'folds':{},'scores':[]}
    if frozen:
        frozen=Path(frozen)
        source=json.loads((frozen/'manifest.json').read_text())
        for key in ('config','smoke','methods','data_digest','folds'):
            if source['identity'][key] != identity[key]:
                raise ValueError(f'Frozen run differs in {key}')
        if source['status']!='complete':
            raise ValueError('Frozen source is incomplete')
        state=json.loads((frozen/'selection.json').read_text())
        manifest['frozen_source']=str(frozen.resolve())
        json_write(selection_path,state)
    started=time.monotonic()
    manifest['status']='running'; manifest.pop('error',None)
    json_write(directory/'manifest.json',manifest)
    try:
        with ProcessPoolExecutor(max_workers=cfg['workers'],mp_context=multiprocessing.get_context('fork')) as executor:
            partitions=[(str(f['fold']),subset(datasets,f,'train'),subset(datasets,f,'test'),f['fold']) for f in folds]
            if cfg['suite']=='real':
                partitions.append(('final',datasets,None,-1))
            for key,train,test,fold in partitions:
                print(f'Partition {key}: select/freeze',flush=True)
                specs=state['folds'].setdefault(key,{})
                if any(m in POSITION+RLS for m in methods) and not all(m+'/full' in specs for m in methods if m in POSITION+RLS):
                    base,rows=select_positions_rls(train,cfg,methods)
                    specs.update(base)
                    state['scores'].extend({**r,'fold':key} for r in rows)
                    json_write(selection_path,state)
                def checkpoint(chosen,rows):
                    specs.update(chosen)
                    state['scores'].extend({**r,'fold':key} for r in rows)
                    json_write(selection_path,state)
                if any(m in BAYES for m in methods):
                    select_bayesian(train,cfg,methods,executor,existing=specs,checkpoint=checkpoint)
                if test is not None:
                    evaluate_partition(directory,test,timings,specs,fold,methods,executor)
        for method in methods:
            for variant in variants(method):
                base=directory/'methods'/method/variant
                yaml_write(base/'selected_configs.yaml',{k:v[method+'/'+variant] for k,v in state['folds'].items() if k!='final'})
                if 'final' in state['folds']:
                    yaml_write(base/'final_config.yaml',state['folds']['final'][method+'/'+variant])
                write_csv(base/'selection_scores.csv',[r for r in state['scores'] if (r['method'],r['variant'])==(method,variant)])
                if method in RLS:
                    for name in ABLATIONS:
                        target=directory/'methods'/method/name
                        yaml_write(target/'selected_configs.yaml',{k:ablation(v[method+'/'+variant],name)
                                   for k,v in state['folds'].items() if k!='final'})
                        if 'final' in state['folds']:
                            yaml_write(target/'final_config.yaml',ablation(state['folds']['final'][method+'/'+variant],name))
        # Require complete method/variant/episode coverage before making a report.
        expected=0
        for f in folds:
            count=sum(len(es) for es in subset(datasets,f,'test').values())
            expected+=count*sum(len(variants(m))+(len(ABLATIONS) if m in RLS else 0) for m in methods)
        actual=len(list((directory/'methods').glob('*/*/*/predictions/*.npz')))
        if actual!=expected:
            raise AssertionError(f'Incomplete predictions: {actual} != {expected}')
        manifest.update(status='complete',prediction_archives=actual,elapsed_seconds=time.monotonic()-started,
                        completed_utc=datetime.now(timezone.utc).isoformat())
        json_write(directory/'manifest.json',manifest)
        summarize(directory)
        print(f'Completed {directory}',flush=True)
    except BaseException as exc:
        manifest.update(status='failed',error=f'{type(exc).__name__}: {exc}',elapsed_seconds=time.monotonic()-started)
        json_write(directory/'manifest.json',manifest)
        raise
    return directory


def verify_task(task):
    path,episode,method,spec=task
    old=read_prediction(path)
    result=replay([episode],method,spec)
    maximum=0.
    for key,value in result.items():
        actual=value[:len(episode.values),0]
        np.testing.assert_allclose(actual,old[key],rtol=1e-12,atol=1e-12,equal_nan=True,err_msg=f'{path}: {key}')
        if actual.dtype.kind=='f':
            finite=np.isfinite(actual)&np.isfinite(old[key])
            if finite.any(): maximum=max(maximum,float(np.max(np.abs(actual[finite]-old[key][finite]))))
    return maximum


def verify(directory, *, workers=4, limit=None):
    import csv
    directory=Path(directory)
    cfg=yaml.safe_load((directory/'resolved_config.yaml').read_text())
    manifest=json.loads((directory/'manifest.json').read_text())
    if manifest['status']!='complete': raise ValueError('Only complete runs can be verified')
    datasets,audit,timings,folds=load(cfg,manifest['smoke'])
    if digest(audit)!=manifest['identity']['data_digest']: raise AssertionError('Raw inputs changed')
    by_id={(g,e.env_id,e.episode_id):e for g,es in datasets.items() for e in es}
    paths=sorted((directory/'methods').glob('*/*/*/predictions/*.npz'))
    tasks=[]; rows=[]
    for path in paths:
        data=read_prediction(path); group=path.parents[1].name
        rows.extend(trial_metrics(data,group))
        tasks.append((str(path),by_id[group,int(data['env_id']),int(data['episode_id'])],
                      str(data['method']),json.loads(str(data['spec_json']))))
        for key,value in timings[group,int(data['env_id'])].items():
            np.testing.assert_array_equal(value,data[key])
    fresh,_=summaries(rows,cfg)
    saved=list(csv.DictReader((directory/'comparison'/'metrics.csv').open()))
    index={(r['group'],r['method'],r['variant'],r['window'],r['metric']):r for r in fresh}
    for old in saved:
        new=index[tuple(old[k] for k in ('group','method','variant','window','metric'))]
        for field in ('mean','std','ci_low','ci_high','n_episodes','n_valid'):
            np.testing.assert_allclose(float(old[field]),new[field],rtol=1e-12,atol=1e-12,equal_nan=True)
    selected=tasks if limit is None else tasks[:limit]
    maximum=0.
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork')) as executor:
        for i,error in enumerate(executor.map(verify_task,selected,chunksize=1),1):
            maximum=max(maximum,error)
            if i%max(1,len(selected)//20)==0: print(f'Verified {i}/{len(selected)} prediction archives',flush=True)
    result={'status':'passed','all_metrics_recomputed':True,'archives':len(paths),
            'replayed_archives':len(selected),'full_replay':limit is None,'maximum_array_difference':maximum,
            'input_digest':digest(audit),'source_digest':source_digest()}
    json_write(directory/'verification.json',result)
    return result
