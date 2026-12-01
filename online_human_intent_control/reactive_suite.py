"""Matched reactive/measured follow comparison, 500 first episodes per cell."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
from itertools import product
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .config import ROOT, load_experiment, read_yaml
from .raw_velocity_suite import GROUPS, HISTORY
from .reporting import save_yaml
from .velocity_audit import audit_velocity_archive, file_digest
from .velocity_suite import source_manifest

RESULTS = ROOT / 'online_human_intent_control/results'
RAW_HISTORY = RESULTS / 'raw_velocity_500_alpha03_20261119_001'
TEMPLATE = ROOT / 'online_human_intent_control/configs/raw_velocity_500_alpha03.yaml'
DEFAULT_OUTPUT = RESULTS / 'reactive_follow_500_20261201_001'
METHODS = ('window_average', 'bayes_continuous')
WEIGHTS = ('full', 'raw')


def cell_id(controller, estimator, weight, group):
    return '__'.join((controller, estimator, weight, group))


def archive_source(controller, estimator, weight, group):
    if controller == 'reactive' or (estimator == 'window_average' and weight == 'raw'):
        return None
    if weight == 'full':
        return HISTORY/'runs'/f'{estimator}__follow__{group}'
    attempts = read_yaml(RAW_HISTORY/'protocol/manifest.yaml')['scenarios'][f'runs/raw__{group}']['attempts']
    if attempts[-1]['status'] != 'complete':
        raise ValueError('Historical raw run incomplete')
    return RAW_HISTORY/attempts[-1]['directory']


def scenario(controller, estimator, weight, group, output, attempt='attempt_001'):
    template = read_yaml(TEMPLATE)
    template.update(human_group=group)
    template['policy_overrides']['human_motion']['enabled'] = controller == 'measured'
    template['estimator']['method'] = estimator
    template['velocity_weighting'].update(mode=weight, c_full=.6 if weight == 'raw' else 1.)
    template['runner']['estimator_workers'] = 1 if estimator == 'window_average' else 8
    key = cell_id(controller, estimator, weight, group)
    template['logging'] = dict(root_dir=str(output/'runs'/key), run_name=attempt)
    return load_experiment(TEMPLATE, template)


def validated_matrix(output):
    cells, inputs = {}, {str(TEMPLATE): file_digest(TEMPLATE)}
    for ctrl, est, weight, group in product(('reactive', 'measured'), METHODS, WEIGHTS, GROUPS):
        source = archive_source(ctrl, est, weight, group)
        resolved = scenario(ctrl, est, weight, group, output)
        baseline = read_yaml(HISTORY/'runs'/f'{est}__follow__{group}'/'resolved_config.yaml')
        expected_policy = deepcopy(baseline['policy'])
        expected_policy['human_motion']['enabled'] = ctrl == 'measured'
        if resolved['policy'] != expected_policy:
            raise ValueError('Controller differs beyond human_motion switch')
        for field in ('environment','estimator_spec','hover','control','step_dt','estimator_source'):
            if json.loads(json.dumps(resolved[field])) != baseline[field]:
                raise ValueError(f'{group}/{est}: baseline differs in {field}')
        experiment = resolved['experiment']
        if (experiment['seed'], experiment['runner']['target_episodes'], experiment['runner']['first_episode_only'],
            experiment['control']['strategy']) != (2026, 500, True, 'follow'):
            raise ValueError('Unexpected cohort or reference protocol')
        for data in resolved['sources'].values():
            inputs[data['path']] = data['sha256']
        frozen = resolved['estimator_source']
        inputs.update({frozen['source_file']:frozen['sha256'], frozen['source_config_file']:frozen['source_config_sha256']})
        row = dict(controller=ctrl, estimator=est, weight=weight, group=group, historical=bool(source))
        if source:
            saved = read_yaml(source/'resolved_config.yaml')
            old_exp = saved['experiment']
            if (old_exp['seed'] != 2026 or old_exp['human_group'] != group
                    or old_exp['runner']['target_episodes'] != 500 or not old_exp['runner']['first_episode_only']
                    or saved['environment'] != baseline['environment'] or saved['policy'] != expected_policy
                    or saved['estimator_source'] != baseline['estimator_source'] or saved['control'] != baseline['control']):
                raise ValueError(f'Historical source differs: {source}')
            if old_exp.get('velocity_weighting',{'mode':'full'})['mode'] != weight:
                raise ValueError(f'Incorrect historical weight: {source}')
            if weight == 'raw' and old_exp['velocity_weighting'] != experiment['velocity_weighting']:
                raise ValueError(f'Historical schedule differs: {source}')
            status = read_yaml(source/'run_status.yaml')
            if status['status'] != 'complete' or status['completed_episodes'] != 500:
                raise ValueError(f'Historical run incomplete: {source}')
            row.update(directory=str(source), archive_sha256=file_digest(source/'rollout.npz'))
        cells[cell_id(ctrl, est, weight, group)] = row
    return cells, inputs


def checkpoint(manifest, path):
    tmp = path.with_suffix('.tmp')
    save_yaml(manifest, tmp)
    tmp.replace(path)


def initialize(output, resume):
    cells, inputs = validated_matrix(output)
    runtime = source_manifest()
    # Reports can be rebuilt independently of the pinned simulation sources.
    runtime.pop('online_human_intent_control/reactive_report.py', None)
    identity = dict(cells=cells, inputs=inputs, runtime=runtime)
    path = output/'protocol/manifest.yaml'
    if path.exists():
        if not resume:
            raise FileExistsError(f'{output} exists; use --resume or a new run ID')
        manifest = read_yaml(path)
        if identity != manifest['identity']:
            raise ValueError('Frozen inputs, historical archives or runtime changed')
        return manifest
    if any(p.name != '.suite.lock' for p in output.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {output}')
    for name in ('protocol', 'console', 'runs'):
        (output/name).mkdir()
    for name in runtime:
        dst = output/'protocol/source'/name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/name, dst)
    for i,name in enumerate(inputs):
        shutil.copy2(name, output/'protocol'/f'input_{i:02d}_{Path(name).name}')
    manifest = dict(identity=identity, attempts={}, status='running', planned_new_episodes=7500,
                    smoke_episodes=0, created_utc=datetime.now(timezone.utc).isoformat())
    checkpoint(manifest, path)
    return manifest


def evaluate(output, manifest, retry):
    path = output/'protocol/manifest.yaml'
    for key, row in manifest['identity']['cells'].items():
        if row['historical']:
            continue
        attempts = manifest['attempts'].setdefault(key, [])
        if attempts and attempts[-1]['status'] == 'complete':
            directory = output/attempts[-1]['directory']
            audit = read_yaml(directory/'archive_audit.yaml')
            if audit['status'] != 'passed' or file_digest(directory/'rollout.npz') != audit['archive_sha256']:
                raise ValueError(f'{key}: archived result changed')
            continue
        if attempts and not retry:
            raise RuntimeError(f'{key} incomplete; use --resume --retry-failed to preserve the attempt')
        for name, expected in manifest['identity']['runtime'].items():
            if file_digest(ROOT/name) != expected:
                raise RuntimeError(f'Runtime changed: {name}')
        for name, expected in manifest['identity']['inputs'].items():
            if file_digest(Path(name)) != expected:
                raise RuntimeError(f'Input changed: {name}')
        attempt = f'attempt_{len(attempts)+1:03d}'
        resolved = scenario(row['controller'],row['estimator'],row['weight'],row['group'],output,attempt)
        directory = Path('runs')/key/attempt
        record = dict(directory=str(directory), status='running')
        attempts.append(record)
        manifest['status'] = 'running'
        checkpoint(manifest,path)
        cfg_path = output/'protocol'/f'{key}_{attempt}.yaml'
        save_yaml(resolved['experiment'],cfg_path)
        print(f'[reactive] starting {key}/{attempt}',flush=True)
        try:
            with (output/'console'/f'{key}_{attempt}.log').open('x') as log:
                subprocess.run([sys.executable,'-B',str(ROOT/'scripts/online_human_intent_eval.py'),
                                '--config',str(cfg_path),'--headless'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                               env={**os.environ,'PYTHONUNBUFFERED':'1'},check=True)
            status = read_yaml(output/directory/'run_status.yaml')
            if status['status'] != 'complete' or status['completed_episodes'] != 500:
                raise ValueError(f'{key}: incomplete cohort')
            audit = audit_velocity_archive(output/directory)
            save_yaml(audit, output/directory/'archive_audit.yaml')
            record.update(status='complete', first_episodes=audit['first_episodes'],archive_sha256=audit['archive_sha256'])
        except BaseException as exc:
            record.update(status='failed',error=str(exc))
            manifest['status']='failed'
            raise
        finally:
            checkpoint(manifest,path)
        print(f'[reactive] audited {key}: 500 first episodes',flush=True)
    manifest['status']='simulations_complete'
    checkpoint(manifest,path)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('validate','runs','report','all'), default='all')
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--retry-failed',action='store_true')
    args=parser.parse_args(argv)
    output=args.output.resolve()
    if args.stage=='validate':
        cells,_=validated_matrix(output)
        print(f'{len(cells)} matched cells: 15 new, 9 historical, seed 2026')
        return
    if args.stage=='report' and not (output/'protocol/manifest.yaml').exists():
        raise FileNotFoundError('No saved experiment manifest')
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.suite.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage in ('runs','all'):
            evaluate(output, initialize(output,args.resume), args.retry_failed)
        if args.stage in ('report','all'):
            from .reactive_report import generate
            generate(output)


if __name__=='__main__':
    main()
