"""Frozen, resumable 100-episode velocity weighting experiment protocol."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from .config import ROOT, digest, load_experiment, read_yaml
from .reporting import save_yaml
from .velocity_calibration import GROUPS, prepare_calibration
from .velocity_weighting import MODES, Calibration, VelocityWeightCfg

DEFAULT_OUTPUT = ROOT/'online_human_intent_control/results/velocity_weighting_100_20261119_001'
DEFAULT_HISTORY = ROOT/'online_human_intent_control/results/closed_loop_20261118_wait15_bounded_500'
DEFAULT_TEMPLATE = ROOT/'online_human_intent_control/configs/velocity_weighting_100.yaml'
SMOKE_GROUPS = ('weak',)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def source_manifest():
    paths = set()
    for folder in ('baselines', 'environments', 'online_human_intent_control',
                   'refine_offline_human_intent_estimation', 'utils'):
        paths.update(p for p in (ROOT/folder).rglob('*.py') if 'results' not in p.parts)
    paths.update(ROOT/'scripts'/name for name in ('online_human_intent_eval.py', 'velocity_weighting_suite.py'))
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}


def scenario_config(template, output, mode, group, stage, attempt='attempt_001'):
    cfg = deepcopy(template)
    count, seed = (2, 202699) if stage == 'smoke' else (100, 2027)
    cfg['seed'], cfg['human_group'] = seed, group
    cfg['env_overrides']['env'].update(num_envs=count, episode_length_s=30.)
    cfg['estimator']['method'] = 'bayes_continuous'
    cfg['control']['strategy'] = 'follow'
    cfg['runner'].update(target_episodes=count, first_episode_only=True, archive_profile='weighted',
                         estimator_workers=1 if stage == 'smoke' else 8, max_steps=None,
                         save_rollout=True, render=False)
    cfg['velocity_weighting'].update(mode=mode, calibration_file=str(output/'calibration/model.json'), audit=True)
    cfg['logging'] = {'root_dir': str(output/stage/f'{mode}__{group}'), 'run_name': attempt}
    return cfg


def validate_protocol(template_path, output):
    """Resolve all physical variants without starting a simulator or writing output."""
    template = read_yaml(template_path)
    for mode in MODES:
        values = {**template['velocity_weighting'], 'mode': mode,
                  'calibration_file': str(output/'calibration/model.json')}
        VelocityWeightCfg(**values)
    for group in GROUPS:
        cfg = scenario_config(template, output, 'full', group, 'runs')
        # Calibration is built in a later stage; validate the underlying physics now.
        cfg['velocity_weighting']['calibration_file'] = None
        r = load_experiment(template_path, cfg)
        if (r['policy']['state_predictor']['delay_step'] != 4
                or r['environment']['velocity_interface']['max_velocity'] != 0
                or abs(r['step_dt']-1/60) > 1e-12):
            raise ValueError('Protocol requires four-step delay, no cumulative speed cap, and 60 Hz')
    model = output/'calibration/model.json'
    if model.exists():
        for mode in MODES:
            load_experiment(template_path, scenario_config(template, output, mode, 'middle', 'runs'))
    return template


def initialize(output, template_path, history, resume):
    template = validate_protocol(template_path, output)
    sources = source_manifest()
    base = load_experiment(template_path)
    inputs = {str(template_path): digest(template_path),
              **{v['path']: v['sha256'] for v in base['sources'].values()}}
    frozen = base['estimator_source']
    inputs.update({frozen['source_file']: frozen['sha256'], frozen['source_config_file']: frozen['source_config_sha256']})
    identity = dict(schema_version=1, template=template, historical_source=str(history),
                    source_sha256=sources, input_sha256=inputs)
    manifest_path = output/'protocol/manifest.yaml'
    if output.exists():
        if not resume:
            raise FileExistsError(f'Refusing to overwrite {output}; use a new run ID or explicit --resume')
        manifest = read_yaml(manifest_path)
        if manifest['identity'] != identity:
            raise ValueError('Frozen configuration/source differs; use a new run ID')
        return template, manifest
    output.mkdir(parents=True, exist_ok=False)
    for name in ('protocol', 'console', 'smoke', 'runs', 'comparison'):
        (output/name).mkdir()
    snapshot = output/'protocol/source'
    for name in sources:
        dest = snapshot/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/name, dest)
    for i, path in enumerate(inputs):
        shutil.copy2(path, output/'protocol'/f'input_{i:02d}_{Path(path).name}')
    manifest = dict(identity=identity, created_utc=datetime.now(timezone.utc).isoformat(),
                    bootstrap_replicates=2000, comparison_seed=2027, smoke_seed=202699,
                    groups=list(GROUPS), modes=list(MODES), comparison_episodes_per_group=100,
                    smoke_groups=list(SMOKE_GROUPS),
                    smoke_episodes_per_group=2, windows_s=[[0,5],[0,30],[25,30]],
                    inference='single-seed exploratory, independent episode bootstrap, no strict pairing',
                    runtime_environment={key:os.environ.get(key) for key in
                        ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','ACADOS_SOURCE_DIR','LD_LIBRARY_PATH')},
                    calibration_sha256=None, scenarios={})
    save_yaml(manifest, manifest_path)
    return template, manifest


def verify_calibration(output, history, manifest):
    path = output/'calibration/model.json'
    model = Calibration(path)
    data = json.loads(path.read_text())
    for source, sha in data['sources'].items():
        p = Path(source)
        if not p.is_relative_to(history) or digest(p) != sha:
            raise ValueError(f'Historical calibration provenance mismatch: {p}')
    if digest(output/'calibration/split.yaml') != data['split_sha256']:
        raise ValueError('Calibration episode split changed')
    previous = manifest['calibration_sha256']
    if previous is not None and previous != model.sha256:
        raise ValueError('Calibration model changed after freezing')
    manifest['calibration_sha256'] = model.sha256
    save_yaml(manifest, output/'protocol/manifest.yaml')


def run_stage(stage, template_path, template, output, manifest, retry):
    for mode in MODES:
        for group in (SMOKE_GROUPS if stage == 'smoke' else GROUPS):
            key = f'{stage}/{mode}__{group}'
            scenario = manifest['scenarios'].setdefault(key, {'attempts': []})
            attempts = scenario['attempts']
            if attempts:
                last = attempts[-1]
                directory = output/last['directory']
                status_path = directory/'run_status.yaml'
                status = read_yaml(status_path) if status_path.exists() else {}
                expected = load_experiment(template_path, scenario_config(
                    template, output, mode, group, stage, directory.name))
                if (directory/'resolved_config.yaml').exists():
                    if read_yaml(directory/'resolved_config.yaml') != expected:
                        # Runner receives the saved normalized YAML as its input_config.
                        saved = read_yaml(directory/'resolved_config.yaml')
                        for field in ('experiment','environment','policy','estimator_spec','sources','estimator_source'):
                            if saved[field] != expected[field]:
                                raise ValueError(f'Existing scenario {key} differs in {field}')
                if status.get('status') == 'complete' and status.get('completed_episodes') == expected['experiment']['runner']['target_episodes']:
                    audit = read_yaml(directory/'command_audit.yaml')
                    if not audit['history_preserved'] or max(audit['max_command_error'],audit['max_delay_error']) > 1e-6:
                        raise ValueError(f'Invalid completed command audit: {key}')
                    if not (directory/'rollout.npz').is_file():
                        raise FileNotFoundError(f'Missing archive for {key}')
                    last.update(status='complete', completed_episodes=status['completed_episodes'])
                    print(f'[velocity-suite] already complete {key}', flush=True)
                    continue
                if not retry:
                    raise RuntimeError(f'{key} has an incomplete/failed attempt; --retry-failed retains it and uses a new attempt')
            if shutil.disk_usage(output).free < 512*1024**2:
                raise OSError('Less than 512 MiB free; existing results retained')
            name = f'attempt_{len(attempts)+1:03d}'
            cfg = scenario_config(template, output, mode, group, stage, name)
            resolved = load_experiment(template_path, cfg)
            directory = output/stage/f'{mode}__{group}'/name
            config_path = output/'protocol'/f'{stage}_{mode}__{group}_{name}.yaml'
            save_yaml(resolved['experiment'], config_path)
            record = dict(directory=str(directory.relative_to(output)), status='running',
                          started_utc=datetime.now(timezone.utc).isoformat(),
                          configuration_sha256=fingerprint(resolved['experiment']),
                          source_sha256=fingerprint(manifest['identity']['source_sha256']))
            attempts.append(record)
            save_yaml(manifest, output/'protocol/manifest.yaml')
            print(f'[velocity-suite] starting {key}/{name}', flush=True)
            started = time.perf_counter()
            log_path = output/'console'/f'{stage}_{mode}__{group}_{name}.log'
            with log_path.open('x') as log:
                result = subprocess.run([sys.executable,'-B',str(ROOT/'scripts/online_human_intent_eval.py'),
                    '--config',str(config_path),'--headless'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                    env={**os.environ,'PYTHONUNBUFFERED':'1'})
            status_path = directory/'run_status.yaml'
            status = read_yaml(status_path) if status_path.exists() else {'status':'failed_without_status'}
            record.update(**status, returncode=result.returncode, wall_seconds=time.perf_counter()-started)
            save_yaml(manifest, output/'protocol/manifest.yaml')
            if result.returncode or status.get('status') != 'complete' or status.get('completed_episodes') != cfg['runner']['target_episodes']:
                raise RuntimeError(f'{key} failed; see {log_path}. Raw data and attempt retained.')
            if source_manifest() != manifest['identity']['source_sha256']:
                raise RuntimeError('Source changed during a simulation; no further runs started')
            print(f'[velocity-suite] complete {key}, {record["wall_seconds"]:.1f}s',flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=DEFAULT_TEMPLATE)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--historical-source',type=Path,default=DEFAULT_HISTORY)
    parser.add_argument('--stage',choices=('all','calibrate','smoke','runs','analyze'),default='all')
    parser.add_argument('--validate-only',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--retry-failed',action='store_true')
    args = parser.parse_args(argv)
    output, history, config = args.output.resolve(), args.historical_source.resolve(), args.config.resolve()
    if args.validate_only:
        validate_protocol(config,output)
        print('Validated seven schedules: 14 weak smoke + 2,100 comparison episodes across three human groups; no simulator started.')
        return
    if args.stage == 'analyze':
        from .velocity_comparison import compare_velocity_suite
        compare_velocity_suite(output)
        return
    template, manifest = initialize(output,config,history,args.resume)
    model = output/'calibration/model.json'
    if args.stage in ('all','calibrate') and not model.exists():
        attempts = output/'protocol/calibration_attempts'
        attempts.mkdir(exist_ok=True)
        attempt = attempts/f'attempt_{len(list(attempts.iterdir()))+1:03d}'
        attempt.mkdir()
        try:
            prepare_calibration(history,attempt)
        except BaseException:
            (attempt/'error_traceback.txt').write_text(traceback.format_exc(),encoding='utf-8')
            raise
        for folder in ('calibration','diagnostics'):
            if (output/folder).exists():
                raise FileExistsError(f'Refusing to overwrite {output/folder}')
            shutil.move(str(attempt/folder),str(output/folder))
        save_yaml({'status':'complete'},attempt/'status.yaml')
    verify_calibration(output,history,manifest)
    if args.stage in ('all','smoke'):
        run_stage('smoke',config,template,output,manifest,args.retry_failed)
    if args.stage in ('all','runs'):
        # One human group exercises all seven schedules before comparison.
        for mode in MODES:
            for group in SMOKE_GROUPS:
                attempts = manifest['scenarios'].get(f'smoke/{mode}__{group}',{}).get('attempts',[])
                if not attempts or attempts[-1].get('status') != 'complete':
                    raise RuntimeError('All seven weak smoke groups must pass before the 100-episode comparison')
        run_stage('runs',config,template,output,manifest,args.retry_failed)
        from .velocity_comparison import compare_velocity_suite
        compare_velocity_suite(output)

