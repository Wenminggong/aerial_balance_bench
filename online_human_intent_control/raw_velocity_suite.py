"""Evaluate raw variance-threshold weighting with the comprehensive 500-episode protocol."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .config import ROOT, digest, load_experiment, read_yaml
from .reporting import save_yaml
from .velocity_audit import audit_velocity_archive
from .velocity_suite import source_manifest

GROUPS = ('weak', 'middle', 'strong')
DEFAULT_TEMPLATE = ROOT/'online_human_intent_control/configs/raw_velocity_500.yaml'
DEFAULT_OUTPUT = ROOT/'online_human_intent_control/results/raw_velocity_500_20261119_001'
HISTORY = ROOT/'online_human_intent_control/results/closed_loop_20261118_wait15_bounded_500'
COMPREHENSIVE = ROOT/'online_human_intent_control/results/comprehensive_20261118'


def sources():
    result = source_manifest()
    for name in ('raw_velocity_suite.py', 'compare_human_intent_control.py'):
        path = ROOT/'scripts'/name
        result[str(path.relative_to(ROOT))] = digest(path)
    return result


def scenario(template, output, group, stage, attempt):
    cfg = deepcopy(template)
    count, seed = (2, 202699) if stage == 'smoke' else (500, 2026)
    cfg.update(human_group=group, seed=seed)
    cfg['env_overrides']['env']['num_envs'] = count
    cfg['runner'].update(target_episodes=count, estimator_workers=1 if stage == 'smoke' else 8)
    cfg['logging'] = dict(root_dir=str(output/stage/f'raw__{group}'), run_name=attempt)
    return cfg


def validate(template_path, output):
    template = read_yaml(template_path)
    for group in GROUPS:
        resolved = load_experiment(template_path, scenario(template, output, group, 'runs', 'attempt_001'))
        baseline = read_yaml(HISTORY/'runs'/f'bayes_continuous__follow__{group}'/'resolved_config.yaml')
        for key in ('environment', 'policy', 'control', 'hover', 'estimator_spec', 'step_dt'):
            if json.loads(json.dumps(resolved[key])) != baseline[key]:
                raise ValueError(f'{group}: {key} differs from original comprehensive baseline')
        exp = resolved['experiment']
        w = exp['velocity_weighting']
        if (w['mode'], w['c_full'], w['smoothing_seconds']) != ('raw', .6, .75):
            raise ValueError('Expected raw, c_full=0.6, smoothing=0.75 s')
        if w['calibration_file'] is not None or not w['audit']:
            raise ValueError('Raw requires no calibration and an enabled command audit')
        if (exp['seed'] != 2026 or exp['runner']['target_episodes'] != 500
                or not exp['runner']['first_episode_only'] or exp['runner']['archive_profile'] != 'weighted'):
            raise ValueError('Expected 500 initial episodes, seed 2026, weighted archive')
        for key in ('source_file', 'sha256', 'source_config_file', 'source_config_sha256', 'spec'):
            if resolved['estimator_source'][key] != baseline['estimator_source'][key]:
                raise ValueError('Estimator differs from the frozen comprehensive baseline')
    return template


def initialize(template_path, output, resume, *, skip_smoke=False):
    template = validate(template_path, output)
    resolved = load_experiment(template_path)
    inputs = {str(template_path): digest(template_path),
              **{v['path']: v['sha256'] for v in resolved['sources'].values()}}
    frozen = resolved['estimator_source']
    inputs.update({frozen['source_file']: frozen['sha256'], frozen['source_config_file']: frozen['source_config_sha256']})
    identity = dict(template=template, source_sha256=sources(), input_sha256=inputs)
    path = output/'protocol/manifest.yaml'
    if output.exists():
        if not resume:
            raise FileExistsError(f'Refusing to overwrite {output}; use --resume or a new output directory')
        manifest = read_yaml(path)
        if manifest['identity'] != identity:
            raise ValueError('Frozen source/configuration changed; use a new run ID')
        if manifest['protocol'].get('skip_smoke', False) != skip_smoke:
            raise ValueError('Smoke selection differs from the frozen protocol')
        return template, manifest
    output.mkdir(parents=True, exist_ok=False)
    for folder in ('protocol', 'console', 'smoke', 'runs', 'comparison'):
        (output/folder).mkdir()
    for name in identity['source_sha256']:
        dest = output/'protocol/source'/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/name, dest)
    for i, name in enumerate(inputs):
        shutil.copy2(name, output/'protocol'/f'input_{i:02d}_{Path(name).name}')
    manifest = dict(identity=identity, created_utc=datetime.now(timezone.utc).isoformat(),
        protocol=dict(groups=list(GROUPS), episodes_per_group=500, num_envs=500, seed=2026,
            skip_smoke=skip_smoke, smoke_groups=[] if skip_smoke else ['weak'],
            smoke_episodes=0 if skip_smoke else 2, smoke_seed=None if skip_smoke else 202699,
            smoke_reason='Explicit --skip-smoke request' if skip_smoke else 'Weak-only smoke', horizon_s=30,
            unchanged_baseline_fields=['environment', 'policy', 'control', 'hover', 'estimator_spec', 'step_dt'],
            baseline=str(HISTORY),
            formula=f"target = {template['velocity_weighting']['alpha_min']:g} + "
                    f"{1-template['velocity_weighting']['alpha_min']:g} * clip(c_raw / 0.6, 0, 1)",
            comparison='Independent initial episodes; identical seed is not strict pairing'), scenarios={})
    save_yaml(manifest, path)
    return template, manifest


def run_stage(stage, template_path, template, output, manifest, retry):
    for group in (('weak',) if stage == 'smoke' else GROUPS):
        key = f'{stage}/raw__{group}'
        records = manifest['scenarios'].setdefault(key, {'attempts': []})['attempts']
        if records:
            last = records[-1]
            directory = output/last['directory']
            status_path = directory/'run_status.yaml'
            status = read_yaml(status_path) if status_path.exists() else {}
            if status.get('status') == 'complete':
                expected = load_experiment(template_path, scenario(template, output, group, stage, directory.name))
                saved = read_yaml(directory/'resolved_config.yaml')
                for field in ('experiment', 'environment', 'policy', 'estimator_spec', 'sources', 'estimator_source'):
                    if saved[field] != expected[field]:
                        raise ValueError(f'Completed {key} differs in {field}')
                if status['completed_episodes'] != expected['experiment']['runner']['target_episodes']:
                    raise ValueError(f'Unexpected cohort size for {key}')
                if not (directory/'archive_audit.yaml').exists():
                    save_yaml(audit_velocity_archive(directory), directory/'archive_audit.yaml')
                if read_yaml(directory/'archive_audit.yaml')['status'] != 'passed':
                    raise ValueError(f'Failed audit for {key}')
                last.update(status='complete', completed_episodes=status['completed_episodes'])
                save_yaml(manifest, output/'protocol/manifest.yaml')
                print(f'[raw-suite] complete, retained {key}', flush=True)
                continue
            if not retry:
                raise RuntimeError(f'Incomplete {key}; --retry-failed preserves it and starts a new attempt')
        if sources() != manifest['identity']['source_sha256']:
            raise RuntimeError('Source changed; no further simulation started')
        if shutil.disk_usage(output).free < 2*1024**3:
            raise OSError('Insufficient disk space for a 500-episode archive')
        attempt = f'attempt_{len(records)+1:03d}'
        cfg = scenario(template, output, group, stage, attempt)
        config_path = output/'protocol'/f'{stage}_raw__{group}_{attempt}.yaml'
        save_yaml(load_experiment(template_path, cfg)['experiment'], config_path)
        directory = output/stage/f'raw__{group}'/attempt
        record = dict(directory=str(directory.relative_to(output)), status='running',
                      started_utc=datetime.now(timezone.utc).isoformat())
        records.append(record)
        save_yaml(manifest, output/'protocol/manifest.yaml')
        print(f'[raw-suite] starting {key}/{attempt}', flush=True)
        started = time.perf_counter()
        with (output/'console'/f'{stage}_raw__{group}_{attempt}.log').open('x') as log:
            result = subprocess.run([sys.executable, '-B', str(ROOT/'scripts/online_human_intent_eval.py'),
                '--config', str(config_path), '--headless'], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                env={**os.environ, 'PYTHONUNBUFFERED': '1'})
        status_path = directory/'run_status.yaml'
        status = read_yaml(status_path) if status_path.exists() else dict(status='failed_without_status')
        record.update(**status, returncode=result.returncode, wall_seconds=time.perf_counter()-started)
        save_yaml(manifest, output/'protocol/manifest.yaml')
        if (result.returncode or status.get('status') != 'complete'
                or status.get('completed_episodes') != cfg['runner']['target_episodes']):
            raise RuntimeError(f'{key} failed; retained data in {directory}')
        try:
            save_yaml(audit_velocity_archive(directory), directory/'archive_audit.yaml')
        except Exception as exc:
            record.update(status='audit_failed', audit_error=str(exc))
            save_yaml(manifest, output/'protocol/manifest.yaml')
            raise
        print(f'[raw-suite] completed and audited {key}: {record["wall_seconds"]:.1f}s', flush=True)


def check_preserved_comparison(old, new, raw_method):
    """Allow replacement of the raw entry while retaining every other CSV row."""
    previous = [r for r in old if r['method'] != raw_method]
    retained = [r for r in new if r['method'] != raw_method]
    if retained != previous:
        raise AssertionError('Original non-raw comprehensive values changed')
    return dict(original_rows=len(old), new_rows=len(new), preserved_rows=len(previous),
                replaced_raw_rows=len(old)-len(previous), original_values_unchanged=True)


def integrate(output):
    from .comprehensive_comparison import create_comparison, read_csv, RAW_METHOD
    before = output/'protocol/comprehensive_before'
    if not before.exists():
        shutil.copytree(COMPREHENSIVE, before)
    previous = read_yaml(before/'comparison_protocol.yaml')
    create_comparison(Path(previous['online_suite']), Path(previous['hover_root']),
                      Path(previous['offline_run']), Path(previous['known_goal_suite']), COMPREHENSIVE,
                      raw_velocity=output)
    preserved = {}
    for name in ('episode_window_metrics.csv', 'error_curves.csv', 'summary.csv', 'source_cohorts.csv'):
        old = read_csv(before/name)
        new = read_csv(COMPREHENSIVE/name)
        preserved[name] = check_preserved_comparison(old, new, RAW_METHOD)
    cohorts = read_csv(COMPREHENSIVE/'source_cohorts.csv')
    raw = [r for r in cohorts if r['method'] == RAW_METHOD]
    if len(raw) != 6 or any(int(r['formal_episodes']) != 500 for r in raw):
        raise AssertionError('Expected six raw metric/group cohorts with 500 initial episodes each')
    windows = read_csv(COMPREHENSIVE/'episode_window_metrics.csv')
    for row in windows:
        expected = 300 if row['window'] != 'entire' else round(float(row['horizon_s'])*60)
        if int(row['samples']) != expected:
            raise AssertionError('Inconsistent comparison window')
    validation = dict(status='passed', datasets=len(cohorts),
        summary_rows=len(read_csv(COMPREHENSIVE/'summary.csv')), episode_window_rows=len(windows),
        trajectory_rows=len(read_csv(COMPREHENSIVE/'error_curves.csv')),
        first_and_last_window_samples=300, original_comparison_preserved=preserved,
        raw_formal_episodes=1500,
        raw_full_duration_included=sum(int(r['full_horizon_episodes']) for r in raw if r['metric']=='ball'),
        raw_early_excluded=sum(int(r['excluded_early_or_incomplete']) for r in raw if r['metric']=='ball'),
        original_snapshot=str(before),
        sha256={p.name:digest(p) for p in sorted(COMPREHENSIVE.iterdir())
                if p.is_file() and p.name != 'validation.yaml'})
    save_yaml(validation, COMPREHENSIVE/'validation.yaml')
    save_yaml(validation, output/'comparison/integration_validation.yaml')
    print('[raw-suite] comprehensive integration verified; original numerical results unchanged', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--stage', choices=('all', 'smoke', 'runs', 'integrate'), default='all')
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--retry-failed', action='store_true')
    parser.add_argument('--skip-smoke', action='store_true',
                        help='Explicitly skip smoke and start the three 500-episode runs')
    args = parser.parse_args(argv)
    if args.skip_smoke and args.stage == 'smoke':
        parser.error('--skip-smoke cannot be combined with --stage smoke')
    config, output = args.config.resolve(), args.output.resolve()
    if args.validate_only:
        cfg = validate(config, output)
        smoke_text = 'smoke skipped' if args.skip_smoke else 'weak smoke 2'
        print(f"Validated raw min={cfg['velocity_weighting']['alpha_min']:g}, threshold=0.6: "
              f'{smoke_text}, comparison 3 x 500 initial episodes.')
        return
    if args.stage == 'integrate':
        integrate(output)
        return
    template, manifest = initialize(config, output, args.resume, skip_smoke=args.skip_smoke)
    if args.stage in ('smoke', 'all') and not args.skip_smoke:
        run_stage('smoke', config, template, output, manifest, args.retry_failed)
    if args.stage in ('runs', 'all'):
        smoke = manifest['scenarios'].get('smoke/raw__weak', {}).get('attempts', [])
        if not args.skip_smoke and (not smoke or smoke[-1]['status'] != 'complete'):
            raise RuntimeError('Complete the weak-only smoke before the 500-episode runs')
        run_stage('runs', config, template, output, manifest, args.retry_failed)
    if args.stage == 'all':
        integrate(output)


if __name__ == '__main__':
    main()
