"""Dataset inventories and immutable historical episode assignments."""
from __future__ import annotations

import json
from dataclasses import replace
import numpy as np

from .core import load_dataset, select
from .real import load_real_dataset
from .splits import stratified_folds, calibration_folds
from ..config import ROOT, REPO


def load(cfg, smoke=False):
    datasets, audit, timings = {}, {}, {}
    for group, path in cfg['datasets'].items():
        directory = REPO/path
        if cfg['suite'] == 'simulation_02':
            episodes, audit[group] = load_dataset(directory)
            alignment = [{'sample_time_s': (np.arange(len(e.values))+1)*e.dt,
                          'pre_source_index': np.arange(len(e.values)),
                          'post_source_index': np.arange(len(e.values))} for e in episodes]
        else:
            episodes, audit[group], alignment = load_real_dataset(directory,
                sample_rate=cfg['sample_rate_hz'], max_gap=cfg['max_gap_seconds'],
                max_deviation=cfg['max_timestamp_deviation_seconds'])
        datasets[group] = episodes
        for e, a in zip(episodes, alignment):
            timings[group, e.env_id] = a
    saved = json.loads((ROOT/'configs'/f"{cfg['suite']}_split.json").read_text())
    if cfg['suite'] == 'simulation_02':
        split = saved
        # Historical split files contain the same 200/800 IDs for all groups.
        if 'split' in split:
            split = split['split']
        if smoke:
            split = {k: v[:cfg['smoke_simulation_trials']] for k, v in split.items()}
            wanted = split['calibration']+split['test']
            datasets = {g: select(es, wanted) for g, es in datasets.items()}
        folds = [{'fold': 0, 'groups': {g: {'train': split['calibration'], 'test': split['test']}
                                      for g in datasets}}]
    else:
        folds = stratified_folds(datasets, 3, cfg['seed'])
        historical = saved.get('folds', saved) if isinstance(saved, dict) else saved
        if folds != historical:
            raise ValueError('Real fold assignments differ from preserved historical split')
    if smoke:
        datasets = {g: [replace(e, values=e.values[:max(5, int(cfg['smoke_seconds']/e.dt))]) for e in es]
                    for g, es in datasets.items()}
    for g, es in datasets.items():
        for e in es:
            timings[g, e.env_id] = {k: v[:len(e.values)] for k, v in timings[g, e.env_id].items()}
    return datasets, audit, timings, folds


def subset(datasets, fold, partition):
    return {g: select(es, fold['groups'][g][partition]) for g, es in datasets.items()}


def inner_folds(datasets, cfg):
    return (calibration_folds(datasets, cfg['inner_seed']) if cfg['suite'] == 'simulation_02'
            else stratified_folds(datasets, 2, cfg['inner_seed']))
