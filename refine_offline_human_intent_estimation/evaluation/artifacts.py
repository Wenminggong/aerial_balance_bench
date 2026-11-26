"""Safe numeric archives and reproducibility metadata."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import yaml

from ..config import ROOT


def json_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    temporary.replace(path)


def yaml_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(yaml.safe_dump(value, sort_keys=False))
    temporary.replace(path)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v for k,v in r.items()})


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def source_digest():
    return digest({str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in sorted(ROOT.rglob('*.py')) if 'tests' not in p.parts and 'results' not in p.parts})


def save_prediction(path, result, episode, timing, method, variant, spec, fold):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    payload = {**result, **timing, 'goal': np.array(episode.goal), 'env_id': np.array(episode.env_id),
               'episode_id': np.array(episode.episode_id), 'fold': np.array(fold),
               'method': np.array(method), 'variant': np.array(variant),
               'spec_json': np.array(json.dumps(spec, sort_keys=True))}
    if method.startswith('bayes_discrete'):
        payload['candidate_goals'] = np.linspace(0, .7, round(.7/spec['spacing'])+1)
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as f:
        np.savez_compressed(f, **payload)
    temporary.replace(path)


def read_prediction(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def setup_plotting():
    # Only called by reporting; importing the package has no process side effects.
    import tempfile
    cache = tempfile.TemporaryDirectory(prefix='intent-mpl-')
    os.environ['MPLCONFIGDIR'] = cache.name
    import matplotlib
    matplotlib.use('Agg')
    return cache
