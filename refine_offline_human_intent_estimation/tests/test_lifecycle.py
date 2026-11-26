from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest

from refine_offline_human_intent_estimation.config import load_config
from refine_offline_human_intent_estimation.evaluation import runner
from refine_offline_human_intent_estimation.evaluation.artifacts import read_prediction


def test_frozen_replay_uses_outer_folds_and_resume_checks_config(tmp_path,monkeypatch):
    monkeypatch.setattr(runner,'ROOT',tmp_path)
    monkeypatch.setattr(runner,'summarize',lambda directory: None)
    cfg=load_config('real'); cfg.update(workers=1,window_seconds=[.1,.25],smoke_seconds=.2)
    source=runner.run(cfg,'source',methods=['window_average'],smoke=True)
    manifest=json.loads((source/'manifest.json').read_text())
    assert manifest['command'] and manifest['working_directory']==str(Path.cwd())
    assert set(manifest['dependencies'])=={'numpy','scipy','PyYAML','matplotlib'}
    paths=sorted((source/'methods').glob('*/*/*/predictions/*.npz'))
    assert len(paths)==21
    assert {int(read_prediction(p)['fold']) for p in paths}=={0,1,2}
    selection=source/'selection.json'
    saved=json.loads(selection.read_text())
    # A deliberately different all-data deployment setting must never be used for OOF replay.
    saved['folds']['final']['window_average/full']['seconds']=20.
    selection.write_text(json.dumps(saved))
    destination=runner.run(cfg,'frozen',methods=['window_average'],smoke=True,frozen=source)
    for path in paths:
        other=destination/path.relative_to(source)
        np.testing.assert_array_equal(read_prediction(path)['estimate'],read_prediction(other)['estimate'])
    assert runner.run(cfg,'source',methods=['window_average'],smoke=True,resume=True)==source
    with pytest.raises(ValueError,match='Resume requires'):
        runner.run({**cfg,'window_seconds':[1.]},'source',methods=['window_average'],smoke=True,resume=True)
    with pytest.raises(FileExistsError):
        runner.run(cfg,'source',methods=['window_average'],smoke=True)


@pytest.mark.parametrize('override',[
    'delay_seconds: 0.1\n', 'unknown_field: 1\n', 'window_seconds: [-1]\n',
    'output_guard:\n  unknown: 1\n', 'point_estimate: joint_map\n',
    'response_seconds: -1\n', 'quadrature:\n  max_panels: 0\n',
])
def test_configuration_rejects_invalid_settings(tmp_path,override):
    p=tmp_path/'config.yaml'; p.write_text(override)
    with pytest.raises(ValueError): load_config('real',p)
