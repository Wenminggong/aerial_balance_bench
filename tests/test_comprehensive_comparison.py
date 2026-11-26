from __future__ import annotations
import numpy as np
import pytest
from online_human_intent_control.comprehensive_comparison import window_masks, summarize_arrays
from online_human_intent_control.comprehensive_comparison import (
    BALL_METHODS, INTENT_METHODS, RAW_METHOD, method_sets, load_raw_group,
)


@pytest.mark.parametrize('horizon',[20,30])
def test_native_horizons_have_exact_five_second_windows(horizon):
    times=np.arange(1,horizon*60+1)/60
    masks=window_masks(times,horizon)
    assert masks['first_5s'].sum()==masks['last_5s'].sum()==300
    assert masks['entire'].sum()==60*horizon
    assert times[masks['last_5s']][0]==pytest.approx(horizon-5+1/60)
    assert times[masks['last_5s']][-1]==horizon


def test_boxplot_samples_are_episode_means_and_keep_outliers():
    times=np.arange(1,1201)/60
    errors=np.column_stack([np.full(1200,-.01),np.full(1200,.02),np.full(1200,.5)])
    errors[:300,0]=-.03
    rows,curve=summarize_arrays(times,errors,[(0,0),(1,0),(2,0)],horizon=20)
    first=[r['mae_m'] for r in rows if r['window']=='first_5s']
    np.testing.assert_allclose(first,[.03,.02,.5])
    assert len(rows)==9 and len(curve)==1200
    assert curve[0]['mae_m']==pytest.approx((.03+.02+.5)/3)
    assert all(r['episodes']==3 for r in curve)


def test_optional_raw_comparison_preserves_legacy_method_sets():
    assert method_sets([]) == (('ball', BALL_METHODS), ('intent', INTENT_METHODS))
    for metric, methods in method_sets([{'method': RAW_METHOD}]):
        assert len(methods) == 7 and methods.count(RAW_METHOD) == 1
        assert ('known_goal' in methods) == (metric == 'ball')


def test_incomplete_raw_source_is_not_silently_integrated(tmp_path):
    import yaml
    protocol = tmp_path/'protocol'
    protocol.mkdir()
    (protocol/'manifest.yaml').write_text(yaml.safe_dump({'scenarios': {
        'runs/raw__weak': {'attempts': [{'status': 'failed', 'directory': 'unused'}]}}}))
    with pytest.raises(ValueError, match='Incomplete raw'):
        load_raw_group(tmp_path, 'weak')


def test_raw_500_protocol_matches_original_comprehensive_physics():
    from online_human_intent_control.raw_velocity_suite import validate, DEFAULT_TEMPLATE, DEFAULT_OUTPUT
    cfg = validate(DEFAULT_TEMPLATE, DEFAULT_OUTPUT)
    assert cfg['velocity_weighting']['alpha_min'] == 0
    assert cfg['velocity_weighting']['c_full'] == .6
    assert cfg['seed'] == 2026


def test_raw_alpha03_changes_only_floor():
    from copy import deepcopy
    from online_human_intent_control.raw_velocity_suite import validate, DEFAULT_TEMPLATE, DEFAULT_OUTPUT
    original = validate(DEFAULT_TEMPLATE, DEFAULT_OUTPUT)
    updated = validate(DEFAULT_TEMPLATE.with_name('raw_velocity_500_alpha03.yaml'), DEFAULT_OUTPUT)
    expected = deepcopy(original)
    expected['velocity_weighting']['alpha_min'] = .3
    assert updated == expected


@pytest.mark.parametrize('minimum', [0., .3])
def test_raw_labels_follow_frozen_parameters_without_mutating_defaults(minimum):
    from online_human_intent_control.comprehensive_comparison import comparison_labels, LABELS
    labels = comparison_labels({'alpha_min': minimum, 'c_full': .6})
    assert labels[RAW_METHOD] == f'Bayesian / raw (min={minimum:g}, threshold=0.6)'
    assert LABELS[RAW_METHOD] == 'Bayesian / raw'


def test_replacement_retains_non_raw_values():
    from online_human_intent_control.raw_velocity_suite import check_preserved_comparison
    original = [{'method': 'bayes_follow', 'value': '1'}, {'method': RAW_METHOD, 'value': '2'}]
    new = [original[0], {'method': RAW_METHOD, 'value': '3'}]
    result = check_preserved_comparison(original, new, RAW_METHOD)
    assert result['replaced_raw_rows'] == 1 and result['preserved_rows'] == 1
    with pytest.raises(AssertionError, match='non-raw'):
        check_preserved_comparison(original, [{'method': 'bayes_follow', 'value': '9'}, new[1]], RAW_METHOD)


def test_skip_smoke_starts_only_runs_and_integrates(monkeypatch, tmp_path):
    import online_human_intent_control.raw_velocity_suite as suite
    calls = []
    def initialize(config, output, resume, *, skip_smoke=False):
        assert skip_smoke
        return {}, {'scenarios': {}}
    monkeypatch.setattr(suite, 'initialize', initialize)
    monkeypatch.setattr(suite, 'run_stage', lambda stage, *args: calls.append(stage))
    monkeypatch.setattr(suite, 'integrate', lambda output: calls.append('integrate'))
    suite.main(['--skip-smoke', '--stage', 'all', '--output', str(tmp_path)])
    assert calls == ['runs', 'integrate']
