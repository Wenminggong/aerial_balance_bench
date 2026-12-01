"""Forecast analysis must distinguish commands, measurements and episode boundaries."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from baselines.acados_nmpc_policy import AcadosNMPCPolicyCfg
from scripts.analyze_human_motion_rollouts import analyze_run, uninterrupted_pairs


def test_new_examples_share_plant_and_keep_original_environment():
    root = Path(__file__).parents[1]
    original = yaml.safe_load((root/'environments/configs/unified_tracking_constant.yaml').read_text())
    sine = yaml.safe_load((root/'environments/configs/unified_tracking_human_sine.yaml').read_text())
    assert sine['task_name'] == 'unified_tracking'
    original['robustness']['human_behavior_type'] = 'sine'
    for key in ('human_sine_velocity_amplitude_range', 'human_sine_period_s_range', 'human_sine_phase_rad_range'):
        original['robustness'][key] = sine['robustness'][key]
    assert original == sine
    for name, method in [('arj','augment_random_jerk'),('oracle','oracle_sine')]:
        run = yaml.safe_load((root/f'baselines/configs/acados_nmpc_human_{name}_eval.yaml').read_text())
        assert run['env_config'] == 'environments/configs/unified_tracking_human_sine.yaml'
        cfg = AcadosNMPCPolicyCfg.from_dict(run['policy_overrides'])
        assert cfg.human_motion.enabled and cfg.human_motion.method == method
    cfg = AcadosNMPCPolicyCfg.from_dict({'human_motion': {'enabled': True}})
    assert cfg.human_motion.method == 'measured_velocity'
    with pytest.raises(ValueError, match='Unknown'):
        AcadosNMPCPolicyCfg.from_dict({'human_motion': {'arj': {'unknown': 1}}})


@pytest.mark.parametrize('method', ['measured_velocity', 'augment_random_jerk', 'oracle_sine', 'legacy'])
def test_analysis_of_new_and_legacy_logs(tmp_path, method):
    length, n, horizon = 8, 2, 2
    done = np.zeros((length, n), dtype=bool)
    done[2, 0] = True
    pre = np.arange(length)[:, None] * np.ones((1, n)) * .01
    pre[3:, 0] -= .03
    command = pre + .002
    post = np.vstack((pre[1:], pre[-1:]+.01))
    target = np.vstack((command[1:], command[-1:]+.01))
    # The terminal step logs the old episode, not the autoreset measurement.
    post[2, 0], target[2, 0] = .03, .032
    forecast = np.zeros((length, n, horizon+1))
    for h in range(horizon+1):
        forecast[:length-h, :, h] = command[h:] if method == 'oracle_sine' else pre[h:]
        valid = uninterrupted_pairs(done, h)
        forecast[:len(valid), :, h][~valid] = 999  # Must not contaminate errors.
    fields = ['pb','vb','theta','omega','vrz']
    payload = dict(observations=np.zeros((length,n,5)), observation_fields=np.array(fields),
                   terminated=done, truncated=np.zeros_like(done), step_human_vel_z=post,
                   step_human_target_vel_z=target, acados_nmpc_human_velocity_z_used=forecast[:,:,0],
                   actions=np.zeros((length,n,1)))
    for field in fields:
        payload['policy_predicted_'+field] = np.zeros((length,n))
    metadata = dict(reference_base_offset=1, effective_horizon=1, human_motion_enabled=True)
    if method != 'legacy':
        metadata['human_motion_method'] = method
        payload.update(policy_human_velocity_measurement_z=pre, policy_human_velocity_preview=forecast)
    np.savez(tmp_path/'rollout.npz', **payload)
    (tmp_path/'resolved_run.yaml').write_text(yaml.safe_dump(metadata))
    (tmp_path/'timing_summary.yaml').write_text('{}')
    result = analyze_run(tmp_path)
    if method == 'legacy':
        assert 'human_velocity_forecast_error' not in result
        assert result['measurement_alignment']['rmse'] == 0
    else:
        expected_error = .002 if method == 'oracle_sine' else 0
        for metrics in result['human_velocity_forecast_error'].values():
            assert metrics['rmse'] == pytest.approx(expected_error, abs=1e-10)
        if method == 'oracle_sine':
            assert 'measurement_alignment' not in result
            for metrics in result['oracle_command_forecast_error'].values():
                assert metrics['rmse'] == pytest.approx(0, abs=1e-10)
            assert result['sine_command_tracking_error']['rmse'] == pytest.approx(.002)
