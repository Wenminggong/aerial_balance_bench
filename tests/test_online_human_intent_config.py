from __future__ import annotations

import os
import subprocess
import sys

import pytest

from online_human_intent_control.config import DEFAULT_CONFIG, ROOT, load_experiment
from scripts.online_human_intent_eval import cli_overrides, main, parse_args


@pytest.mark.parametrize("method", ["window_average", "bayes_continuous"])
@pytest.mark.parametrize("strategy", ["wait_then_hold", "follow"])
@pytest.mark.parametrize("group,kp", [("weak", .2), ("middle", .3), ("strong", .4)])
def test_all_primary_combinations_preserve_physics_and_frozen_parameters(method, strategy, group, kp):
    cfg = load_experiment(overrides={"estimator": {"method": method}, "control": {"strategy": strategy}, "human_group": group})
    env = cfg["environment"]
    assert env["env"]["episode_length_s"] == env["unified_tracking_evaluator"]["episode_length_s"] == 50
    assert env["velocity_interface"]["max_acc"] == 5.
    assert env["velocity_interface"]["max_velocity"] == 0.
    assert cfg["hover"]["max_acc"] == .5
    assert cfg["hover"]["max_velocity"] == .1
    assert env["robustness"]["human_angle_kp_min"] == kp
    assert env["robustness"]["human_pos_deadzone"] == .2
    assert not env["robustness"]["human_pos_feedback_sample"]
    assert env["robustness"]["velocity_response_tau_s_range"] == [.174, .200]
    assert cfg["policy"]["state_predictor"]["delay_step"] == 4
    assert cfg["policy"]["human_motion"]["enabled"]
    assert cfg["estimator_source"]["selection_key"] == "0"
    assert len(cfg["estimator_source"]["sha256"]) == 64
    assert cfg["estimator_spec"] == cfg["estimator_source"]["spec"]
    if method == "bayes_continuous":
        assert cfg["estimator_spec"]["posterior"]["sigma"] == .01647565040125921
    else:
        assert cfg["estimator_spec"]["seconds"] == 5.


@pytest.mark.parametrize("override,match", [
    ({"estimator": {"selection_key": "missing"}}, "selection key"),
    ({"estimator": {"method": "static_rls"}}, "Unsupported estimator"),
    ({"control": {"wait_seconds": 50}}, "wait_seconds"),
    ({"control": {"freeze_window_seconds": 0}}, "positive"),
    ({"runner": {"target_episodes": 0}}, "target_episodes"),
    ({"env_overrides": {"env": {"num_envs": True}}}, "num_envs"),
    ({"env_overrides": {"sim": {"decimation": 2}}}, "sample rate"),
    ({"env_overrides": {"reference_preview": {"future_steps": 30}}}, "D \\+"),
    ({"env_overrides": {"interface_name": "thrust"}}, "velocity"),
    ({"env_overrides": {"robustness": {"action_delay_enabled": False}}}, "Predictor delay"),
    ({"env_overrides": {"robustness": {"delay_step_choices": [2, 4]}}}, "fixed action delay"),
    ({"env_overrides": {"velocity_interface": {"typo": 1}}}, "Unknown field"),
    ({"env_overrides": {"robustness": {"velocity_response_tau_s_range": [.2, .1]}}}, "ordered bounds"),
    ({"env_overrides": {"robustness": {"human_angle_kp_min": -1}}}, "human_angle_kp_min"),
    ({"env_overrides": {"robustness": {"human_ou_enabled": "false"}}}, "boolean"),
    ({"env_overrides": {"unified_tracking_task": {"constant_goal_range": [0, .8]}}}, "lie in"),
    ({"env_overrides": {"unified_tracking_task": {"min_initial_reference_distance": .9}}}, "cannot be satisfied"),
    ({"runner": {"save_rollout": "false"}}, "boolean"),
    ({"policy_overrides": {"response": {"tau_s": "auto"}}}, "explicit nominal"),
    ({"policy_overrides": {"state_predictor": {"velocity_response_tau_s": .1}}}, "nominal NMPC"),
    ({"policy_overrides": {"human_motion": {"enabled": False}}}, "human_motion"),
    ({"logging": {"run_name": "../existing"}}, "directory name"),
])
def test_invalid_configuration_fails_before_simulator(override, match):
    with pytest.raises((ValueError, TypeError), match=match):
        load_experiment(overrides=override)


def test_cli_overrides_are_resolved_and_do_not_write_outputs(tmp_path, capsys):
    args = parse_args(["--estimator", "bayes_continuous", "--strategy", "follow", "--human-group", "strong",
                       "--episodes", "3", "--num_envs", "1", "--seed", "12", "--device", "cpu"])
    cfg = load_experiment(DEFAULT_CONFIG, cli_overrides(args))
    assert cfg["environment"]["env"]["num_envs"] == 1
    assert cfg["environment"]["env"]["device"] == "cpu"
    assert cfg["environment"]["unified_tracking_evaluator"]["num_eval_episodes"] == 3
    assert cfg["hover"]["seed"] == 12
    assert main(["--validate-only", "--estimator", "bayes_continuous"]) == 0
    assert "no simulator launched" in capsys.readouterr().out


def test_import_and_validation_never_import_app_launcher(tmp_path):
    code = """
import sys
from scripts.online_human_intent_eval import main
assert 'omni.isaac.lab.app' not in sys.modules
main(['--validate-only', '--estimator', 'bayes_continuous'])
assert 'omni.isaac.lab.app' not in sys.modules
assert 'online_human_intent_control.runner' not in sys.modules
"""
    result = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT,
        env={**os.environ, "MPLCONFIGDIR": str(tmp_path / "mpl")}, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_existing_output_is_rejected_before_runtime_import(tmp_path, monkeypatch):
    from aerial_balance_bench.online_human_intent_control import config
    cfg = load_experiment()
    cfg["experiment"]["logging"] = {"root_dir": str(tmp_path), "run_name": "exists"}
    (tmp_path / "exists").mkdir()
    monkeypatch.setattr(config, "load_experiment", lambda *args: cfg)
    with pytest.raises(FileExistsError):
        main([])
