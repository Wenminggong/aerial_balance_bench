from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from online_human_intent_control.directional_feedback import (
    AnalysisConfig, METHODS, REQUIRED, STRENGTHS, annotate, bootstrap_episode_means,
    columns_from_rows, correlations_and_mechanisms, create_analysis, distance_bin,
    episode_queries, fingerprint, make_windows, read_run, summarize_queries,
    summarize_windows, time_bin, wilson,
)


def archive(directory: Path, early: bool = False):
    """Four independent episodes: above, below, silent, above."""
    directory.mkdir(parents=True)
    size, steps, dt, start = 4, 16, 0.25, 4
    data = {key: np.zeros((steps, size), dtype=float) for key in REQUIRED}
    for key in ("sample_valid", "policy_control_active", "terminated", "truncated"):
        data[key] = data[key].astype(bool)
    data["episode_id"] = data["episode_id"].astype(np.int64)
    data["sample_valid"][:] = True
    data["policy_time_s"][:] = np.arange(steps)[:, None] * dt
    data["policy_control_active"][start:] = True
    data["policy_activation_time_s"][:start] = np.nan
    data["policy_activation_time_s"][start:] = start * dt
    data["policy_robot_target"][:] = [.4, .2, .4, .4]
    data["step_pb"][:] = data["policy_robot_target"]
    data["step_pg"][:] = .3
    data["step_human_vel_z"][:] = [.01, -.01, 0, .01]
    data["step_human_pid_target_vel_z"][:] = data["step_human_vel_z"]
    data["truncated"][-1] = True
    if early:
        # Env 3 terminates at t=2.25 s; two complete active windows and one tail frame.
        last = 8
        data["terminated"][last, 3] = True
        data["truncated"][:, 3] = False
        data["episode_id"][last + 1:, 3] = 1
        data["sample_valid"][last + 1:, 3] = False
        data["policy_time_s"][last + 1:, 3] = np.arange(steps-last-1) * dt
    np.savez(directory / "rollout.npz", **data)
    config = {"step_dt": dt, "control": {"strategy": "wait_then_hold"},
              "environment": {"env": {"episode_length_s": steps * dt},
                              "robustness": {"human_vel_max_speed": 1.0}}}
    (directory / "resolved_config.yaml").write_text(yaml.safe_dump(config))
    (directory / "run_status.yaml").write_text("status: complete\n")
    return data


@pytest.fixture
def run(tmp_path):
    path = tmp_path / "bayes_continuous__wait_then_hold__middle"
    archive(path)
    data, config, episodes, audit = read_run(path)
    cfg = AnalysisConfig(bootstrap_samples=50)
    rows, win_audit = make_windows(data, episodes, config["step_dt"], .5, cfg, 1.0)
    return path, data, config, episodes, cfg, rows


def test_poststep_windows_and_first_causal_query(run):
    _, _, _, episodes, cfg, rows = run
    first = rows[0]
    assert first["start_s"] == 1 and first["end_s"] == 1.5
    assert first["first_row"] == 4 and first["last_row"] == 5
    assert len(rows) == 24
    assert first["reference_correct"] == 1
    queries = episode_queries(rows, episodes, cfg)
    assert queries[0]["first_query_elapsed_s"] == .5
    assert queries[1]["query_reference_correct"] == 1
    assert not queries[2]["answered"]
    assert queries[2]["no_answer_reason"] == "no_clear_feedback"
    # An initially wrong answer must not be replaced by a later correct answer.
    changed = [dict(w) for w in rows]
    changed[0]["human_velocity_mean_m_s"] = -.01
    query = episode_queries(annotate(changed, cfg), episodes, cfg)[0]
    assert query["query_reference_correct"] == 0
    assert query["first_query_elapsed_s"] == .5


def test_direction_labels_actual_reference_and_zero_goal_are_distinct(run):
    _, _, _, _, cfg, rows = run
    sample = dict(rows[0], reference_error_m=.002, actual_error_m=-.001)
    labeled = annotate([sample], cfg)[0]
    assert labeled["reference_correct"] == 1 and labeled["actual_correct"] == 0
    zero = annotate([dict(sample, reference_error_m=0)], cfg)[0]
    assert zero["answered"] and np.isnan(zero["reference_correct"])
    reverse_goal = annotate([dict(sample, reference_error_m=-.5, actual_error_m=.2)], cfg)[0]
    assert reverse_goal["stable"] == labeled["stable"]
    assert reverse_goal["answered"] == labeled["answered"]


def test_no_response_strict_threshold_and_nan_preserve_denominators(run):
    _, _, _, _, cfg, rows = run
    sample = rows[0]
    changed = annotate([dict(sample, human_velocity_mean_m_s=cfg.response_threshold_m_s),
                        dict(sample, human_velocity_mean_m_s=np.nan, feedback_finite=False)], cfg)
    assert all(w["stable"] and not w["answered"] for w in changed)
    cols = columns_from_rows(changed)
    summary = summarize_windows(cols, np.ones(2, bool), "reference", cfg, np.random.default_rng(1))
    assert summary["windows"] == summary["stable_windows"] == 2
    assert summary["response_rate"] == 0
    assert np.isnan(summary["accuracy"])
    assert summary["correct_yield"] == 0
    assert summary["nonfinite_feedback_windows"] == 1


def test_first_prefix_early_end_and_reset_do_not_mix(tmp_path):
    path = tmp_path / "bayes_continuous__wait_then_hold__weak"
    archive(path, early=True)
    data, config, episodes, audit = read_run(path)
    windows, wa = make_windows(data, episodes, .25, .5, AnalysisConfig(), 1)
    early_windows = [w for w in windows if w["env_id"] == 3]
    assert len(early_windows) == 2
    assert all(w["last_row"] <= 8 for w in early_windows)
    assert wa["incomplete_tail_frames"] == 1
    assert audit["formal_episodes"] == 4 and audit["full_horizon_episodes"] == 3
    assert audit["terminated_episodes"] == 1 and audit["autoreset_frames_excluded"] == 7


def test_invalid_frame_does_not_shift_grid_and_nonfinite_state_is_counted(run):
    _, data, _, episodes, cfg, _ = run
    data["sample_valid"][5, 0] = False
    data["step_pb"][6, 0] = np.nan
    rows, audit = make_windows(data, episodes, .25, .5, cfg, 1)
    selected = [w for w in rows if w["env_id"] == 0]
    assert audit["invalid_candidate_windows"] == 1
    assert selected[0]["window_index"] == 1 and selected[0]["start_s"] == 1.5
    assert not selected[0]["stable"] and not selected[0]["state_finite"]


def test_reference_is_frozen_only_after_activation(run):
    path, data, *_ = run
    data["policy_robot_target"][:4] = np.arange(4)[:, None]
    np.savez(path / "rollout.npz", **data)
    read_run(path)
    data["policy_robot_target"][7, 0] += .01
    np.savez(path / "rollout.npz", **data)
    with pytest.raises(ValueError, match="Frozen reference"):
        read_run(path)


def test_grid_and_bins_have_explicit_boundary_semantics(run):
    _, data, _, episodes, cfg, _ = run
    assert distance_bin(.0025, cfg) == 1
    assert distance_bin(.005, cfg) == 2
    assert time_bin(1, cfg) == 0 and time_bin(1 + 1e-4, cfg) == 1
    assert time_bin(15 + 1e-9, cfg) == 4
    with pytest.raises(ValueError, match="integer"):
        make_windows(data, episodes, .25, .3, cfg, 1)


def test_episode_weighting_not_frame_weighting_and_missing_side(run):
    _, _, _, _, cfg, rows = run
    correct = dict(rows[0], env_id=0)
    wrong = dict(rows[0], env_id=1, reference_correct=0.)
    unequal = [correct] * 9 + [wrong]
    cols = columns_from_rows(unequal)
    s = summarize_windows(cols, np.ones(10, bool), "reference", cfg, np.random.default_rng(9))
    assert s["accuracy"] == .5 and s["raw_window_accuracy"] == .9
    assert np.isnan(s["balanced_accuracy"])
    duplicated = columns_from_rows(unequal * 3)
    s2 = summarize_windows(duplicated, np.ones(30, bool), "reference", cfg, np.random.default_rng(9))
    assert s["accuracy_ci_low"] == s2["accuracy_ci_low"]
    assert s["accuracy_ci_high"] == s2["accuracy_ci_high"]
    empty = summarize_windows(cols, np.zeros(10, bool), "reference", cfg, np.random.default_rng(9))
    assert empty["windows"] == 0 and np.isnan(empty["accuracy"])


def test_query_wilson_all_correct_not_certain_and_side_count_rule(run):
    _, _, _, episodes, cfg, rows = run
    queries = episode_queries(rows, episodes, cfg)
    summaries, evidence = summarize_queries(queries, cfg)
    assert summaries[0]["formal_episodes"] == 4
    assert summaries[0]["answered_episodes"] == 3
    assert summaries[0]["query_coverage"] == .75
    assert summaries[0]["accuracy_ci_low"] < 1
    assert evidence[0]["status"] == "insufficient_side_coverage"
    assert 0 < wilson(30, 30)[0] < 1
    assert np.isnan(wilson(0, 0)[0])
    # Distinct episodes on BOTH sides, even if one side has many more windows.
    base = [dict(queries[0], env_id=i, reference_side=-1) for i in range(30)]
    base += [dict(queries[0], env_id=i+30, reference_side=1) for i in range(30)]
    _, ev = summarize_queries(base, cfg)
    assert ev[0]["status"] == "favorable_two_sided"


def test_never_activated_episode_stays_in_query_coverage(run):
    _, data, _, episodes, cfg, _ = run
    data["policy_control_active"][:, 3] = False
    episodes[3].update(activated=False, activation_time_s=np.nan, activation_row=-1,
                       frozen_reference_m=np.nan, reference_error_m=np.nan)
    rows, _ = make_windows(data, episodes, .25, .5, cfg, 1)
    queries = episode_queries(rows, episodes, cfg)
    summary, _ = summarize_queries(queries, cfg)
    assert queries[3]["no_answer_reason"] == "not_activated"
    assert summary[0]["formal_episodes"] == 4
    assert summary[0]["answered_episodes"] == 2


def test_failed_input_validation_never_publishes_partial_results(tmp_path):
    suite, output = tmp_path / "suite", tmp_path / "output"
    for method in METHODS:
        for strength in STRENGTHS:
            path = suite / "runs" / f"{method}__wait_then_hold__{strength}"
            data = archive(path)
            if method == METHODS[0] and strength == STRENGTHS[0]:
                data["policy_robot_target"][5, 0] += .01
                np.savez(path / "rollout.npz", **data)
    with pytest.raises(ValueError, match="Frozen reference"):
        create_analysis(suite, output, AnalysisConfig(bootstrap_samples=10))
    assert not output.exists()
    assert not list(tmp_path.glob(".directional-feedback-*"))


def test_bootstrap_deterministic_joint_episode_rows():
    cfg = AnalysisConfig(bootstrap_samples=100)
    values = np.array([[1., np.nan], [0., .3], [1., .9]])
    a = bootstrap_episode_means(values, cfg, np.random.default_rng(2026))
    b = bootstrap_episode_means(values, cfg, np.random.default_rng(2026))
    np.testing.assert_equal(a[0], b[0])
    np.testing.assert_equal(a[1], b[1])


def test_error_runs_break_on_silence_and_missing_window(run):
    _, _, _, episodes, cfg, rows = run
    seq = [dict(w, reference_correct=0.) for w in rows if w["env_id"] == 0]
    seq[2]["answered"] = False
    correlation, _ = correlations_and_mechanisms(seq, episodes[:1])
    assert correlation[0]["longest_wrong_run_windows"] == 3
    del seq[4]
    correlation, _ = correlations_and_mechanisms(seq, episodes[:1])
    assert correlation[0]["longest_wrong_run_windows"] == 2


def test_cli_pipeline_writes_audited_artifacts_without_touching_sources(tmp_path, monkeypatch):
    from online_human_intent_control import directional_feedback_report
    # Unit test the full data/statistics/manifest path without rendering 24 images.
    monkeypatch.setattr(directional_feedback_report, "make_figures", lambda *args: [])
    suite, output = tmp_path / "suite", tmp_path / "output"
    for method in METHODS:
        for strength in STRENGTHS:
            archive(suite / "runs" / f"{method}__wait_then_hold__{strength}")
    before = [fingerprint(p) for p in sorted(suite.rglob("*")) if p.is_file()]
    cfg = AnalysisConfig(bootstrap_samples=10, sensitivity_windows_s=(),
                         sensitivity_response_thresholds_m_s=(), sensitivity_stability_scales=())
    manifest = create_analysis(suite, output, cfg)
    assert manifest["table_rows"]["episode_queries"] == 24
    assert manifest["table_rows"]["windows"] == 144
    assert (output / "report_zh.md").exists() and (output / "windows.csv.gz").exists()
    assert before == [fingerprint(p) for p in sorted(suite.rglob("*")) if p.is_file()]
    with pytest.raises(FileExistsError):
        create_analysis(suite, output, cfg)
    with pytest.raises(ValueError, match="outside"):
        create_analysis(suite, suite / "nested", cfg)
    assert not list(tmp_path.glob(".directional-feedback-*"))
