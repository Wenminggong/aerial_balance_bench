"""Regression tests for sampling quotas, terminal semantics and frozen archives."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from offline_sbi_with_flow_matching.feedback_collection.archive import episode_index, first_lengths, verified
from offline_sbi_with_flow_matching.feedback_collection.protocol import (
    ARCHIVE, GROUPS, PARAMS, generate_group, npz_schema, prepare, read_prepared,
)
from offline_sbi_with_flow_matching.feedback_collection.report import audit_manifest, check_feedback


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    root = tmp_path_factory.mktemp("prepared")
    prepare(root)
    manifest, table = read_prepared(root)
    return root, manifest, table


def test_sampling_families_and_quotas(frozen):
    _, _, frame = frozen
    audit_manifest(frame)
    for i, name in enumerate(GROUPS, 1):
        group = frame[frame.group == name].reset_index(drop=True)
        pd.testing.assert_frame_equal(generate_group(i)[group.columns], group, check_exact=True)
        if i not in (3, 4):
            by_pair = group.groupby("pair_id")
            # Independent goals and initial conditions even within a mirror pair.
            assert (by_pair.goal_m.nunique() == 2).all()
            assert (by_pair.initial_pb_m.nunique() == 2).all()


def test_prepare_idempotent_and_digest(frozen, tmp_path):
    root, manifest, _ = frozen
    prepare(root)
    assert read_prepared(root)[0]["signature"] == manifest["signature"]
    prepare(tmp_path)
    assert read_prepared(tmp_path)[0]["signature"] == manifest["signature"]
    with (tmp_path/"prepared/episodes.csv").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="Episode table"):
        read_prepared(tmp_path)


def test_legacy_schema():
    schema = npz_schema(ARCHIVE/"rollout.npz")
    assert len(schema) == 149
    assert schema["observations"]["shape"] == [1800,2000,11]
    assert schema["benchmark_evaluation_complete"]["dtype"] == "|b1"


def test_detect_missing_columns_or_incomplete_boundary():
    term = np.array([[False, False], [True, False]], dtype=bool)
    ids = np.zeros((2,2), dtype=int)
    with pytest.raises(ValueError):
        first_lengths(ids, term, np.zeros_like(term))
    done = np.ones_like(term)
    with pytest.raises(ValueError):
        first_lengths(ids, term, done)


def test_terminal_measurement_and_simultaneous_flags():
    nt, n = 15, 3
    obs = np.zeros((nt,n,11), dtype="float32")
    goal = np.repeat([[.2,.3,.4]], nt, axis=0).astype("float32")
    goal[3:,0] = .58
    obs[:,:,9] = goal
    obs[:,:,0] = .25
    term = np.zeros((nt,n), bool)
    term[2,0] = term[-1,2] = True
    trunc = np.zeros_like(term)
    trunc[-1,1:] = True
    ids = np.vstack((np.zeros(n, int), np.cumsum((term|trunc)[:-1], axis=0)))
    raw = dict(observations=obs, step_pg=goal, step_pb=obs[:,:,0].copy(),
               episode_id=ids, terminated=term, truncated=trunc, step_termination_theta=term,
               step_termination_ball=np.zeros_like(term), step_termination_task=np.zeros_like(term),
               step_human_behavior_type_id=np.full((nt,n),3))
    raw["step_pb"][2,0] = .28  # Step 3 observes the reset, not this terminal ball.
    for k in ("actions","step_human_vel_z","step_vb","step_theta","policy_command_velocity",
              "step_human_feedback_ramped_z","step_human_feedback_delayed_z",
              "step_human_feedback_filtered_z","step_human_target_vel_z"):
        raw[k] = np.zeros((nt,n), dtype="float32")
    rows = pd.DataFrame({"goal_m":goal[0], "initial_pb_m":obs[0,:,0]})
    idx = episode_index(raw,rows,nt)
    assert idx.length_steps.tolist() == [3,15,15]
    assert idx.ending.tolist() == ["terminated","timeout","terminated"]
    assert idx.truncated.tolist() == [False,True,True]
    assert idx.early_hand_rms_m_s.isna().tolist() == [True,False,False]
    raw["step_pg"] = goal + .01
    with pytest.raises(ValueError,match="Goal changed"):
        episode_index(raw,rows,nt)


def test_mirror_mismatch(frozen):
    _, _, frame = frozen
    data = frame.copy()
    i = data[data.group == "G05"].index[0]
    data.loc[i, "bias"] *= .5
    with pytest.raises(ValueError, match="mirror"):
        audit_manifest(data)


def test_empty_completion_record_rejected(frozen, tmp_path):
    _, manifest, _ = frozen
    (tmp_path/"complete.json").write_text(json.dumps(dict(signature=manifest["signature"],files={})))
    with pytest.raises(ValueError):
        verified(tmp_path,manifest)


def test_numerical_timing_replay_rejects_wrong_signal():
    nt = 16
    rows = pd.DataFrame([[.12,.4,-1.,-.006,2,.05,.5]], columns=PARAMS)
    obs = np.zeros((nt,1,11))
    obs[:,:,9] = .3
    raw = {key:np.zeros((nt,1)) for key in ("step_human_feedback_ramped_z",
           "step_human_feedback_delayed_z","step_human_feedback_filtered_z","step_human_target_vel_z")}
    raw["observations"] = obs
    with pytest.raises(ValueError,match="recurrence"):
        check_feedback(raw,rows,np.array([nt]))


def test_conditional_coverage_counts_censored_windows():
    from offline_sbi_with_flow_matching.feedback_collection.report import conditional_coverage

    rows = pd.DataFrame({
        "group": ["G11"]*4, "goal_m": [.3]*4,
        "actual_initial_pb_m": [.12, .12, .12, .12],
        "late_bias_m": [-.06, .04, 0., np.nan],
    })
    cells = conditional_coverage(rows)
    assert len(cells) == 1
    cell = cells.iloc[0]
    assert (cell.episodes, cell.late_available) == (4, 3)
    assert (cell.negative_beyond_1cm, cell.within_1cm, cell.positive_beyond_1cm) == (1, 1, 1)
