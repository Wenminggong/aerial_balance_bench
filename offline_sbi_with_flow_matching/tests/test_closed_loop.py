from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from baselines.random_policy import RandomPolicy, RandomPolicyCfg
from offline_sbi_with_flow_matching.closed_loop.analysis import I, paired_comparisons, score, whole_disturbance_gates
from offline_sbi_with_flow_matching.closed_loop.protocol import GATES
from offline_sbi_with_flow_matching.closed_loop.simulation import FIELDS


def test_archived_ou_keeps_height_feedback_live_and_private_rng_untouched():
    policy = RandomPolicy(RandomPolicyCfg(max_acc=10., max_velocity=.1), 2, "cpu", 1 / 60)
    obs = torch.zeros(2, 11)
    obs[:, 6] = torch.tensor([-.02, .03])
    state = policy.noise_generator.get_state()
    a = policy.act(obs, ou_velocity=torch.full((2,), .01))
    torch.testing.assert_close(a[:, 0], torch.tensor([.03, -.02]))
    assert torch.equal(policy.noise_generator.get_state(), state)


def test_random_hover_collector_archives_optional_feedback_diagnostics():
    from scripts.random_policy_eval import _collect_step_extras
    base = {"pb": torch.tensor([.4])}
    assert set(_collect_step_extras({"step": base})) == {"pb"}
    result = _collect_step_extras({"step": {**base, "human_feedback_delayed_z": torch.tensor([-.03])}})
    assert result["human_feedback_delayed_z"] == pytest.approx([-.03])


def test_early_failure_and_zero_initial_error_are_scored_per_disturbance():
    m = dict(steps=1800, p0=.35, gates=GATES, goals=[.25, .35, .45])
    rows = []
    for ou_id in range(12):
        for g in m["goals"]:
            fail = ou_id >= 10 and g == .35
            steps = 40 if fail else 1800
            trace = np.zeros((steps, len(FIELDS)))
            trace[0, I["pb_before"]] = .35
            trace[:, I["pb"]] = g
            trace[1:, I["pb_before"]] = trace[:-1, I["pb"]]
            trace[-1, I["terminated" if fail else "truncated"]] = 1
            trace[-1, I["termination_ball"]] = fail
            result = score(trace, 0., g, {"mode": "disabled"}, m)
            if fail:
                assert result["reason"] == "ball" and np.isnan(result["late_mae_m"])
            else:
                assert result["late_improvement_m"] == pytest.approx(abs(.35 - g))
            rows.append(dict(profile="example", goal=g, ou_id=ou_id, **result))
    trials = pd.DataFrame(rows)
    pairs, profiles = whole_disturbance_gates(trials, m)
    assert len(pairs) == 12 and profiles.iloc[0].passes == 10 and profiles.iloc[0].profile_pass
    with pytest.raises(ValueError, match="three different goals"):
        whole_disturbance_gates(trials.iloc[1:], m)


def test_all_goal_bootstrap_keeps_only_complete_paired_disturbances():
    goals = [.25, .35, .45]
    rows = []
    for id_ in range(3):
        for g in goals:
            for name, v in (("A", .03), ("B", .1), ("zero", .2), ("middle_pid", .015)):
                missing = (name, id_, g) in {("A", 0, .25), ("zero", 1, .45)}
                rows.append(dict(ou_id=id_, goal=g, profile=name, early_mae_m=v,
                                 late_mae_m=np.nan if missing else v, goal_pass=not missing))
    contrasts = paired_comparisons(pd.DataFrame(rows), dict(goals=goals, seed=2026))
    row = contrasts.query("goal == 'all' and profile == 'A' and reference == 'zero' and metric == 'late_mae_m'").iloc[0]
    assert row.paired_n == 1 and row.difference == pytest.approx(-.17)
