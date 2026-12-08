"""Regression tests for nested personal fits, temporal causality and trial weighting."""

from __future__ import annotations

from dataclasses import replace
import json

import numpy as np
import pytest

from offline_sbi_with_flow_matching.operator_fit import runner
from offline_sbi_with_flow_matching.operator_fit.checks import check_response
from offline_sbi_with_flow_matching.operator_fit.data import GOALS, Record, goal_weights, splits
from offline_sbi_with_flow_matching.operator_fit.models import (
    Gains,
    Timing,
    feedback_inputs,
    pid_commands,
    predict,
    timing_response,
)
from offline_sbi_with_flow_matching.operator_fit.search import FeedbackBank, PidBank, best_index, inner_search
from offline_sbi_with_flow_matching.protocol import DT, REAL_GROUPS, dump_json, publish_directory


def recordings(group, repeats=3):
    records = []
    for g in GOALS:
        for rep in range(1, repeats + 1):
            t = np.arange(1, 122) * DT + 0.1
            states = np.column_stack(
                (0.31 + 0.04 * np.sin(t + rep), 0.04 * np.cos(t + rep), 0.03 * np.cos(2 * t))
            )
            y = 0.22 * (states[:, 0] - g) + 0.35 * states[:, 1] - 1.15 * states[:, 2] + 0.012 * rep
            records.append(
                Record(
                    group,
                    len(records),
                    rep,
                    g,
                    float(states[0, 0]),
                    states,
                    0.23 * np.sin(t),
                    t,
                    0.1,
                    np.array([0.02, -0.015]),
                    np.column_stack((y, 0.7 * y - 0.002)),
                )
            )
    return records


def test_controller_and_time_response():
    check_response()
    r = recordings(REAL_GROUPS[0])[0]
    gains = [Gains(0.3, 3.0, 0.5, 0.7, None), Gains(0.15, 2.0, 0.0, 0.0, 0.01)]
    cmds = pid_commands(r, r.goal, gains)
    np.testing.assert_allclose(cmds, [g.command(r, r.goal) for g in gains], atol=1e-12)
    bank = PidBank([r], "bounded_pid", "goal", gains, startups=(0.0, 0.25), taus=(0.0, 0.3), delays=(0, 18))
    for t in range(len(bank.timings)):
        beta = np.full_like(bank.xy[0], 0.012)
        mse = bank.mse(0, beta)
        for p in range(2):
            for s in range(2):
                cfg = bank.config(t, p, s, beta)
                v = predict(r, cfg, s)
                np.testing.assert_allclose(mse[t, p, s], np.mean((v - r.velocity[:, s]) ** 2), atol=1e-12)
                mutated = r.states.copy()
                mutated[60:] += 1
                np.testing.assert_array_equal(predict(replace(r, states=mutated), cfg, s)[:60], v[:60])


def test_inner_loss_matches_direct_trial_weighted_fit():
    rs = recordings(REAL_GROUPS[0])
    train = np.array(splits(rs)["fold_1"]["train"])
    timings = (Timing(0.0, 0.0, 0), Timing(0.25, 0.1, 4))
    ridge = 1e-4
    bank = FeedbackBank(rs, "goal", timings, (ridge,))
    risk, se, _ = inner_search(bank, train, standard_error=True)
    for j, tm in enumerate(timings):
        held = []
        for val in train:
            others = train[train != val]
            weights = goal_weights(bank.goals[others])
            xs, ys = [], []
            for idx, w in zip(others, weights):
                r = rs[idx]
                x, initial = timing_response(feedback_inputs(r, r.goal), tm)
                xs.append(x * np.sqrt(w / len(x)))
                ys.append((r.velocity - initial[:, None] * r.initial) * np.sqrt(w / len(x)))
            xs.append(np.diag(np.sqrt([ridge, ridge, ridge, 0.0])))
            ys.append(np.zeros((4, 2)))
            coefficients = np.linalg.lstsq(np.vstack(xs), np.vstack(ys), rcond=None)[0]
            r = rs[val]
            x, initial = timing_response(feedback_inputs(r, r.goal), tm)
            error = initial[:, None] * r.initial + x @ coefficients - r.velocity
            held.append(np.sqrt(np.mean(error**2, axis=0)))
        by_goal = np.array(held).reshape(3, 2, 2)
        np.testing.assert_allclose(risk[j, 0], by_goal.mean(axis=(0, 1)), atol=1e-12)
        np.testing.assert_allclose(
            se[j, 0], np.sqrt((by_goal.var(axis=1, ddof=1) / 2).sum(axis=0)) / 3, atol=1e-12
        )


def test_same_fold_test_labels_cannot_select_or_fit_a_model():
    rs = recordings(REAL_GROUPS[0])
    split = splits(rs)["fold_1"]
    cfgs = []
    for changed in (False, True):
        local = [
            replace(r, velocity=r.velocity + 3.0) if changed and i in split["test"] else r
            for i, r in enumerate(rs)
        ]
        bank = FeedbackBank(local, "blind", (Timing(0.0, 0.0, 0), Timing(0.0, 0.1, 4)), (1e-4, 1e-2))
        risk, _, beta = inner_search(bank, split["train"], standard_error=False)
        t, p = best_index(risk[:, :, 0], bank.timings, "delay_lag")
        cfgs.append(bank.config(t, p, 0, beta))
    assert cfgs[0] == cfgs[1]
    with pytest.raises(ValueError, match="one operator"):
        FeedbackBank(rs + recordings(REAL_GROUPS[1]), "goal")


def test_normal_fit_entry_is_isolated_and_resumable(tmp_path, monkeypatch):
    # Use the production preparation/membership, dispatch, completion and resume paths.
    a, b = REAL_GROUPS
    data = {a: recordings(a, 4), b: recordings(b)}
    calls = []

    def read(group):
        calls.append(group)
        records = data[group]
        return records, {"checksum": float(sum(r.velocity.sum() for r in records))}

    monkeypatch.setattr(runner, "load_operator", read)
    monkeypatch.setattr(runner, "protocol_spec", lambda: {"test_protocol": 1})

    def banks(records):
        yield FeedbackBank(records, "goal", (Timing(0.0, 0.0, 0),), (1e-4,))

    monkeypatch.setattr(runner, "make_banks", banks)

    def save(directory, records, split, banks, signature, full):
        risk, _, beta = inner_search(banks[0], split["train"], standard_error=full)
        cfg = banks[0].config(0, 0, 0, beta)
        with publish_directory(directory) as staged:
            dump_json(
                staged / "answer.json",
                {
                    "cfg": cfg,
                    "risk": risk.tolist(),
                    "pred": [predict(records[i], cfg, 0).tolist() for i in split["test"]],
                },
            )
            runner.seal(staged, signature)

    monkeypatch.setattr(runner, "fit_split", save)
    outputs = []
    for j in range(2):
        root = tmp_path / str(j)
        if j:
            data[b] = [replace(r, velocity=r.velocity - 5.0) for r in data[b]]
        runner.prepare(root)
        calls.clear()
        runner.fit_operator(root, a)
        assert calls == [a]
        outputs.append([json.loads(p.read_text()) for p in sorted(root.glob(f"{a}/fold_*/answer.json"))])
        assert len(outputs[-1]) == 4
        runner.fit_operator(root, a)
    assert outputs[0] == outputs[1]
    path = root / a / "fold_1" / "answer.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="Changed artifact"):
        runner.fit_operator(root, a)
