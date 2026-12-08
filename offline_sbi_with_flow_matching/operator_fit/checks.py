"""Numerical and split isolation checks for the conditional action replay."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from ..protocol import DT, REAL_GROUPS, dump_json
from .data import SOURCES, fingerprint, load_operator
from .metrics import balanced
from .models import Gains, Timing, gain_bank, pid_commands, predict, timing_response
from .runner import manifest_for
from .search import FeedbackBank, PidBank, best_index, inner_search


def check_response():
    x = np.r_[np.zeros(8), np.ones(38)][:, None]
    for delay in (0, 4):
        for tau in (0.0, 0.2):
            timing = Timing(0.0, tau, delay)
            y, init = timing_response(x, timing)
            count = np.maximum(np.arange(len(x)) - (8 + delay) + 1, 0)
            expected = (count > 0).astype(float) if tau == 0 else -np.expm1(-count * DT / tau)
            np.testing.assert_allclose(y[:, 0], expected, atol=1e-12)
            if tau:
                np.testing.assert_allclose(init, np.exp(-np.arange(1, len(x) + 1) * DT / tau))
            else:
                assert not init.any()
    y, _ = timing_response(np.ones_like(x), Timing(0.5, 0.0, 4))
    np.testing.assert_allclose(y[:, 0], -np.expm1(-np.maximum(np.arange(len(x)) - 4, 0) * DT / 0.5))


def check_pid(record):
    gains = [gain_bank(False)[512], gain_bank(False)[-1], gain_bank(True)[5], gain_bank(True)[512]]
    commands = pid_commands(record, record.goal, gains)
    for g, row in zip(gains, commands):
        np.testing.assert_allclose(row, g.command(record, record.goal), atol=1e-10, rtol=1e-10)
    bank = PidBank(
        [record], "bounded_pid", "goal", gains, startups=(0.0, 0.5), taus=(0.0, 0.2), delays=(0, 18)
    )
    beta = np.full_like(bank.xy[0], -0.0123)
    for t in range(len(bank.timings)):
        expected = bank.mse(0, beta)
        for p in range(len(gains)):
            for s in range(2):
                y = predict(record, bank.config(t, p, s, beta), s)
                np.testing.assert_allclose(
                    expected[t, p, s], np.mean((y - record.velocity[:, s]) ** 2), atol=5e-13, rtol=1e-10
                )


def check_isolation(records, split):
    ids = split["train"]
    test = split["test"][0]
    modified = list(records)
    r = records[test]
    modified[test] = replace(r, velocity=r.velocity + 2.0)
    timing = (Timing(0.0, 0.0, 0), Timing(0.5, 0.2, 4))
    for constructor in (
        lambda rs: FeedbackBank(rs, "goal", timing, (1e-4,)),
        lambda rs: PidBank(
            rs, "pid", "goal", [Gains(0.3, 3.0, 0.4, 0.7, None)], startups=(0.0,), taus=(0.0,), delays=(0, 4)
        ),
    ):
        configs = []
        for rs in (records, modified):
            bank = constructor(rs)
            risk, _, beta = inner_search(bank, ids, standard_error=False)
            t, p = best_index(risk[:, :, 0], bank.timings, "delay_lag")
            configs.append(bank.config(t, p, 0, beta))
        assert configs[0] == configs[1]
        np.testing.assert_array_equal(predict(r, configs[0], 0), predict(modified[test], configs[1], 0))


def selfcheck(root: Path) -> Path:
    m = manifest_for(root)
    check_response()
    first_configs = []
    all_records = {g: load_operator(g) for g in REAL_GROUPS}
    for group, (records, audit) in all_records.items():
        op = m["operators"][group]
        assert fingerprint(audit) == fingerprint(op["audit"])
        occurrence = []
        for split in op["splits"].values():
            train, test = map(set, (split["train"], split["test"]))
            assert not train & test and train | test == set(range(len(records)))
            assert len({records[i].goal for i in test}) == len(test) == 3
            occurrence.extend(test)
        assert sorted(occurrence) == list(range(len(records)))
        check_pid(records[0])
        check_isolation(records, op["splits"]["fold_1"])
    # Change the other participant's observations and repeat an A-only fit and replay.
    a, b = REAL_GROUPS
    for other in (all_records[b][0], [replace(r, velocity=r.velocity - 1.0) for r in all_records[b][0]]):
        by_group = {a: all_records[a][0], b: other}
        split = m["operators"][a]["splits"]["fold_1"]
        bank = FeedbackBank(by_group[a], "goal", (Timing(0.0, 0.05, 18),), (1e-6,))
        _, _, beta = inner_search(bank, split["train"], standard_error=False)
        cfg = bank.config(0, 0, 0, beta)
        first_configs.append((cfg, predict(by_group[a][split["test"][0]], cfg, 0)))
    assert first_configs[0][0] == first_configs[1][0]
    np.testing.assert_array_equal(first_configs[0][1], first_configs[1][1])
    rows = [
        {"group": g, "goal": r.goal, "method": "example", "error": e}
        for g, e in zip(REAL_GROUPS, (0.02, 0.04))
        for r in all_records[g][0]
    ]
    macro = balanced(pd.DataFrame(rows), ["error"], ["method"]).set_index("group").loc["macro", "error"]
    np.testing.assert_allclose(macro, 0.03)
    path = root / "selfcheck.json"
    dump_json(
        path,
        dict(
            passed=True,
            sources=SOURCES,
            checks=[
                "goal-balanced disjoint complete holdouts",
                "step, delay, startup, initial response",
                "scalar archived PID vs batched recurrence",
                "PID moments vs explicit two-source trajectory losses",
                "held-out hand labels after initialization",
                "operator isolation",
                "hand-computed macro average",
            ],
        ),
    )
    return path
