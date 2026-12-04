"""Regression checks for split isolation, causal readouts, FM quadrature and paired inference."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from offline_sbi_with_flow_matching.datasets import Prepared, split_ids, train_scaler
from offline_sbi_with_flow_matching.metrics import METRICS, paired_differences
from offline_sbi_with_flow_matching.models import PosteriorModel, goal_coordinate
from offline_sbi_with_flow_matching.protocol import GOAL_MAX, GROUPS, MODELS, REAL_GROUPS, Protocol, budget
from offline_sbi_with_flow_matching.scoring import particle_scores, score_grid
from offline_sbi_with_flow_matching.training import epoch_batches, update_batch


@pytest.fixture(scope="module", autouse=True)
def small_cpu_fixtures():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_goal_blocks_and_train_only_scaler():
    goals = np.random.default_rng(3).uniform(.1, .6, 2000)
    ids = split_ids(goals, 2026)
    assert [len(v) for v in ids.values()] == [1600, 200, 200]
    assert len(set.union(*map(set, ids.values()))) == 2000
    assert split_ids(goals, 2026) == ids
    rank = np.argsort(np.argsort(goals)) // 10
    for part, size in zip(ids, (8, 1, 1)):
        np.testing.assert_equal(np.bincount(rank[ids[part]]), np.full(200, size))
    features = np.random.default_rng(9).normal(size=(3, 2000, 1, 5)).astype(np.float32)
    scaler = train_scaler(features, ids["train"])
    features[:, ids["test"] + ids["validation"]] = 1e6
    assert train_scaler(features, ids["train"]) == scaler


def test_shared_epoch_schedule_and_budget():
    cfg = Protocol()
    batches = list(epoch_batches(list(range(1600)), 2000, 2, cfg))
    assert len(batches) == 150
    assert len(np.unique(np.concatenate([keys for keys, *_ in batches]))) == 4800
    torch.randn(73)  # network initialization must not perturb data/flow draws
    for a, b in zip(batches, epoch_batches(list(range(1600)), 2000, 2, cfg)):
        for first, second in zip(a, b):
            np.testing.assert_equal(first, second)
        assert np.all((a[1] >= [0, 300, 1200]) & (a[1] < [300, 1200, 1800]))
    assert budget([50])[0]["total_minutes"] == [205., 620]


def test_native_grid_uses_only_available_measurements_and_final_once():
    times = np.array([.017, .199, .207, .392, .41])
    grid, idx, regular = score_grid(times, .2)
    np.testing.assert_allclose(grid, [.2, .4, .41])
    np.testing.assert_equal(idx, [1, 3, 4])
    np.testing.assert_equal(regular, [True, True, False])
    np.testing.assert_equal(score_grid(np.arange(1, 1801) / 60., .2)[1][-2:], [1787, 1799])
    np.testing.assert_equal(score_grid(np.array([.016]), .2)[1], [0])


def test_flow_support_and_analytic_scores():
    goal = torch.tensor([.1, .25, .35, .45, .6])
    torch.testing.assert_close(GOAL_MAX * torch.sigmoid(goal_coordinate(goal)), goal)
    with pytest.raises(ValueError):
        goal_coordinate(torch.tensor([0., .7]))
    model = PosteriorModel("gru_fmpe", {"mean": [0.] * 5, "std": [1.] * 5})
    torch.nn.init.zeros_(model.flow_output[-1].weight)
    torch.nn.init.constant_(model.flow_output[-1].bias, .75)
    history = torch.zeros(3, 64)
    count = 16
    base = torch.distributions.Normal(0., 1.).icdf((torch.arange(count) + .5) / count)
    expected = GOAL_MAX * torch.sigmoid(base + .75)
    torch.testing.assert_close(model.particles(history, count, 5), expected.expand(3, -1))
    s = particle_scores(torch.tensor([[.3, .1], [.25, .25]]), torch.tensor([.2, .30]))
    torch.testing.assert_close(s[:, -1], torch.tensor([.05, .05]))
    torch.testing.assert_close(s[:, 2], torch.tensor([.20, .25]))


@pytest.mark.parametrize("name", MODELS)
def test_microbatch_equivalence(name):
    rng = np.random.default_rng(6)
    data = Prepared(rng.normal(size=(3, 3, 32, 5)).astype(np.float32),
                    np.array([.2, .3, .4], dtype=np.float32), {}, {})
    model = PosteriorModel(name, {"mean": [0.] * 5, "std": [1.] * 5})
    other = deepcopy(model)
    batch = (np.array([0, 4, 8]), np.tile([2, 12, 28], (3, 1)),
             rng.standard_normal((3, 3), dtype=np.float32), rng.random((3, 3), dtype=np.float32))
    for net, micro in ((model, 3), (other, 1)):
        update_batch(net, torch.optim.SGD(net.parameters(), lr=.01), data, batch, micro, Protocol())
    for a, b in zip(model.parameters(), other.parameters()):
        torch.testing.assert_close(a, b)


def test_bootstrap_resamples_matched_sim_ids_across_strengths():
    rows = []
    for domain, groups in (("simulation", GROUPS), ("real", REAL_GROUPS)):
        for j, group in enumerate(groups):
            for i in range(2):
                for m, model in enumerate(MODELS):
                    delta = [1, -1, 0][j] * (2 * i - 1) * m
                    rows.append(dict(model=model, domain=domain, group=group, id=i, goal_m=.3,
                                     window="full", **dict.fromkeys(METRICS, float(delta))))
    table = paired_differences(pd.DataFrame(rows).sample(frac=1, random_state=1), 128, 2026)
    macro = table[(table.domain == "simulation") & (table.group == "macro")]
    np.testing.assert_equal(macro[["delta", "ci_low", "ci_high"]].to_numpy(), np.zeros((len(METRICS), 3)))


def test_formal_entrypoints_on_synthetic_trials(tmp_path, monkeypatch):
    # One synthetic batch per model. Uses the same freeze/evaluate/report code as a formal run.
    import offline_sbi_with_flow_matching.evaluation as evaluation
    from offline_sbi_with_flow_matching.reporting import report
    from offline_sbi_with_flow_matching.selfcheck import _fixture_trials
    from offline_sbi_with_flow_matching.training import load_frozen, train

    x = np.random.default_rng(7).normal(0, .01, size=(3, 3, 1800, 5)).astype(np.float32)
    ids = {"train": [0], "validation": [1], "test": [2]}
    data = Prepared(x, np.array([.3, .35, .4], dtype=np.float32), ids,
                    {"normalizer": train_scaler(x, ids["train"]), "fingerprint": "fixture"})
    fixtures = [t for t in _fixture_trials() if t.domain == "real"]
    monkeypatch.setattr(evaluation, "real_trials", lambda: (fixtures, {}))
    cfg = replace(Protocol(), epochs=1, batch_size=3, score_interval_s=5., validation_interval_s=5.,
                  heun_steps=1, score_particles=8, validation_particles=8, bootstrap_draws=32)
    for name in MODELS:
        result = train(tmp_path, data, name, torch.device("cpu"), cfg)
        assert result["optimizer_updates"] == result["best_epoch"] == 1
    wrong = replace(data, audit={**data.audit, "fingerprint": "another snapshot"})
    with pytest.raises(ValueError, match="mismatch"):
        load_frozen(tmp_path / "models/gru_fmpe/best.pt", "gru_fmpe", wrong, torch.device("cpu"), cfg)
    assert evaluation.evaluate(tmp_path, data, torch.device("cpu"), cfg)["real_trials"] == len(fixtures)
    assert report(tmp_path).is_file()
    differences = pd.read_csv(tmp_path / "analysis/paired_differences.csv")
    assert set(differences["window"]) == {"first_5s", "5_to_20s", "20_to_30s", "full"}
