"""Regression checks for the ablations, paired-seed statistics and resumable suite."""
from __future__ import annotations

import json
import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from offline_sbi_with_flow_matching import evaluation, suite, training
from offline_sbi_with_flow_matching.datasets import Prepared, Trial, train_scaler
from offline_sbi_with_flow_matching.models import PosteriorModel
from offline_sbi_with_flow_matching.protocol import (GROUPS, MIN_DERIVATIVE, MODELS, PRIOR, REAL_GROUPS,
                                                      SPLINE_BINS, TRAIN_SEEDS, VARIANTS, Protocol)
from offline_sbi_with_flow_matching.scoring import prior_replay
from offline_sbi_with_flow_matching.selfcheck import _fixture_trials
from offline_sbi_with_flow_matching.suite_reporting import comparisons, report_suite
from offline_sbi_with_flow_matching.suite_selfcheck import spline_check, suite_selfcheck


@pytest.fixture(scope="module", autouse=True)
def small_cpu_models():
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(threads)


def test_rqs_exact_normal_likelihood_and_knots():
    assert spline_check()["max_roundtrip_error"] < 1e-9
    model = PosteriorModel("gru_rqs", {"mean": [0.] * 5, "std": [1.] * 5})
    output = model.spline.network[-1]
    with torch.no_grad():
        output.weight.zero_()
        output.bias.zero_()
        output.bias[2*SPLINE_BINS:].fill_(math.log(math.expm1(1 - MIN_DERIVATIVE)))
    y = torch.tensor([-5., -.3, 0., .2, 4., 6.])
    history = torch.randn(len(y), 64)
    loss = model.spline.negative_log_likelihood(history, y)
    torch.testing.assert_close(loss, (.5 * (y.square() + math.log(2 * math.pi))).mean())
    loss.backward()
    assert torch.isfinite(output.bias.grad).all() and output.bias.grad.abs().sum() > 0
    torch.testing.assert_close(model.particles(history, 32, 1), model.particles(history, 32, 32))


@pytest.mark.parametrize("name", ["gru_fmpe_no_vh", "transformer_fmpe_no_vh"])
def test_velocity_ablation_excludes_input_and_scaler(name):
    model = PosteriorModel(name, {"mean": [0, 1, 2, 3, float("nan")], "std": [1, 2, 3, 4, 0]})
    assert model.input_mean.tolist() == [0, 1, 2, 3]
    data = torch.randn(2, 20, 5, requires_grad=True)
    history = model.encode(data)
    grad = torch.autograd.grad(history[:, -1].square().sum(), data)[0]
    assert torch.isfinite(history).all() and grad[..., 4].count_nonzero() == 0
    assert grad[..., :4].count_nonzero() > 0
    changed = data.detach().clone()
    changed[..., 4] = float("nan")
    torch.testing.assert_close(model.encode(changed), history, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device not visible")
def test_cuda_short_step_and_quantiles():
    rng = np.random.default_rng(7)
    values = rng.normal(size=(3, 1, 40, 5)).astype(np.float32)
    data = Prepared(values, np.array([.3], dtype=np.float32), {}, {})
    cuts = np.tile([3, 17, 35], (3, 1))
    batch = (np.arange(3), cuts, rng.standard_normal(cuts.shape, dtype=np.float32),
             rng.random(cuts.shape, dtype=np.float32))
    for name in VARIANTS:
        torch.manual_seed(2026)
        model = PosteriorModel(name, {"mean": [0.] * 5, "std": [1.] * 5}).cuda()
        loss = training.update_batch(model, torch.optim.AdamW(model.parameters()), data, batch, 2, Protocol())
        with torch.no_grad():
            history = model.encode(torch.from_numpy(values[:, 0]).cuda())[:, -1]
            samples = model.particles(history, 128, 16)
        assert math.isfinite(loss) and torch.isfinite(samples).all()
        assert (samples > 0).all() and (samples < .7).all() and (samples.diff(dim=-1) >= 0).all()


def test_schedules_prior_and_contrast_signs():
    cfg = Protocol()
    first = next(training.epoch_batches(list(range(100)), 100, 1, cfg))
    other = next(training.epoch_batches(list(range(100)), 100, 1, replace(cfg, seed=2027)))
    assert not np.array_equal(first[0], other[0]) and not np.array_equal(first[1], other[1])
    trial = _fixture_trials()[0]
    g = [.0, .10, .25, .35, .45, .60, .70]
    scores = [r.statistics[0] for r in prior_replay([replace(trial, goal=v) for v in g], 1.)]
    np.testing.assert_allclose([s[-1] for s in scores], [.1+1/6, 1/6, .0616666667, 1/24, .0616666667, 1/6, .1+1/6])
    np.testing.assert_allclose(scores[0][:7], [.125, .225, .35, .475, .575, 0., 0.])

    rows = []
    for domain, groups in (("simulation", GROUPS), ("real", REAL_GROUPS)):
        for j, group in enumerate(groups):
            for i in range(2):
                key = dict(domain=domain, group=group, id=i, goal_m=.25+.1*i, window="full")
                rows.append({**key, "model": PRIOR, "seed": None, "crps": .07})
                for k, seed in enumerate(TRAIN_SEEDS):
                    # Opposite ID effects in weak/middle cancel only with shared paired bootstrap draws.
                    shift = [.002, -.002, 0][j] * (2*i - 1)
                    scores = [.03, .04, .03 + .01*k + shift, .06, .02, .05]
                    for name, value in zip(VARIANTS, scores):
                        rows.append({**key, "model": name, "seed": seed, "crps": value})
    eps = pd.DataFrame(rows).sample(frac=1, random_state=3)
    intervals, seeds = comparisons(eps, 128)
    macro = intervals[(intervals.domain == "simulation") & (intervals.group == "macro")].set_index("contrast")
    np.testing.assert_allclose(macro.loc["velocity_gru", ["delta", "ci_low", "ci_high", "seed_sd"]].astype(float),
                               [.01, .01, .01, .01], atol=1e-15)
    for key, expected in (("head_gru", -.01), ("interaction_velocity", .01), ("interaction_head", .02),
                          ("encoder_fmpe", .01), ("skill_gru_fmpe", .04)):
        assert macro.loc[key, "delta"] == pytest.approx(expected)
    assert macro.n_trials.eq(6).all() and set(seeds.seed) == set(TRAIN_SEEDS)
    with pytest.raises(ValueError, match="Unpaired"):
        comparisons(eps.drop(eps[eps.model == "gru_rqs"].index[0]), 8)


def test_formal_suite_on_synthetic_data(tmp_path, monkeypatch):
    # Exercise actual publication, best-weight selection, verification, replay and report on short fixtures.
    cfg = replace(Protocol(), epochs=1, batch_size=3, score_particles=8, validation_particles=8,
                  score_interval_s=5., validation_interval_s=5., heun_steps=2, bootstrap_draws=32)
    x = np.random.default_rng(8).normal(0, .03, size=(3, 5, 120, 5)).astype(np.float32)
    ids = {"train": [0, 1, 2], "validation": [3], "test": [4]}
    data = Prepared(x, np.linspace(.25, .45, 5).astype(np.float32), ids,
                    {"normalizer": train_scaler(x, ids["train"]), "fingerprint": "synthetic-snapshot"})
    def trials(part):
        return [Trial("simulation", group, i, x[j, i], np.arange(1, 121)/4., float(data.goals[i]))
                for j, group in enumerate(GROUPS) for i in ids[part]]

    def short_batches(ids, n_envs, epoch, settings):
        rng = np.random.default_rng([settings.seed, epoch])
        cuts = np.tile([5, 45, 105], (3, 1))
        yield np.arange(3)*n_envs + ids, cuts, rng.standard_normal(cuts.shape, dtype=np.float32), rng.random(cuts.shape, dtype=np.float32)

    monkeypatch.setattr(Prepared, "open", classmethod(lambda cls, path: data))
    monkeypatch.setattr(data, "trials", trials)
    monkeypatch.setattr(training, "epoch_batches", short_batches)
    humans = [t for t in _fixture_trials() if t.domain == "real"]
    monkeypatch.setattr(evaluation, "real_trials", lambda: (humans, {}))
    source, root = tmp_path / "original", tmp_path / "suite"
    cpu = torch.device("cpu")
    for name in MODELS:
        training.train(source, data, name, cpu, cfg)
    evaluation.evaluate(source, data, cpu, cfg)
    initial = suite.init_suite(root, source, cfg)
    assert [initial[k] for k in ("jobs", "reused", "remaining_training_jobs")] == [18, 2, 16]
    experiment = suite.open_suite(root, cfg)
    with pytest.raises(ValueError, match="selfcheck"):
        suite.train_suite(experiment, [2026], cpu)
    monkeypatch.setattr(suite, "real_trials", lambda: pytest.fail("Real replay before all models are frozen"))
    with pytest.raises(FileNotFoundError, match="18 frozen"):
        suite.evaluate_suite(experiment, cpu)
    check = suite_selfcheck(experiment)
    assert check["synthetic_real_trials"] == 21
    first = suite.train_suite(experiment, [2026], cpu)
    assert len(first["trained"]) == 4 and len(first["verified_existing"]) == 2 and first["remaining_jobs"] == 12
    assert suite.train_suite(experiment, [2026], cpu)["trained"] == []
    with pytest.raises(FileNotFoundError, match="18 frozen"):
        suite.evaluate_suite(experiment, cpu)
    assert len(suite.train_suite(experiment, [2027, 2028], cpu)["trained"]) == 12
    assert suite.init_suite(root, source, cfg)["remaining_training_jobs"] == 0
    folder = experiment.model_dir(2027, "gru_fmpe_no_vh")
    info = json.loads((folder / "training.json").read_text())
    assert info["seed"] == 2027 and info["split_seed"] == 2026 and len(info["spec"]["features"]) == 4
    assert {"training_seconds", "validation_seconds"} <= set(pd.read_csv(folder / "history.csv").columns)
    monkeypatch.setattr(suite, "real_trials", lambda: (humans, {}))
    assert suite.evaluate_suite(experiment, cpu)["models"] == 18
    assert suite.evaluate_suite(experiment, cpu)["real_trials"] == 6
    assert report_suite(experiment) == root / "report.md"
    assert report_suite(experiment).read_text().count("真人宏平均") > 0
    summary = pd.read_csv(root / "analysis/summary.csv")
    macro = summary[(summary.domain == "real") & (summary.group == "macro")]
    assert set(macro.model) == {*VARIANTS, PRIOR} and macro.n_trials.eq(6).all()
    assert len(macro[macro.model == PRIOR]) == 4
    assert (root / "analysis/real_trial_skill.png").is_file()
    assert not (root / "prepared").exists() and not (root / "seeds/2026/models/gru_fmpe").exists()
    archive = root / "evaluation/2027/gru_rqs/predictions.csv.gz"
    with archive.open("ab") as stream:
        stream.write(b"corrupted fixture")
    with pytest.raises(ValueError, match="archive changed"):
        report_suite(experiment)
    with (folder / "history.csv").open("a") as f:
        f.write("changed")
    with pytest.raises(ValueError, match="checksum"):
        suite.train_suite(experiment, [2027], cpu, ["gru_fmpe_no_vh"])
