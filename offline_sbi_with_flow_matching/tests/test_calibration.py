"""Regression tests for donor restrictions, online transports and paired inference."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from offline_sbi_with_flow_matching.calibration.data import PHASES, REPLICATE, SCREEN, donors
from offline_sbi_with_flow_matching.calibration.flows import (
    Correction,
    infer,
    normal_points,
    observations,
    proxy_noise,
    raw_stream,
)
from offline_sbi_with_flow_matching.calibration.report import (
    BAYES,
    FROZEN,
    PRIOR,
    contrasts,
    decisions,
    precision_contrasts,
)
from offline_sbi_with_flow_matching.models import PosteriorModel
from offline_sbi_with_flow_matching.protocol import GROUPS, REAL_GROUPS


@pytest.fixture(scope="module")
def cpu_case():
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(9)
        model = PosteriorModel(
            "gru_fmpe", {"mean": [0.03, 0.1, -0.1, 0.04, 0.01], "std": [0.4, 0.2, 0.3, 0.5, 0.15]}
        ).eval()
        rng = np.random.default_rng(11)
        values = rng.normal(0.0, 0.1, (71, 5)).astype(np.float32)
        values[1:, 0] = values[:-1, 3]
        times = np.cumsum(rng.uniform(0.015, 0.025, len(values)))
        bank = {"mean": torch.zeros(64), "scale": torch.ones(4), "basis": torch.eye(64, 4)}
        yield model, values, times, bank
    torch.set_num_threads(threads)


def test_donors_truncate_training_ids_then_weight_initial_positions():
    features = np.zeros((3, 5, 2, 5), dtype=np.float32)
    features[:, :, 0, 0] = [0.40, 0.42, 0.58, 0.40, 0.40]
    source = SimpleNamespace(
        ids={"train": [0, 1, 2, 3]}, features=features, goals=np.array([0.35, 0.356, 0.35, 0.38, 0.35])
    )
    pool = donors(source, 0.35, 0.4)
    assert pool["ids"] == [0, 1, 2]
    weights = np.exp(-0.5 * (np.array([0, 1.2, 0]) ** 2 + np.array([0, 0.2, 1.8]) ** 2))
    np.testing.assert_allclose(pool["probabilities"], weights / weights.sum(), rtol=3e-7)
    assert 1 < pool["effective_ids"] < 3
    assert not pool["outside_initial_range"] and donors(source, 0.35, 0.02)["outside_initial_range"]
    with pytest.raises(ValueError, match="No training donor"):
        donors(source, 0.6, 0.4)
    assert PHASES["screen"] == ((2026,), SCREEN) and PHASES["replicate"] == ((2027, 2028), REPLICATE)


def test_observation_roundtrip_and_noise_prefix(cpu_case):
    base, values, _, _ = cpu_case
    x = torch.tensor(values)[None]
    stream = raw_stream(x, base)
    torch.testing.assert_close(observations(stream, base), x)
    changed = observations(stream + torch.randn_like(stream), base)
    torch.testing.assert_close(changed[:, 1:, 0], changed[:, :-1, 3], rtol=0, atol=0)
    device = base.input_mean.device
    torch.testing.assert_close(proxy_noise(3, 4, device), proxy_noise(6, 19, device)[:3, :4], rtol=0, atol=0)
    assert not torch.equal(proxy_noise(2, 5, device)[0], proxy_noise(2, 5, device)[1])


@pytest.mark.parametrize("method", SCREEN)
def test_corrections_recover_base_and_only_use_observed_prefixes(cpu_case, method):
    base, values, times, bank = cpu_case
    frames = np.array([1, 9, 20])
    net = Correction(method)
    common = {"particles": 32, "draws": 4, "base_steps": 3, "steps": 3}
    null = infer(base, net, bank, values, times, frames, noise=0.0, **common)
    with torch.no_grad():
        h = base.encode(torch.tensor(values)[None])[0, frames]
        source = base.particles(h, 32, 3)
        torch.testing.assert_close(null.sort(-1).values, source.sort(-1).values, atol=2e-6, rtol=0)
        for p in net.parameters():
            p.add_(0.15 * torch.randn_like(p))
    full = infer(base, net, bank, values.astype(np.float64), times, frames, **common)
    prefix = infer(base, net, bank, values[:21], times[:21], frames, **common)
    torch.testing.assert_close(full, prefix, rtol=0, atol=2e-6)
    assert full.shape == (3, 32) and ((full > 0) & (full < 0.70)).all()
    assert not torch.allclose(full, null)


def test_goal_transport_analytic_logit_shift_and_input_validation(cpu_case):
    base, values, times, bank = cpu_case
    net = Correction("g_only")
    with torch.no_grad():
        net.g.net[-1].bias.fill_(0.65)
    z = normal_points(32, torch.device("cpu")).repeat(2, 1)
    kw = {"particles": 32, "base_logits": z}
    given = infer(base, net, bank, values, times, [4, 15], **kw)
    torch.testing.assert_close(given, 0.7 * torch.sigmoid(z + 0.65))
    with pytest.raises(ValueError, match="indices"):
        infer(base, net, bank, values, times, [-1, 8], **kw)
    with pytest.raises(ValueError, match="Unknown calibration"):
        Correction("joint_typo")


def test_bootstrap_uses_full_paired_ids_and_prespecified_thresholds():
    rows = []
    for domain, groups in (("simulation", GROUPS), ("real", REAL_GROUPS)):
        for j, group in enumerate(groups):
            for i in range(2):
                for window in ("first_5s", "20_to_30s"):
                    keys = dict(domain=domain, group=group, id=i, goal_m=0.25 + 0.1 * i, window=window)
                    for method in (FROZEN, PRIOR, BAYES, "g_only"):
                        if method == BAYES and domain != "real":
                            continue
                        delta = 0.0
                        if method == "g_only":
                            if domain == "simulation":
                                delta = [0.01, -0.01, 0.0][j] * (1 - 2 * i)
                            else:
                                delta = -0.02 if window == "first_5s" else 0.009
                        rows.append({**keys, "model": method, "crps": 0.1 + delta, "mae": 0.1 + delta})
    trial = pd.DataFrame(rows).sample(frac=1.0, random_state=33)
    ci, _ = contrasts(trial, ("g_only",))
    sim = ci[(ci.reference == FROZEN) & (ci.domain == "simulation") & (ci.group == "macro")]
    np.testing.assert_allclose(sim[["delta", "low025", "upper975"]], 0.0, atol=1e-15)
    assert set(sim.n_trials) == {6}
    row = decisions(ci, ("g_only",)).iloc[0]
    assert row.early_supported and row.late_preserved and not row.primary
    with pytest.raises(ValueError, match="Different trials"):
        contrasts(trial.drop(index=trial[trial.model.eq("g_only")].index[0]), ("g_only",))


def test_high_resolution_comparison_uses_matched_reference_once_per_seed():
    rows = []
    for seed in (2026, 2027):
        for group in REAL_GROUPS:
            for method, delta in (("g_only", -0.01), ("joint_latent", -0.03)):
                base = 0.10 + 0.01 * (seed - 2026)
                rows.append(
                    dict(
                        seed=seed,
                        domain="real",
                        group=group,
                        id=3,
                        goal_m=0.25,
                        window="first_5s",
                        model=method,
                        crps=base + delta,
                        mae=base + delta,
                        frozen_crps=base,
                        frozen_mae=base,
                    )
                )
    table = pd.DataFrame(rows)
    ci = precision_contrasts(table, ("g_only", "joint_latent"))
    sub = ci[(ci.model == "joint_latent") & (ci.group == "macro") & (ci.metric == "crps")].set_index(
        "reference"
    )
    assert sub.loc["g_only", "delta"] == pytest.approx(-0.02)
    assert sub.loc[FROZEN, "delta"] == pytest.approx(-0.03)
    assert (sub.n_trials == 2).all()
    table.loc[0, "frozen_crps"] += 0.01
    with pytest.raises(ValueError, match="frozen reference differs"):
        precision_contrasts(table, ("g_only", "joint_latent"))
