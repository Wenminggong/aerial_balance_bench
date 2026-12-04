"""Acceptance checks on real archives and causal, label-free prediction paths."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import torch

from ..protocol import REPO, dump_json
from ..scoring import STAT_FIELDS, particle_scores, score_grid
from .data import CFG, SCREEN, projection_bank, split_keys
from .fit import TrainingData, loss_for_batch
from .flows import Correction, infer, observations, raw_stream


def selfcheck(exp, device):
    train_ids = set(exp.data.ids["train"])
    for fold in exp.manifest["splits"]:
        allowed = set(split_keys(fold, "train"))
        for inner in fold["inner"]:
            assert set(split_keys(inner, "train")) | set(split_keys(inner, "test")) == allowed
            assert not set(split_keys(inner, "train")) & set(split_keys(inner, "test"))
        pools = exp.manifest["donors"][str(fold["fold"])]
        assert set(pools) == {f"{g}/{i}" for g, i in allowed}
        for pool in pools.values():
            assert set(pool["ids"]) <= train_ids and abs(sum(pool["probabilities"]) - 1) < 1e-10
    measured = {}
    for seed in (2026, 2027, 2028):
        base = exp.base(seed, device)
        pca = projection_bank(exp, seed, base)
        path = REPO / exp.manifest["weights"][str(seed)]["predictions"]
        archived = pd.read_csv(path)
        cases = [
            *exp.real.values(),
            *(t for t in exp.data.trials("test") if t.trial_id == exp.data.ids["test"][0]),
        ]
        delta = 0.0
        frozen = Correction("frozen_gru").to(device)
        for t in cases:
            _, frames, _ = score_grid(t.times, CFG.score_interval)
            saved = archived[
                (archived.domain == t.domain) & (archived.group == t.group) & (archived.id == t.trial_id)
            ]
            np.testing.assert_array_equal(saved.frame, frames)
            samples = infer(base, frozen, pca, t.values, t.times, frames)
            stats = particle_scores(samples, samples.new_full((len(frames),), t.goal)).cpu().numpy()
            reference = saved[list(STAT_FIELDS)].to_numpy()
            # Tail counts are integer particle counts and can flip at a floating-point boundary.
            np.testing.assert_allclose(stats[:, 5:7], reference[:, 5:7], rtol=0, atol=1 / CFG.particles)
            delta = max(
                delta, float(np.abs(stats[:, [0, 1, 2, 3, 4, 7]] - reference[:, [0, 1, 2, 3, 4, 7]]).max())
            )
        if delta > 1e-4:
            raise ValueError(f"Frozen {seed} differs from published predictions by {delta} m")
        measured[str(seed)] = delta
    t = cases[0]
    x, times, frames = t.values[:90], t.times[:90], np.array([8, 28, 48])
    obs = torch.tensor(x, device=device)[None]
    torch.testing.assert_close(observations(raw_stream(obs, base), base), obs, rtol=0, atol=1e-6)
    reference = infer(base, frozen, pca, x, times, frames).sort(-1).values
    causal, identity = {}, {}
    torch.manual_seed(2026)
    for method in SCREEN:
        net = Correction(method).to(device)
        null = infer(base, net, pca, x, times, frames, noise=0.0).sort(-1).values
        # cuDNN selects different GRU kernels for one original versus eight proxy paths.
        identity[method] = (null - reference).abs().max().item()
        torch.testing.assert_close(null, reference, rtol=0, atol=1e-4)
        with torch.no_grad():
            for param in net.parameters():
                param.add_(0.01 * torch.randn_like(param))
        full = infer(base, net, pca, x, times, frames)
        cropped = infer(base, net, pca, x[:50], times[:50], frames)
        other = replace(t, goal=0.59)
        relabeled = infer(base, net, pca, other.values[:90], other.times[:90], frames)
        torch.testing.assert_close(full, relabeled, rtol=0, atol=1e-6)
        torch.testing.assert_close(full, cropped, rtol=0, atol=1e-5)
        causal[method] = (full - cropped).abs().max().item()
    data = TrainingData(exp, base, pca, device)
    split = exp.manifest["splits"][0]
    batch = data.batch(
        data.indices(split["inner"][0], "train"), exp.manifest["donors"]["0"], np.random.default_rng(7)
    )
    for method in SCREEN[1:]:
        net = Correction(method).to(device)
        loss = loss_for_batch(net, data, batch, torch.Generator(device=device).manual_seed(7))
        loss.backward()
        assert np.isfinite(loss.item()) and all(
            p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()
        )
        assert all(p.grad is None for p in base.parameters())
    info = {
        "passed": True,
        "reference_cases_per_seed": len(cases),
        "frozen_max_error_m": measured,
        "future_prefix_max_error_m": causal,
        "label_swap": True,
        "identity_max_error_m": identity,
        "training_donors_only": True,
        "backward_methods": list(SCREEN[1:]),
    }
    dump_json(exp.root / "selfcheck.json", info)
    return info
