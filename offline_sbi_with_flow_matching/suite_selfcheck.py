"""CPU acceptance using short simulation prefixes and disposable synthetic evaluation archives."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from refine_offline_human_intent_estimation.data.core import sha256
from .evaluation import save_predictions
from .models import PosteriorModel
from .protocol import (GOAL_MAX, GROUPS, MODELS, PRIOR, ROOT, SPLINE_BINS, SPLINE_BOUND, SPLIT_SEED,
                       TRAIN_SEEDS, VARIANTS, dump_json, write_text)
from .scoring import particle_scores, prior_replay, replay
from .selfcheck import _fixture_trials
from .spline import _knots, transform
from .suite import Suite
from .suite_reporting import build_analysis
from .training import checkpoint, load_frozen, update_batch


def spline_check() -> dict:
    rng = torch.Generator().manual_seed(17)
    parameters = torch.randn(3, 3 * SPLINE_BINS - 1, generator=rng, dtype=torch.float64)
    knots = _knots(parameters[:, :SPLINE_BINS])
    points = torch.linspace(-5, 5, 101, dtype=torch.float64).expand(3, -1)
    x = torch.cat([points, knots, knots - 1e-7, knots + 1e-7], dim=1).requires_grad_()
    y, logdet = transform(x, parameters)
    recovered, inverse_logdet = transform(y, parameters, inverse=True)
    derivative = torch.autograd.grad(y.sum(), x)[0]
    torch.testing.assert_close(recovered, x, rtol=1e-9, atol=1e-10)
    torch.testing.assert_close(logdet, -inverse_logdet, rtol=1e-9, atol=1e-10)
    torch.testing.assert_close(derivative.log(), logdet, rtol=1e-9, atol=1e-10)
    outside = x.abs() >= SPLINE_BOUND
    torch.testing.assert_close(y[outside], x[outside], rtol=0, atol=0)
    return {"points": x.numel(), "max_roundtrip_error": float((recovered - x).detach().abs().max()),
            "max_logdet_error": float((derivative.log() - logdet).detach().abs().max())}


@torch.no_grad()
def _legacy_prefixes(suite: Suite) -> dict:
    ref = json.loads((ROOT / "fixtures/legacy_validation.json").read_text())
    trial_id = suite.data.ids["validation"][0]
    frames = ref["frames"]
    observations = torch.tensor(suite.data.features[:, trial_id, :max(frames) + 1])
    output = {}
    for name in MODELS:
        path = suite.model_dir(SPLIT_SEED, name) / "best.pt"
        model = load_frozen(path, name, suite.data, torch.device("cpu"), suite.cfg)
        history = model.encode(observations)[:, frames].reshape(-1, 64)
        goals = torch.full((len(history),), float(suite.data.goals[trial_id]))
        samples = model.particles(history, suite.cfg.score_particles, suite.cfg.heun_steps)
        stats = particle_scores(samples, goals)[:, [0, 2, 4, 7]]
        archived = ref["models"][name]
        known = (ref["fingerprint"] == suite.data.audit["fingerprint"] and ref["env_id"] == trial_id
                 and archived["checkpoint_sha256"] == sha256(path))
        if known:
            expected = torch.tensor(archived["scores"], dtype=stats.dtype)
        else:
            # Another source has different weights. Compare against the unfactored v1 velocity-field equations.
            x = (observations - model.input_mean) / model.input_std
            encoded = model.encoder(x)[0] if name == "gru_fmpe" else model.encoder(x, None)
            h = encoded[:, frames].reshape(-1, 64)
            count = suite.cfg.score_particles
            z = torch.special.ndtri((torch.arange(count) + .5) / count).expand(len(h), -1)
            context = h[:, None].expand(-1, count, -1)
            weights = torch.cat([model.context.weight, model.flow_input.weight], dim=1)

            def velocity(state: torch.Tensor, time: float) -> torch.Tensor:
                inputs = torch.cat([context, state[..., None], torch.full_like(state[..., None], time)], -1)
                return model.flow_output(F.linear(inputs, weights, model.context.bias)).squeeze(-1)

            steps = suite.cfg.heun_steps
            for k in range(steps):
                v = velocity(z, k / steps)
                z = z + (v + velocity(z + v / steps, (k + 1) / steps)) / (2 * steps)
            expected = particle_scores(GOAL_MAX * z.sigmoid(), goals)[:, [0, 2, 4, 7]]
        torch.testing.assert_close(stats, expected, rtol=1e-5, atol=2e-6)
        output[name] = {"validation_id": trial_id, "frames": frames, "fixed_reference": known,
                        "checked_statistic": "q05/median/q95/CRPS",
                        "max_absolute_error_m": float((stats - expected).abs().max())}
    return output


def suite_selfcheck(suite: Suite) -> dict:
    torch.set_num_threads(2)
    cfg = replace(suite.cfg, score_interval_s=1., score_particles=8, heun_steps=2, bootstrap_draws=32)
    numerical = spline_check()
    legacy = _legacy_prefixes(suite)
    ids = np.array(suite.data.ids["train"][:len(GROUPS)])
    keys = np.arange(len(GROUPS)) * len(suite.data.goals) + ids
    cuts = np.tile([4, 17, 35], (len(keys), 1))
    rng = np.random.default_rng(SPLIT_SEED)
    batch = (keys, cuts, rng.standard_normal(cuts.shape, dtype=np.float32), rng.random(cuts.shape, dtype=np.float32))
    observations = torch.from_numpy(suite.data.features[np.arange(len(keys)), ids, :36])
    template = _fixture_trials()
    trials = [t for t in template if t.domain == "simulation"]
    for t in template:
        if t.domain == "real":
            reps = 4 if t.group == "zero_action" else 3
            trials.extend(replace(t, trial_id=reps * t.trial_id + j) for j in range(reps))
    checks = {}
    with TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        archive = scratch / "evaluation"
        archive.mkdir()
        cells = []
        for seed in TRAIN_SEEDS:
            for name, spec in VARIANTS.items():
                torch.manual_seed(seed)
                model = PosteriorModel(name, suite.data.audit["normalizer"])
                if seed == SPLIT_SEED:
                    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
                    weight = next(model.encoder.parameters())
                    before = weight.detach().clone()
                    loss = update_batch(model, optimizer, suite.data, batch, 2, cfg)
                    if not np.isfinite(loss) or torch.equal(weight, before):
                        raise AssertionError(f"Expected a finite update reaching the encoder for {name}")
                    with torch.no_grad():
                        original = model.encode(observations)
                        future = observations.clone()
                        future[:, 18:] += 3
                        torch.testing.assert_close(original[:, :18], model.encode(future)[:, :18])
                        if len(spec.features) == 4:
                            omitted = observations.clone()
                            omitted[..., 4] = float("nan")
                            torch.testing.assert_close(model.encode(omitted), original, rtol=0, atol=0)
                        path = scratch / f"{name}.pt"
                        torch.save(checkpoint(model, suite.data, cfg, 0, 0.), path)
                        restored = load_frozen(path, name, suite.data, torch.device("cpu"), cfg)
                        for net in (model, restored):
                            net.eval()
                        torch.testing.assert_close(model.particles(original[:, -1], 16, 2),
                                                   restored.particles(restored.encode(observations)[:, -1], 16, 2),
                                                   rtol=0, atol=0)
                    checks[name] = {"features": list(spec.features), "finite_update": True, "causal": True,
                                    "roundtrip": True, "parameters": sum(p.numel() for p in model.parameters())}
                path = archive / f"{seed}-{name}.csv.gz"
                save_predictions(path, replay(model, trials, cfg.score_interval_s, cfg.score_particles, cfg.heun_steps, 4))
                cells.append({"model": name, "seed": seed, "path": str(path.relative_to(scratch)),
                              "predictions_sha256": sha256(path)})
        prior = archive / f"{PRIOR}.csv.gz"
        save_predictions(prior, prior_replay(trials, cfg.score_interval_s))
        meta = {"cells": cells, "real_trials": 21, "simulation_trials": len(trials) - 21,
                "prior": {"path": str(prior.relative_to(scratch)), "predictions_sha256": sha256(prior)}}
        dump_json(archive / "manifest.json", meta)
        build_analysis(scratch, meta, cfg.bootstrap_draws)
        summary = pd.read_csv(scratch / "analysis/summary.csv")
        real = summary[(summary.domain == "real") & (summary.group == "macro")]
        if not real.n_trials.eq(21).all():
            raise AssertionError("Real trial count changed with the number of seeds")
        np.testing.assert_allclose(real[real.model == PRIOR].crps.to_numpy(), .055, atol=1e-12)
    result = {"suite_manifest_sha256": sha256(suite.root / "suite_manifest.json"), "device": "cpu",
              "fingerprint": suite.data.audit["fingerprint"], "short_training_ids": ids.tolist(),
              "variants": checks, "legacy_validation": legacy, "spline": numerical,
              "synthetic_model_seed_cells": len(cells), "synthetic_real_trials": 21, "synthetic_prior_crps_m": .055,
              "formal_training_runs": 0, "new_real_trials_scored": 0}
    dump_json(suite.root / "selfcheck.json", result)
    lines = ["# 六种后验估计方法的实现验收", f"CPU 功能自检通过。数据指纹为 `{result['fingerprint']}`。",
             "在三条仿真训练轨迹前 36 帧上，各模型分别完成一次优化更新。"
             "未来帧扰动、速度列屏蔽、checkpoint 重载与样条数值检验通过。",
             "## 已有权重的验证前缀",
             "| 模型 | 验证 ID | 对照统计量 | 最大绝对差（m） |\n| --- | ---: | --- | ---: |\n"
             + "\n".join(f"| {name} | {item['validation_id']} | {item['checked_statistic']} | "
                         f"{item['max_absolute_error_m']:.3g} |" for name, item in legacy.items()),
             "临时合成回放覆盖 18 个模型与种子组合。两组模拟真人记录合计 21 条，"
             "各窗的解析先验平均 CRPS 为 5.50 cm。正式新增训练次数与本次真人评分条数均为零。",
             "具体数值见[验收记录](selfcheck.json)，排期见[计算预算](budget.json)。"]
    write_text(suite.root / "selfcheck.md", "\n\n".join(lines) + "\n")
    return result
