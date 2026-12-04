"""Functional acceptance on short training prefixes and disposable synthetic reports."""
from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .datasets import Prepared, Trial
from .evaluation import save_predictions
from .models import PosteriorModel
from .protocol import DT, GROUPS, MODELS, REAL_GROUPS, Protocol, dump_json, write_text
from .reporting import report
from .scoring import CRPS, replay, resolution_check
from .training import checkpoint, load_frozen, update_batch


def _fixture_trials() -> list[Trial]:
    times = np.arange(1., 31.)
    values = np.column_stack((.35 + .1 * np.sin(times), .1 * np.cos(times),
                              .02 * np.sin(times / 2), .35 + .1 * np.sin(times + DT),
                              .03 * np.cos(times / 3))).astype(np.float32)
    return [Trial(domain, group, i, values, times, goal)
            for domain, groups in (("simulation", GROUPS), ("real", REAL_GROUPS))
            for group in groups for i, goal in enumerate((.25, .35, .45))]


def selfcheck(run: Path, data: Prepared) -> dict:
    cfg = replace(Protocol(), score_interval_s=1., score_particles=8, heun_steps=2,
                  bootstrap_draws=32)
    ids = np.array(data.ids["train"][:3])
    partitions = [set(data.ids[part]) for part in ("train", "validation", "test")]
    if (len(set.union(*partitions)) != len(data.goals)
            or sum(map(len, partitions)) != len(data.goals)):
        raise AssertionError("Partitions must be exhaustive and disjoint")
    keys = np.arange(3) * len(data.goals) + ids
    observations = torch.from_numpy(data.features[np.arange(3), ids, :36])
    times = (np.arange(36) + 1) * DT
    shorts = [Trial("simulation", g, int(i), observations[j].numpy(), times, float(data.goals[i]))
              for j, (g, i) in enumerate(zip(GROUPS, ids))]
    cuts = np.tile([4, 17, 35], (3, 1))
    rng = np.random.default_rng(cfg.seed)
    batch = (keys, cuts, rng.standard_normal(cuts.shape, dtype=np.float32),
             rng.random(cuts.shape, dtype=np.float32))
    fixture = _fixture_trials()
    checks, training, resolution = {}, {}, {}
    # Synthetic archives and smoke weights are deliberately isolated from the formal run layout.
    with TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        archive = scratch / "evaluation"
        archive.mkdir()
        for name in MODELS:
            torch.manual_seed(cfg.seed)
            model = PosteriorModel(name, data.audit["normalizer"])
            optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
            before = model.flow_output[-1].weight.detach().clone()
            loss = update_batch(model, optimizer, data, batch, 2, cfg)
            if not np.isfinite(loss) or torch.equal(before, model.flow_output[-1].weight):
                raise AssertionError("Expected one finite optimizer update")
            model.eval()
            with torch.no_grad():
                original = model.encode(observations)
                changed = observations.clone()
                changed[:, 18:] += 2
                torch.testing.assert_close(original[:, :18], model.encode(changed)[:, :18])
                model.encode(observations[1:])  # process other episodes before starting a fresh one
                torch.testing.assert_close(original[0:1], model.encode(observations[0:1]))
                path = scratch / f"{name}.pt"
                torch.save(checkpoint(model, data, cfg, 0, 0.), path)
                restored = load_frozen(path, name, data, torch.device("cpu"), cfg)
                torch.testing.assert_close(original, restored.encode(observations), rtol=0, atol=0)
            primary = shorts[0]
            alternate_label = replace(primary, goal=.7 - primary.goal)
            a, b = list(replay(restored, [primary, alternate_label], .2, 16, 4, 2))
            np.testing.assert_allclose(a.statistics[:, :CRPS], b.statistics[:, :CRPS], atol=1e-6)
            q = a.statistics[:, :5]
            if np.any(np.diff(q, axis=1) < 0) or q.min() < 0 or q.max() > .70:
                raise AssertionError("Quantiles must be ordered in physical support")
            # Exercise both publication and report rendering without reading evaluation data.
            save_predictions(archive / f"{name}.csv.gz", replay(
                restored, fixture, cfg.score_interval_s, cfg.score_particles, cfg.heun_steps, 3))
            resolution[name] = resolution_check(restored, [t for t in fixture if t.domain == "simulation"],
                                                cfg, 3)
            parameters = sum(p.numel() for p in model.parameters())
            training[name] = {"parameters": parameters, "best_epoch": 0, "epochs": 0, "optimizer_updates": 1}
            checks[name] = {"parameters": parameters, "train_prefix_steps": 36, "optimizer_updates": 1,
                            "causality": True, "episode_reset": True, "label_isolation": True,
                            "quantiles_in_support": True, "checkpoint_roundtrip": True}
        dump_json(archive / "manifest.json", {"kind": "fixture", "fingerprint": "synthetic report inputs",
                  "protocol": asdict(cfg), "training": training, "validation_resolution": resolution})
        output = report(scratch)
        expected_assets = ("real_cases.png", "real_trials.png", "posterior_curves.png",
                           "paired_differences.csv", "episode_metrics.csv", "real_goals.csv", "summary.csv")
        if not output.is_file() or any(not (scratch / "analysis" / p).is_file() for p in expected_assets):
            raise AssertionError("Synthetic report, tables or plots missing")
    result = {"scope": "functional acceptance only", "device": "cpu", "seed": cfg.seed,
              "data_fingerprint": data.audit["fingerprint"], "training_env_ids": ids.tolist(),
              "group_order": list(GROUPS), "split_disjoint_and_exhaustive": True,
              "models": checks, "synthetic_replay_bootstrap_and_report": True,
              "formal_training_runs": 0, "real_trials_scored": 0}
    dump_json(run / "selfcheck.json", result)
    partitions = data.audit["partitions"]
    lines = ["# 实现阶段验收记录", f"数据指纹 `{data.audit['fingerprint']}`。",
             "三种协作强度的目标与初始球位配对一致，原始文件和缓存的校验值已核对。",
             f"训练、验证和独立仿真测试各含 {partitions['train']['episodes']:,}、"
             f"{partitions['validation']['episodes']:,}、{partitions['test']['episodes']:,} 条轨迹。"
             f"输入尺度来自训练分区 {data.audit['normalizer']['training_frames']:,} 帧。",
             "## 功能检查", "在 CPU 上从每种强度各取一个训练 episode 的前 36 帧。"
             "两个模型分别完成一次反向传播和优化更新，通过因果性、独立复位、标签隔离、"
             "分位数边界及 checkpoint 重载一致性检查。",
             "| 模型 | 可训练参数 | 本次功能检查更新次数 |\n|---|---:|---:|\n" +
             "\n".join(f"| {name} | {checks[name]['parameters']:,} | 1 |" for name in MODELS),
             "临时合成试验验证了后验读出、配对 bootstrap、数表、图和独立报告的生成。"
             "本阶段正式训练次数为 0，真人评分条数为 0。功能自检用于验收实现；"
             "两种编码器的精度与校准结论需通过后续正式实验取得。",
             "详细记录见[功能检查](selfcheck.json)与[数据审计](prepared/audit.json)。"]
    write_text(run / "selfcheck.md", "\n\n".join(lines) + "\n")
    return result
