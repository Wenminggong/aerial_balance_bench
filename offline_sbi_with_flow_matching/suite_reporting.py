"""Reduce one prediction archive at a time; pair models and seeds on complete trials."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from refine_offline_human_intent_estimation.data.core import sha256
from .metrics import METRICS, TRIAL_KEYS, paired_trajectory_intervals, summaries, trial_metrics
from .protocol import (BOOTSTRAP_SEED, CRPS_CONTRASTS, PRIOR, REAL_GROUPS, TRAIN_SEEDS,
                       VARIANTS, publish_directory, write_text)
from .reporting import _markdown_table
from .scoring import STAT_FIELDS
from .suite import Suite, stage_lock


READOUT_KEYS = ["domain", "group", "id", "goal_m", "frame", "source_time_s", "score_time_s", "on_grid", "terminal"]
PAIR_KEYS = ["domain", "group", "window", "id", "goal_m"]
GROUP_KEYS = ["domain", "group", "window"]


def read_episodes(root: Path, meta: dict) -> pd.DataFrame:
    cells = meta["cells"]
    expected = {(seed, name) for seed in TRAIN_SEEDS for name in VARIANTS}
    if len(cells) != len(expected) or {(c["seed"], c["model"]) for c in cells} != expected:
        raise ValueError("Expected exactly one frozen evaluation per model and training seed")
    entries = [{**meta["prior"], "model": PRIOR, "seed": None}, *cells]
    reference = None
    tables = []
    for entry in entries:
        path = root / entry["path"]
        if sha256(path) != entry["predictions_sha256"]:
            raise ValueError(f"Prediction archive checksum mismatch: {path}")
        frames = pd.read_csv(path)
        keys = frames[READOUT_KEYS]
        if keys.duplicated(["domain", "group", "id", "score_time_s"]).any() or keys.isna().any().any():
            raise ValueError(f"Duplicate or missing readout keys: {path}")
        if not np.isfinite(frames[list(STAT_FIELDS)].to_numpy()).all():
            raise ValueError(f"Nonfinite posterior summary: {path}")
        if reference is None:
            reference = keys
            counts = keys[["domain", "group", "id"]].drop_duplicates()["domain"].value_counts().to_dict()
            if counts != {"simulation": meta["simulation_trials"], "real": meta["real_trials"]}:
                raise ValueError("Trial counts differ from the formal replay manifest")
        elif not keys.equals(reference):
            raise ValueError(f"Model and prior require identical goals, native frames and readouts: {path}")
        table = trial_metrics(frames.assign(model=entry["model"]))
        tables.append(table.assign(seed=entry["seed"]))
    result = pd.concat(tables, ignore_index=True)
    result["seed"] = result["seed"].astype("Int64")
    return result


def comparisons(episodes: pd.DataFrame, draws: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    names = [*VARIANTS, PRIOR]
    labels = list(CRPS_CONTRASTS)
    coefficients = np.array([[CRPS_CONTRASTS[label].get(n, 0) for label in labels] for n in names])
    prior = episodes[episodes.model == PRIOR].set_index(PAIR_KEYS).crps.sort_index()
    if not prior.index.is_unique:
        raise ValueError("The analytic prior must occur once per trial and window")
    individual, by_seed = [], []
    for seed in TRAIN_SEEDS:
        chunk = episodes[episodes.seed == seed]
        wide = chunk.pivot(index=PAIR_KEYS, columns="model", values="crps").sort_index()
        if set(wide.columns) != set(VARIANTS) or not wide.index.equals(prior.index) or wide.isna().any().any():
            raise ValueError(f"Unpaired trials or missing methods in seed {seed}")
        wide[PRIOR] = prior
        delta = pd.DataFrame(wide[names].to_numpy() @ coefficients, index=wide.index, columns=labels)
        individual.append(delta)
        groups = delta.groupby(level=GROUP_KEYS).mean().reset_index()
        macro = groups.groupby(["domain", "window"])[labels].mean().reset_index().assign(group="macro")
        values = pd.concat([groups, macro], ignore_index=True)
        by_seed.append(values.melt(id_vars=GROUP_KEYS, var_name="contrast", value_name="delta").assign(seed=seed))
    # Average already scored paired differences; each trial enters the bootstrap once.
    mean = sum(individual[1:], start=individual[0]) / len(individual)
    intervals = paired_trajectory_intervals(mean.reset_index(), labels, draws, BOOTSTRAP_SEED)
    intervals = intervals.rename(columns={"metric": "contrast"})
    per_seed = pd.concat(by_seed, ignore_index=True)
    sd = per_seed.groupby([*GROUP_KEYS, "contrast"]).delta.std().rename("seed_sd").reset_index()
    return intervals.merge(sd, on=[*GROUP_KEYS, "contrast"], validate="one_to_one"), per_seed


def _tables(episodes: pd.DataFrame, draws: int) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    modeled = episodes[episodes.model != PRIOR]
    prior = episodes[episodes.model == PRIOR]
    keys = [*TRIAL_KEYS, "window"]
    mean = modeled.groupby(keys)[METRICS].mean().reset_index()
    mean = pd.concat([mean, prior[keys + METRICS]], ignore_index=True)
    summary, goals = summaries(mean)
    rows = [summaries(group)[0].assign(seed=seed) for seed, group in modeled.groupby("seed")]
    by_seed = pd.concat(rows, ignore_index=True)
    groups = ["model", *GROUP_KEYS]
    sd = by_seed.groupby(groups)[METRICS].std().add_suffix("_seed_sd").reset_index()
    summary = summary.merge(sd, on=groups, how="left", validate="one_to_one")
    intervals, per_seed = comparisons(episodes, draws)
    return {"episode_metrics": episodes, "summary": summary, "summary_by_seed": by_seed,
            "real_goals": goals, "paired_differences": intervals, "contrasts_by_seed": per_seed}, mean


def _real_plot(mean: pd.DataFrame, path: Path) -> None:
    real = mean[mean.domain == "real"]
    skill = []
    for window in ("first_5s", "full"):
        scores = real[real.window == window].pivot(index=["group", "id", "goal_m"], columns="model", values="crps")
        skill.append(scores[list(VARIANTS)].rsub(scores[PRIOR], axis=0).T * 100)
    limit = max(.01, *(np.abs(table.to_numpy()).max() for table in skill))
    fig = Figure(figsize=(12, 6.2), layout="constrained")
    axes = fig.subplots(2, 1)
    for ax, table, period in zip(axes, skill, ("First 5 s", "Full trial")):
        im = ax.imshow(table, cmap="RdBu", aspect="auto", vmin=-limit, vmax=limit)
        ax.set_title(period)
        ax.set_yticks(np.arange(len(table)), table.index, fontsize=8)
        ax.set_xticks(np.arange(len(table.columns)),
                      [f"{'MJ' if group == 'zero_action_mj' else 'ZA'}-{i}\n{g:.2f}"
                       for group, i, g in table.columns], fontsize=7)
    fig.colorbar(im, ax=list(axes), label="Prior minus model CRPS (cm)")
    fig.savefig(path, dpi=150)


def _document(meta: dict, tables: dict[str, pd.DataFrame]) -> str:
    differences = tables["paired_differences"].set_index(["contrast", *GROUP_KEYS])
    by_seed = tables["contrasts_by_seed"].set_index(["contrast", *GROUP_KEYS, "seed"])
    summary = tables["summary"]
    parts = ["# 人–无人机意图后验的六种方法对照",
             f"三个训练种子共享 {meta['simulation_trials']} 条仿真测试和 {meta['real_trials']} 条真人轨迹。"
             "均匀先验为 U(0.10, 0.60) m。下列 CRPS 与区间宽度单位为 cm，CRPS 越低越好。",
             "## 速度、后验头与跨种子一致性",
             "速度行给出去速度 FMPE 减全输入 FMPE，正值支持直接观测人端速度。后验头行给出 RQS 减 FMPE，"
             "正值支持 FMPE。方括号内为配对整条轨迹 bootstrap 的 95% 区间。"]
    rows = []
    for key, meaning in (("velocity_gru", "GRU 速度"), ("velocity_transformer", "Transformer 速度"),
                         ("head_gru", "GRU 后验头"), ("head_transformer", "Transformer 后验头")):
        for window, duration in (("first_5s", "前 5 秒"), ("full", "全程")):
            cells = []
            for domain, group in (("simulation", "macro"), ("real", "macro"), *(("real", g) for g in REAL_GROUPS)):
                r = differences.loc[(key, domain, group, window)]
                cells.append(f"{100*r.delta:+.2f} [{100*r.ci_low:+.2f}, {100*r.ci_high:+.2f}]")
            seed_values = [by_seed.loc[(key, "real", "macro", window, s), "delta"] for s in TRAIN_SEEDS]
            signs = [np.sign(by_seed.loc[(key, "real", g, window, s), "delta"])
                     for g in REAL_GROUPS for s in TRAIN_SEEDS]
            rows.append([meaning, duration, *cells, " / ".join(f"{100*v:+.2f}" for v in seed_values),
                         f"{signs.count(1)} 正 / {signs.count(-1)} 负 / {signs.count(0)} 零"])
    parts.append(_markdown_table(["对照", "时间窗", "仿真宏平均", "真人宏平均", *REAL_GROUPS,
                                  "真人 2026 / 2027 / 2028", "两组 × 三种子的差值方向"], rows))
    parts.append("## 相对训练先验的收益与区间校准")
    rows = []
    for duration, window in (("前 5 秒", "first_5s"), ("全程", "full")):
        better = [name for name in VARIANTS if differences.loc[(f"skill_{name}", "real", "macro", window), "delta"] > 0]
        outcome = "、".join(better) if better else "无"
        parts.append(f"真人{duration}的宏平均 CRPS 低于先验的方法为{outcome}。")
        subset = summary[(summary.domain == "real") & (summary.group == "macro") & (summary.window == window)]
        for r in subset.itertuples():
            sd = "—" if r.model == PRIOR else f"{100*r.crps_seed_sd:.2f}"
            skill = "—" if r.model == PRIOR else f"{100*differences.loc[(f'skill_{r.model}', 'real', 'macro', window), 'delta']:+.2f}"
            rows.append([duration, r.model, f"{100*r.crps:.2f}", sd, skill, f"{100*r.mae:.2f}",
                         f"{100*r.coverage50:.1f}% / {100*r.width50:.2f}", f"{100*r.coverage90:.1f}% / {100*r.width90:.2f}"])
    parts += [_markdown_table(["真人时间窗", "方法", "CRPS", "种子 SD", "先验减模型", "MAE",
                               "50% 覆盖 / 宽度", "90% 覆盖 / 宽度"], rows),
              "![逐条真人试验的 CRPS 收益](analysis/real_trial_skill.png)",
              "种子标准差反映三次训练的波动。配对区间条件于这三个已训练模型种子，在真人各组内重采样整条轨迹，"
              "仿真按配对环境 ID 同步重采样三组。两组真人试验曾用于形成假设，结论限于这批试验与悬停条件。",
              "各强度、两真人组、各时间窗的 RMSE、覆盖率、宽度及越出仿真目标采样范围的概率质量见"
              "[汇总表](analysis/summary.csv)。目标在 [0.10, 0.60] m 以外的准确性仍需带标签的数据。",
              "编码器差值、两种交互作用及先验收益见[配对区间](analysis/paired_differences.csv)。"
              "另附[逐种子指标](analysis/summary_by_seed.csv)、[逐种子差值](analysis/contrasts_by_seed.csv)、"
              "[真人分目标](analysis/real_goals.csv)和[逐轨迹评分](analysis/episode_metrics.csv)。"]
    return "\n\n".join(parts) + "\n"


def build_analysis(root: Path, meta: dict, draws: int) -> Path:
    episodes = read_episodes(root, meta)
    tables, mean = _tables(episodes, draws)
    with publish_directory(root / "analysis") as work:
        for name, table in tables.items():
            table.to_csv(work / f"{name}.csv", index=False)
        _real_plot(mean, work / "real_trial_skill.png")
        write_text(work / "content.md", _document(meta, tables))
        write_text(work / "evaluation.sha256", sha256(root / "evaluation/manifest.json"))
    return root / "analysis/content.md"


def report_suite(suite: Suite) -> Path:
    with stage_lock(suite.root, "report"):
        path = suite.root / "evaluation/manifest.json"
        if not path.exists():
            raise FileNotFoundError("Run suite evaluate on all frozen models before suite report")
        meta = json.loads(path.read_text())
        if meta["suite_manifest_sha256"] != sha256(suite.root / "suite_manifest.json"):
            raise ValueError("Evaluation belongs to a different suite manifest")
        assets = suite.root / "analysis"
        if not assets.exists():
            build_analysis(suite.root, meta, suite.cfg.bootstrap_draws)
        else:
            if (assets / "evaluation.sha256").read_text() != sha256(path):
                raise ValueError("Published analysis belongs to a different evaluation")
            for entry in [*meta["cells"], meta["prior"]]:
                if sha256(suite.root / entry["path"]) != entry["predictions_sha256"]:
                    raise ValueError(f"Published prediction archive changed: {entry['path']}")
        output = suite.root / "report.md"
        write_text(output, (assets / "content.md").read_text(encoding="utf-8"))
        return output
