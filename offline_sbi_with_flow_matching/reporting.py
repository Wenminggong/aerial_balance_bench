"""Generate the independent Chinese results document from two frozen prediction archives."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .metrics import paired_differences, summaries, trial_metrics
from .protocol import BOOTSTRAP_SEED, MODELS, publish_directory, write_text


def _figures(frames: pd.DataFrame, trials: pd.DataFrame, out: Path) -> None:
    grid = frames[frames["on_grid"] == 1].copy()
    grid["error_cm"] = 100 * (grid["median"] - grid["goal_m"]).abs()
    grid["coverage90"] = grid["goal_m"].between(grid["q05"], grid["q95"])
    grid["width_cm"] = 100 * (grid["q95"] - grid["q05"])
    metrics = ["error_cm", "coverage90", "width_cm"]
    groups = grid.groupby(["domain", "model", "score_time_s", "group"])[metrics].mean()
    macro = groups.groupby(level=["domain", "model", "score_time_s"]).mean().reset_index()
    fig = Figure(figsize=(11, 5.6), layout="constrained")
    axes = fig.subplots(2, 3, squeeze=False)
    for row, domain in enumerate(("simulation", "real")):
        for col, (metric, label) in enumerate(zip(metrics, ("Early absolute error (cm)",
                                                            "90% interval coverage", "90% width (cm)"))):
            ax = axes[row, col]
            for name in MODELS:
                values = macro[(macro["model"] == name) & (macro["domain"] == domain)]
                if metric == "error_cm":
                    values = values[values["score_time_s"] <= 5]
                ax.plot(values["score_time_s"], values[metric], label=name.split("_")[0].upper())
            if metric == "coverage90":
                ax.axhline(.9, linestyle=":", color="gray")
                ax.set_ylim(-.04, 1.04)
            ax.set_title(f"{domain.capitalize()} | {label}", fontsize=10)
            ax.set_xlabel("Elapsed time (s)")
    axes[0, 0].legend()
    fig.savefig(out / "posterior_curves.png", dpi=150)

    real = trials[(trials["domain"] == "real") & (trials["window"] == "full")]
    fig = Figure(figsize=(9, 3.8), layout="constrained")
    ax = fig.subplots()
    table = real.pivot(index=["group", "id", "goal_m"], columns="model", values="crps")
    values = 100 * table[list(MODELS)].to_numpy()
    positions = np.arange(len(table))
    ax.vlines(positions, values.min(axis=1), values.max(axis=1), color="0.7")
    for j, name in enumerate(MODELS):
        ax.scatter(positions, values[:, j], label=name, s=24)
    ax.set_xticks(positions, [f"{group.removeprefix('zero_action') or 'ZA'}/{i}\n{goal:.2f}"
                             for group, i, goal in table.index], rotation=45, ha="right", fontsize=7)
    ax.set_xlabel("Recording group / trial ID and assigned goal (m)")
    ax.set_ylabel("Full-trial CRPS (cm)")
    ax.legend()
    fig.savefig(out / "real_trials.png", dpi=150)

    early = trials[(trials["domain"] == "real") & (trials["window"] == "first_5s")]
    ranking = early.groupby(["group", "id", "goal_m"])["mae"].mean().sort_values(kind="stable")
    fig = Figure(figsize=(10, 3.8), layout="constrained")
    for ax, rank, title in zip(fig.subplots(1, 2), (len(ranking) // 2, len(ranking) - 1),
                               ("Median early error", "Largest early error")):
        group, trial_id, goal = ranking.index[rank]
        case = frames[(frames["domain"] == "real") & (frames["group"] == group) & (frames["id"] == trial_id)]
        ax.axhline(goal, linestyle=":", color="black", label="Assigned goal")
        for name in MODELS:
            readouts = case[case["model"] == name]
            line, = ax.plot(readouts["score_time_s"], readouts["median"], label=name.split("_")[0].upper())
            ax.fill_between(readouts["score_time_s"].to_numpy(), readouts["q05"].to_numpy(),
                            readouts["q95"].to_numpy(), alpha=.15, color=line.get_color())
        ax.set(xlabel="Elapsed time (s)", ylabel="Goal (m)", ylim=(0., .7),
               title=f"{title} | {group}/{trial_id}")
        ax.legend(fontsize=8)
    fig.savefig(out / "real_cases.png", dpi=150)


def _markdown_table(columns: list[str], rows: list[list[str]]) -> str:
    return "\n".join("| " + " | ".join(row) + " |" for row in
                     [columns, ["---"] * len(columns), *rows])


def _document(meta: dict, table: pd.DataFrame, diffs: pd.DataFrame, goals: pd.DataFrame) -> str:
    title = "固定目标后验的仿真与真人验证" if meta["kind"] == "formal" else "报告功能自检（合成数据）"
    parts = [f"# {title}", f"数据指纹 `{meta['fingerprint']}`。训练种子为 {meta['protocol']['seed']}。"
             "各轨迹先独立计分，宏平均对各组等权。以下位置误差和区间宽度的单位为 cm。"]
    rows = []
    for name in MODELS:
        train = meta["training"][name]
        rows.append([name, str(train["parameters"]), str(train["best_epoch"]),
                     str(train["epochs"]), str(train["optimizer_updates"])])
    parts += ["## 冻结模型", _markdown_table(["模型", "参数量", "最佳 epoch", "完成 epoch", "更新次数"], rows)]
    rows = []
    for r in table[table.group == "macro"].itertuples():
        rows.append([r.domain, r.window, r.model, str(r.n_trials), f"{100*r.crps:.2f}", f"{100*r.mae:.2f}",
                     f"{100*r.rmse:.2f}", f"{100*r.coverage50:.1f}% / {100*r.width50:.2f}",
                     f"{100*r.coverage90:.1f}% / {100*r.width90:.2f}"])
    parts += ["## 各时间窗的轨迹表现", _markdown_table(
        ["数据", "时间窗", "模型", "轨迹数", "CRPS", "MAE", "RMSE", "50% 覆盖 / 宽度", "90% 覆盖 / 宽度"], rows),
        "![前五秒误差与全程后验覆盖率、宽度](analysis/posterior_curves.png)"]
    rows = []
    for r in table[(table.group != "macro") & (table.window == "full")].itertuples():
        rows.append([r.group, r.model, f"{100*r.crps:.2f}", f"{100*r.mae:.2f}",
                     f"{100*r.mass_below_010:.2f}%", f"{100*r.mass_above_060:.2f}%"])
    parts += ["## 协作强度、真人组与边界概率", _markdown_table(
        ["组", "模型", "全程 CRPS", "全程 MAE", "P(g<0.10)", "P(g>0.60)"], rows),
        "边界概率是后验样本落入两端区间的比例。现有目标标签仅支持对中间采样区间评估准确性。"]
    rows = [[r.group, f"{r.goal_m:.2f}", r.model, str(r.n_trials), f"{100*r.crps:.2f}",
             f"{100*r.mae:.2f}"] for r in goals[goals.window == "first_5s"].itertuples()]
    parts += ["## 真人分目标与逐轨迹回放", _markdown_table(["组", "目标 m", "模型", "轨迹数",
                                                        "前五秒 CRPS", "前五秒 MAE"], rows),
              "![真人逐轨迹的配对 CRPS](analysis/real_trials.png)",
              "按两个模型前五秒 MAE 的平均值对真人轨迹排序，展示中位和最大误差案例。色带为 90% 后验区间。",
              "![固定规则选取的真人后验回放](analysis/real_cases.png)"]
    parts.append("## 结果总结")
    for domain, label in (("simulation", "仿真"), ("real", "真人")):
        for window, period in (("first_5s", "前五秒"), ("full", "全程")):
            r = diffs[(diffs.domain == domain) & (diffs.group == "macro") &
                      (diffs.window == window) & (diffs.metric == "crps")].iloc[0]
            parts.append(f"{label}{period}的配对 CRPS 差（Transformer 减 GRU）为 {100*r.delta:+.2f} cm，"
                         f"95% 轨迹 bootstrap 区间为 [{100*r.ci_low:+.2f}, {100*r.ci_high:+.2f}] cm。"
                         + ("点估计偏向 Transformer。" if r.delta < 0 else
                            "点估计偏向 GRU。" if r.delta > 0 else "两者点估计相同。"))
    for name in MODELS:
        check = meta["validation_resolution"][name]
        parts.append(f"{name} 在 {check['n_prefixes']} 个仿真验证前缀上将积分步数和分位点加倍后，"
                     f"最大 CRPS 绝对变化为 {100*check['max_absolute_difference']['crps']:.3f} cm。")
    parts += ["这些区间条件于固定训练种子、两个已训练模型和现有试验组。"
              "真人验证涉及随机悬停仿真到固定位置悬停实物的迁移，覆盖率需结合区间宽度解读。",
              "完整数表见 [逐轨迹指标](analysis/episode_metrics.csv)、[分组与宏平均](analysis/summary.csv)、"
              "[真人分目标](analysis/real_goals.csv)及[配对差值与区间](analysis/paired_differences.csv)。"]
    return "\n\n".join(parts) + "\n"


def report(run: Path) -> Path:
    evaluation = run / "evaluation"
    meta = json.loads((evaluation / "manifest.json").read_text())
    assets = run / "analysis"
    path = run / "report.md"
    if not assets.exists():
        with publish_directory(assets) as work:
            data = [pd.read_csv(evaluation / f"{name}.csv.gz") for name in MODELS]
            keys = ["domain", "group", "id", "goal_m", "frame", "source_time_s", "score_time_s",
                    "on_grid", "terminal"]
            if not data[0][keys].equals(data[1][keys]) or data[0].duplicated(keys).any():
                raise ValueError("Frozen predictions do not have identical unique readouts")
            frames = pd.concat([df.assign(model=name) for df, name in zip(data, MODELS)], ignore_index=True)
            trials = trial_metrics(frames)
            summary, goals = summaries(trials)
            diffs = paired_differences(trials, meta["protocol"]["bootstrap_draws"], BOOTSTRAP_SEED)
            for name, table in (("episode_metrics", trials), ("summary", summary),
                                ("real_goals", goals), ("paired_differences", diffs)):
                table.to_csv(work / f"{name}.csv", index=False)
            _figures(frames, trials, work)
            (work / "content.md").write_text(_document(meta, summary, diffs, goals), encoding="utf-8")
    # The root document resolves links relative to the run directory.
    write_text(path, (assets / "content.md").read_text(encoding="utf-8"))
    return path
