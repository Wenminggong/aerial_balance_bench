"""Verify fold predictions, rank structural candidates, and export personal refits."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from ..protocol import DT, REAL_GROUPS, publish_directory, write_text
from .data import GOALS, SOURCES, fingerprint
from .metrics import balanced, paired_stats
from .models import CORES, RIDGES, SCALES, TIMINGS
from .runner import FORMAL, NAMES, lock, manifest_for, read_json, seal, verify

KEYS = ["source", "model", "group", "goal", "trial"]
SHORT = {"zero_action": "A", "zero_action_mj": "B", "macro": "两人等权"}
ERR = ["full_rmse", "early_rmse", "late_rmse"]
SHAPE = ["onset_s", "censored", "quiet", "sustained_quiet", "reversals", "directed_first_m"]


def flat_config(c):
    return {
        **{k: v for k, v in c.items() if k not in ("timing", "gains")},
        **c.get("timing", {}),
        **c.get("gains", {}),
    }


def verify_predictions(directory, trials, manifest):
    scores = pd.read_csv(directory / "scores.csv").set_index(KEYS, verify_integrity=True).sort_index()
    swapped = pd.read_csv(directory / "goal_swap.csv").set_index(KEYS, verify_integrity=True).sort_index()
    expected = len(trials) * len(SOURCES)
    if len(scores) != expected * len(NAMES) or len(swapped) != expected * len(FORMAL):
        raise ValueError(f"Missing or additional fold predictions in {directory}")
    # Recompute trial-level errors and goal contrasts directly from the serialized waveforms.
    with np.load(directory / "predictions.npz", allow_pickle=False) as archive:
        for trial in trials:
            info = manifest["audit"]["trials"][trial]
            goal = round(info["goal_m"], 6)
            group = directory.parent.name
            prefix = f"trial_{trial}"
            time, y, pred, swap = [archive[prefix + key] for key in ("_time", "_observed", "_pred", "_swap")]
            n = info["raw_samples"] - 7
            if (
                pred.shape != (len(NAMES), n, 2)
                or y.shape != (n, 2)
                or time.shape != (n,)
                or swap.shape != (len(FORMAL), 2, n, 2)
                or not np.all(np.diff(time) > 0)
            ):
                raise ValueError(f"Invalid prediction layout in {directory}/{prefix}")
            for window, mask in zip(ERR, (np.ones(n, bool), time <= 5.0, time > 20.0)):
                values = np.sqrt(np.mean((pred[:, mask] - y[mask]) ** 2, axis=1))
                for s, source in enumerate(SOURCES):
                    tab = scores.xs((source, group, goal, trial), level=("source", "group", "goal", "trial"))
                    np.testing.assert_allclose(
                        tab.loc[list(NAMES), window], values[:, s], rtol=1e-10, atol=1e-12
                    )
            for s, source in enumerate(SOURCES):
                gap = swap[:, 0, time <= 5.0, s] - swap[:, 1, time <= 5.0, s]
                tab = swapped.xs((source, group, goal, trial), level=("source", "group", "goal", "trial"))
                np.testing.assert_allclose(
                    tab.loc[list(FORMAL), "rms_delta_mps"], np.sqrt(np.mean(gap**2, axis=1)), atol=1e-12
                )
                if goal in (0.25, 0.45):
                    np.testing.assert_allclose(
                        pred[: len(FORMAL), :, s], swap[:, int(goal == 0.45), :, s], atol=1e-12
                    )
    return scores.reset_index(), swapped.reset_index()


def collect(root, manifest):
    scores, swaps, configs = [], [], []
    for group, m in manifest["operators"].items():
        verify(root / group / "full", m["signature"])
        for fold, split in m["splits"].items():
            directory = root / group / fold
            verify(directory, m["signature"])
            cfg = read_json(directory / "settings.json")
            if cfg["train"] != split["train"] or cfg["test"] != split["test"]:
                raise ValueError(f"Fold membership changed: {directory}")
            score, swap = verify_predictions(directory, split["test"], m)
            scores.append(score)
            swaps.append(swap)
            for source in SOURCES:
                for model, c in cfg["sources"][source].items():
                    configs.append(dict(group=group, fold=fold, source=source, model=model, **flat_config(c)))
    table = pd.concat(scores, ignore_index=True)
    if table.duplicated(KEYS).any() or not table.groupby(["source", "model"]).size().eq(21).all():
        raise ValueError("Outer folds do not cover the 21 unique trials")
    for metric in SHAPE:
        table["absdiff_" + metric] = (table["pred_" + metric] - table["obs_" + metric]).abs()
    return table, pd.concat(swaps, ignore_index=True), pd.DataFrame(configs)


def compare(scores):
    pair_rows, goal_rows = [], []
    for (source, metric), pivot in (
        ((s, k), part.pivot(index=["group", "trial", "goal"], columns="model", values=k).reset_index())
        for s, part in scores.groupby("source")
        for k in ERR
    ):
        for first, second in combinations(FORMAL, 2):
            for group, (delta, lo, hi) in paired_stats(pivot, first, second).items():
                pair_rows.append(
                    dict(
                        source=source,
                        metric=metric,
                        model=first,
                        reference=second,
                        group=group,
                        delta=delta,
                        ci_low=lo,
                        ci_high=hi,
                    )
                )
        for model in FORMAL:
            for group, (delta, lo, hi) in paired_stats(pivot, model, model + "_blind").items():
                goal_rows.append(
                    dict(
                        source=source,
                        metric=metric,
                        model=model,
                        group=group,
                        delta=delta,
                        ci_low=lo,
                        ci_high=hi,
                    )
                )
    return pd.DataFrame(pair_rows), pd.DataFrame(goal_rows)


def verify_ranking(root: Path, manifest: dict, ranking: pd.DataFrame) -> None:
    """Independent reconstruction of every main-table cell from held-out sequences."""
    people = {}
    for group, op in manifest["operators"].items():
        by_goal = {g: [] for g in GOALS}
        for fold, split in op["splits"].items():
            with np.load(root / group / fold / "predictions.npz") as z:
                for trial in split["test"]:
                    prefix = f"trial_{trial}"
                    t = z[prefix + "_time"]
                    residual = z[prefix + "_pred"][: len(FORMAL)] - z[prefix + "_observed"]
                    windows = (np.ones(len(t), dtype=bool), t <= 5.0, t > 20.0)
                    trial_errors = [
                        np.linalg.norm(residual[:, k, :], axis=1) / np.sqrt(k.sum()) for k in windows
                    ]
                    goal = round(op["audit"]["trials"][trial]["goal_m"], 6)
                    by_goal[goal].append(trial_errors)
        people[group] = sum(np.mean(v, axis=0) for v in by_goal.values()) / len(GOALS)
    people["macro"] = sum(people.values()) / len(REAL_GROUPS)
    for group, expected in people.items():
        for s, source in enumerate(SOURCES):
            tab = ranking[(ranking.group == group) & (ranking.source == source)].set_index("model")
            np.testing.assert_allclose(
                tab.loc[list(FORMAL), ERR], expected[:, :, s].T, rtol=1e-10, atol=1e-12
            )


def bounds(row):
    """Flag exact engineering limits and profile grid edges for fitted parameters."""
    hits = []
    for key, low, high in (
        ("angle_kp", 0.01, 1.0),
        ("velocity_kp", 0.1, 10.0),
        ("integral_rate", 0.0, 2.0),
        ("td", 0.0, 1.5),
        ("angle_limit", 0.01, 0.16),
        ("ridge", RIDGES[0], RIDGES[-1]),
    ):
        val = row.get(key)
        if val is not None and (
            np.isclose(val, low, atol=1e-12, rtol=0) or np.isclose(val, high, atol=1e-12, rtol=0)
        ):
            hits.append(key)
    variant = row["model"].removesuffix("_blind").removeprefix(row["core"] + "_")
    for key, applies, low, high in (
        ("delay_frames", ("delay", "delay_lag", "startup"), 0, 48),
        ("tau_s", ("lag", "delay_lag", "startup"), 0, 1.2),
        ("startup_s", ("startup",), 0.25, 3.0),
    ):
        if variant in applies and row.get(key) in (low, high):
            hits.append(key)
    return ",".join(hits)


def export_refits(root, out, manifest, ranking):
    """Export actual joint vectors; each gain/bias vector belongs to one timing and ridge."""
    bests, near, correlations = [], [], []
    for group in REAL_GROUPS:
        full = root / group / "full"
        cfgs = read_json(full / "settings.json")["sources"]
        with np.load(full / "inner_scores.npz") as risks, np.load(full / "refits.npz") as fits:
            for s, source in enumerate(SOURCES):
                chosen = ranking[(ranking.source == source) & (ranking["rank"] == 1)].model.unique()
                for model in sorted(chosen):
                    c = cfgs[source][model]
                    core, key = c["core"], c["core"] + "_goal"
                    variant = model.removeprefix(core + "_")
                    risk = risks[key][:, :, s]
                    t0, p0 = c["timing_index"], c["parameter_index"]
                    se = float(fits[key + "_se"][t0, p0, s])
                    threshold = c["inner_rmse"] + se
                    accept = np.array([t.accepts(variant) for t in TIMINGS])[:, None]
                    ts, ps = np.nonzero(accept & (risk <= threshold))
                    coeffs = fits[key + "_coef"]
                    df = pd.DataFrame([manifest["protocol"]["timings"][int(t)] for t in ts])
                    if core == "feedback":
                        df["ridge"] = np.asarray(RIDGES)[ps]
                        df[["kp", "kv", "ktheta", "bias"]] = coeffs[ts, ps, :, s] / SCALES
                    else:
                        g = pd.DataFrame(manifest["protocol"][core]).iloc[ps].reset_index(drop=True)
                        df = pd.concat([df, g], axis=1)
                        df["bias"] = coeffs[ts, ps, s]
                    df = df.assign(
                        group=group,
                        source=source,
                        model=model,
                        core=core,
                        timing_index=ts,
                        parameter_index=ps,
                        inner_rmse=risk[ts, ps],
                        best_rmse=c["inner_rmse"],
                        best_se=se,
                        threshold=threshold,
                    )
                    df["is_best"] = (ts == t0) & (ps == p0)
                    if df.is_best.sum() != 1:
                        raise ValueError("Best full refit missing from its one-SE set")
                    df["boundary_parameters"] = [bounds(row) for row in df.to_dict("records")]
                    near.append(df)
                    bests.append(df[df.is_best].assign(n_combinations=len(df)))
                    # Several ridges can parameterize the same dynamics. Summaries describe a search grid.
                    for a, b in (("delay_frames", "tau_s"), ("startup_s", "kp"), ("startup_s", "angle_kp")):
                        if b not in df:
                            continue
                        rho = (
                            df[a].corr(df[b], method="spearman")
                            if df[a].nunique() > 1 and df[b].nunique() > 1
                            else np.nan
                        )
                        correlations.append(
                            dict(
                                group=group,
                                source=source,
                                model=model,
                                first=a,
                                second=b,
                                spearman=rho,
                                n=len(df),
                            )
                        )
    near_df = pd.concat(near, ignore_index=True)
    near_df.to_csv(out / "near_optimal_parameters.csv.gz", index=False, compression="gzip")
    best = pd.concat(bests, ignore_index=True)
    best.to_csv(out / "personal_refits.csv", index=False)
    corr = pd.DataFrame(correlations)
    corr.to_csv(out / "parameter_associations.csv", index=False)
    return best, corr


def model_title(model: str) -> str:
    for core, label in (("bounded_pid", "限角 PID"), ("pid", "级联 PID"), ("feedback", "状态反馈")):
        if model.startswith(core + "_"):
            timing = {
                "instant": "即时",
                "delay": "延迟",
                "lag": "一阶",
                "delay_lag": "延迟＋一阶",
                "startup": "启动渐入＋延迟／一阶",
            }[model.removeprefix(core + "_")]
            return f"{label} · {timing}"
    return model


def figures(root, out, manifest, scores, rank):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    macro = rank[(rank.source == "logged") & (rank.group == "macro")].sort_values("rank")
    methods = [macro[macro.core == c].iloc[0].model for c in CORES]
    colors = ("#c87717", "#25785b", "#3757a4")
    for group in REAL_GROUPS:
        m = manifest["operators"][group]
        trial = next(
            t["env_id"] for t in m["audit"]["trials"] if t["repeat"] == 1 and abs(t["goal_m"] - 0.35) < 1e-6
        )
        prefix = f"trial_{trial}"
        with np.load(root / group / "fold_1/predictions.npz") as z:
            t, y, pred = (z[prefix + k] for k in ("_time", "_observed", "_pred"))
        fig, axes = plt.subplots(2, 1, figsize=(10, 5.7), constrained_layout=True)
        for ax, limit in zip(axes, (30, 5)):
            mask = t <= limit
            ax.plot(t[mask], 100 * y[mask, 0], color="#39444a", lw=1, label="observed")
            for model, color, style in zip(methods, colors, ("-", "--", "-")):
                ax.plot(
                    t[mask],
                    100 * pred[NAMES.index(model), mask, 0],
                    color=color,
                    linestyle=style,
                    lw=1.35,
                    label=model.replace("_", " "),
                )
            ax.set(xlim=(0, limit), ylabel="Hand velocity (cm/s)")
            ax.grid(alpha=0.18)
        axes[0].set_title(f"Operator {SHORT[group]}  |  goal 0.35 m, repetition 1")
        axes[0].legend(ncol=4, fontsize=8)
        axes[1].set_xlabel("Time from recording start (s)")
        fig.savefig(out / f"replay_{group}.png", dpi=150)
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True, constrained_layout=True)
    names = ["zero", *methods]
    for group, ax in zip(REAL_GROUPS, axes):
        part = scores[(scores.source == "logged") & (scores.group == group)]
        table = 100 * part.pivot(index="trial", columns="model", values="full_rmse")[names]
        ax.plot(
            np.arange(len(names)), table.to_numpy().T, color="#848e92", alpha=0.65, lw=0.9, marker="o", ms=3
        )
        ax.plot(np.arange(len(names)), table.mean(), color="#315787", lw=2.5, marker="D", label="mean")
        ax.set_xticks(range(4), ["Zero", "PID", "Bounded PID", "Feedback"])
        ax.set_title(f"Operator {SHORT[group]}  |  {len(table)} trials")
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Full-trial hand velocity RMSE (cm/s)")
    axes[1].legend()
    fig.savefig(out / "paired_errors.png", dpi=150)
    plt.close(fig)


def oriented(pairs, first, second, group, metric="full_rmse"):
    tab = pairs[(pairs.source == "logged") & (pairs.group == group) & (pairs.metric == metric)]
    direct = tab[(tab.model == first) & (tab.reference == second)]
    if len(direct):
        return direct.iloc[0][["delta", "ci_low", "ci_high"]].to_numpy(float) * 100
    row = tab[(tab.model == second) & (tab.reference == first)].iloc[0]
    return -row[["delta", "ci_high", "ci_low"]].to_numpy(float) * 100


def report(root: Path) -> Path:
    manifest = manifest_for(root)
    signature = fingerprint([manifest["operators"][g]["signature"] for g in REAL_GROUPS])
    with lock(root, "report"):
        scores, swaps, configs = collect(root, manifest)
        directory = root / "analysis"
        if directory.exists():
            verify(directory, signature)
            verify_ranking(root, manifest, pd.read_csv(directory / "ranking.csv"))
            return directory / "report.md"
        with publish_directory(directory) as out:
            scores.to_csv(out / "trials.csv", index=False)
            configs["boundary_parameters"] = [bounds(row) for row in configs.to_dict("records")]
            configs.to_csv(out / "fold_parameters.csv", index=False)
            cols = ERR + [p + k for p in ("obs_", "pred_", "absdiff_") for k in SHAPE]
            summary = balanced(scores, cols, ["source", "model"])
            summary.to_csv(out / "summary.csv", index=False)
            rank = summary[summary.model.isin(FORMAL)][["source", "model", "group", *ERR]].copy()
            rank["core"] = rank.model.map(lambda m: next(c for c in CORES if m.startswith(c + "_")))
            rank["rank"] = rank.groupby(["source", "group"]).full_rmse.rank(method="min").astype(int)
            verify_ranking(root, manifest, rank)
            rank.sort_values(["source", "group", "rank"]).to_csv(out / "ranking.csv", index=False)
            pairs, goal = compare(scores)
            pairs.to_csv(out / "paired_differences.csv", index=False)
            swaps.to_csv(out / "goal_swap_trials.csv", index=False)
            swap_avg = balanced(
                swaps, ["rms_delta_mps", "mean_delta_mps", "first_delta_m"], ["source", "model"]
            )
            goal = goal.merge(swap_avg, on=["source", "model", "group"], validate="many_to_one")
            goal["goal_improves_prediction"] = (goal.ci_high < 0) & (goal.rms_delta_mps > 1e-8)
            goal.to_csv(out / "goal_evidence.csv", index=False)
            reps, corr = export_refits(root, out, manifest, rank)
            figures(root, out, manifest, scores, rank)
            write_text(out / "report.md", narrative(rank, summary, pairs, goal, reps, corr, configs))
            seal(out, signature)
    return directory / "report.md"


def narrative(
    rank: pd.DataFrame,
    summary: pd.DataFrame,
    pairs: pd.DataFrame,
    goal: pd.DataFrame,
    reps: pd.DataFrame,
    corr: pd.DataFrame,
    configs: pd.DataFrame,
) -> str:
    """Write the scientific interpretation from the verified fold tables."""
    primary = rank[rank.source == "logged"]
    macro = primary[primary.group == "macro"].sort_values(["rank", "model"])
    winner = macro.iloc[0].model
    runners = macro.iloc[1].model
    best_pid = macro[macro.core.isin(("pid", "bounded_pid"))].iloc[0].model
    subgroup = primary.pivot(index="model", columns="group", values="full_rmse") * 100
    a, b = REAL_GROUPS
    sensitivity = (
        rank[(rank.source == "position_difference") & (rank.group == "macro")].sort_values("rank").iloc[0]
    )
    simple_delta = oriented(pairs, winner, runners, "macro")
    participants = primary[primary.group.isin(REAL_GROUPS) & (primary["rank"] == 1)]
    ties = [
        m
        for m in macro.model
        if m != winner
        and oriented(pairs, winner, m, "macro")[1] <= 0 <= oriented(pairs, winner, m, "macro")[2]
    ]
    lines = [
        "# 真人平衡动作的分人拟合与结构比较",
        "",
        f"两人等权时，**{model_title(winner)}** 的全程手速 RMSE 最低，为 "
        f"**{subgroup.loc[winner,'macro']:.2f} cm/s**。"
        + "，".join(
            f"{SHORT[r.group]} 的第一名为 {r.model}（{100*r.full_rmse:.2f} cm/s）"
            for r in participants.itertuples()
        )
        + "。"
        + f"以 100 ms 后向位置差分重新拟合并评分，第一名为 {sensitivity.model}，"
        f"误差为 {100*sensitivity.full_rmse:.2f} cm/s。",
        "",
        "A 对应 zero_action 的 12 条试验，B 对应 zero_action_mj 的 9 条。"
        "每个目标的同一重复编号一起留出，A 做四折、B 做三折。每人使用自己的参数，"
        "从约 0.1 s 开始依据实测球和梁状态回放。时间窗从记录开始计时。"
        "上一轮共享参数的状态反馈回放得到 2.69 cm/s，旧划分和启动时间搜索范围均与本轮有别。"
        "[上一轮分析](../../../docs/sim03_real_behavior_gap.md) · [本次协议](../../../docs/human_model_by_operator.md)",
        "",
        "## 结构排名",
        "",
        "表中为整条留出轨迹的手速 RMSE，单位 cm/s。先对每个人的三个目标等权平均，再对两人等权。",
        "",
        "| 结构 | A 全程 | B 全程 | 两人全程 | 前 5 s | 20–30 s |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in macro.itertuples():
        lines.append(
            f"| {model_title(r.model)} | {subgroup.loc[r.model,a]:.2f} | "
            f"{subgroup.loc[r.model,b]:.2f} | {100*r.full_rmse:.2f} | "
            f"{100*r.early_rmse:.2f} | {100*r.late_rmse:.2f} |"
        )
    lines += [
        "",
        f"第一名减第二名的配对平均差为 {simple_delta[0]:+.3f} cm/s，"
        f"95% 区间为 [{simple_delta[1]:+.3f}, {simple_delta[2]:+.3f}]。"
        + (
            "与第一名的区间跨零、目前未分出的候选有 " + "、".join(ties) + "。"
            if ties
            else "本批数据上，宏平均第一名与其余候选的全程配对差区间均未跨零。"
        ),
    ]
    if best_pid != winner:
        delta = oriented(pairs, winner, best_pid, "macro")
        lines[-1] += (
            f"比较个人化整定后的最佳 PID（{best_pid}），平均差为 {delta[0]:+.2f} cm/s，"
            f"区间为 [{delta[1]:+.2f}, {delta[2]:+.2f}]。"
        )
    lines[-1] += (
        "这些区间固定已得到的折外预测，在操作者和目标内重采样完整试验 5,000 次，"
        "描述现有两人的差异。结构筛选及多重比较会影响对排名的解释。"
        "[两种测速的排名](ranking.csv) · [全部配对区间](paired_differences.csv)"
    )
    for g in REAL_GROUPS:
        ordered = primary[primary.group == g].sort_values(["rank", "model"]).model.tolist()
        delta, low, high = oriented(pairs, ordered[0], ordered[1], g)
        conclusion = (
            "两者在此人数据上当前未分出。" if low <= 0 <= high else "该区间支持第一名的手速误差较低。"
        )
        lines += [
            "",
            f"{SHORT[g]} 的前两名为 {ordered[0]} 和 {ordered[1]}，"
            f"全程配对差为 {delta:+.3f} cm/s，95% 区间为 [{low:+.3f}, {high:+.3f}]。{conclusion}",
        ]
    lines += [
        "",
        "![同条试验上零速度及三种控制结构的配对误差](paired_errors.png)",
        "",
        "每条细线是一条留出试验，菱形为个人均值。每种控制结构使用两人宏平均排名最高的时间响应变体。",
        "",
        "## 动作时序与目标信息",
        "",
        f"下表为 {winner}，每格依次列出实测值和预测值。低速段统计和换向次数取初始化后至第 5 秒。",
        "",
        "| 人 | 越阈时刻（s） | 越阈截尾率 | 低速占比 | 持续低速占比 | 换向次数 | 首秒纠偏向位移（cm） |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for group in REAL_GROUPS:
        r = summary[(summary.source == "logged") & (summary.model == winner) & (summary.group == group)].iloc[
            0
        ]

        def fmt(k, scale, spec):
            return " / ".join(format(r[p + k] * scale, spec) for p in ("obs_", "pred_"))

        lines.append(
            f"| {SHORT[group]} | {fmt('onset_s',1,'.2f')} | {fmt('censored',1,'.0%')} | "
            f"{fmt('quiet',1,'.1%')} | {fmt('sustained_quiet',1,'.1%')} | "
            f"{fmt('reversals',1,'.2f')} | {fmt('directed_first_m',100,'.2f')} |"
        )
    lines += [
        "",
        "实测与预测均在第 6 帧初始化后评分。连续 6 帧超过 2 cm/s 视为越阈，至 5 s 仍未达到的记为截尾。"
        "预测低速占比及换向可用于判断条件平均动作遗漏了多少短时调整。"
        "[逐试验误差和动作指标](trials.csv) · [分组形态误差](summary.csv)",
        "",
        "![操作者 A 的预选代表轨迹](replay_zero_action.png)",
        "",
        "![操作者 B 的预选代表轨迹](replay_zero_action_mj.png)",
        "",
        "两图均采用预先指定的 0.35 m 目标、第 1 次重复，上面为全程，下面为前 5 s。",
        "",
        f"对 {winner}，分别将真实目标输入模型，或固定为 0.35 m 后重新调参。"
        "下表给出前 5 s 的手速 RMSE 配对差（真实目标减固定目标）。最后两列保持状态历史不变，"
        "比较指定 0.25 m 和 0.45 m 两种目标时的预测。",
        "",
        "| 人 | 配对差（cm/s） | 95% 区间 | 两目标手速差 RMS（cm/s） | 首秒有符号净位移差（cm） |",
        "|---|---:|---:|---:|---:|",
    ]
    early = goal[(goal.source == "logged") & (goal.metric == "early_rmse")]
    for g in (*REAL_GROUPS, "macro"):
        r = early[(early.model == winner) & (early.group == g)].iloc[0]
        lines.append(
            f"| {SHORT[g]} | {100*r.delta:+.3f} | [{100*r.ci_low:+.3f}, {100*r.ci_high:+.3f}] | "
            f"{100*r.rms_delta_mps:.3f} | {100*r.first_delta_m:+.3f} |"
        )
    lines += [""]
    for g in REAL_GROUPS:
        # A descriptive screen, separate from the RMSE ranking.
        supported = early[(early.group == g) & early.goal_improves_prediction]
        if supported.empty:
            lines.append(
                f"- 在 {SHORT[g]} 数据中，15 个结构均未同时出现前 5 s 配对区间低于零和非零目标响应。"
            )
        else:
            best = supported.sort_values("delta").iloc[0]
            lines.append(
                f"- 在 {SHORT[g]} 数据中，{len(supported)} 个结构的前 5 s 配对区间低于零且对两目标产生不同动作。"
                f"其中 {best.model} 的目标输入收益最大，为 {100*(-best.delta):.3f} cm/s。"
            )
    lines += [
        "",
        "两种目标的动作差描述同一实测状态历史下的模型敏感性。真实试验中的目标、球速与梁角彼此相关，"
        "给定状态后目标的附加预测价值可能很小。"
        "[所有结构的目标对照](goal_evidence.csv) · [逐试验目标替换结果](goal_swap_trials.csv)",
        "",
        "## 个人代表参数与可辨识范围",
        "",
        "下表用每个人的全部数据做留一验证后重拟合。上面的折外评分来自每条试验各一次的留出预测，同一个人的不同外折共享部分训练轨迹。",
        "",
        "| 人 | 结构 | 延迟 D（s） | 一阶 T（s） | 启动时间（s） | 增益 | 偏置（cm/s） | 近优组合数 |",
        "|---|---|---:|---:|---:|---|---:|---:|",
    ]
    for r in reps[reps.source == "logged"].to_dict("records"):
        if r["core"] == "feedback":
            gain = f"kₚ={r['kp']:.4f}, kᵥ={r['kv']:.3f}, kθ={r['ktheta']:.3f}"
        else:
            gain = f"Kθ={r['angle_kp']:.3f}, Kᵥ={r['velocity_kp']:.3f}, 1/Tᵢ={r['integral_rate']:.3f}, T𝑑={r['td']:.3f}"
        lines.append(
            f"| {SHORT[r['group']]} | {r['model']} | {DT*r['delay_frames']:.3f} | {r['tau_s']:.2f} | "
            f"{r['startup_s']:.2f} | {gain} | {100*r['bias']:.3f} | {r['n_combinations']} |"
        )
    for g in REAL_GROUPS:
        table = configs[(configs.source == "logged") & (configs.model == winner) & (configs.group == g)]
        col = "kp" if table.iloc[0].core == "feedback" else "angle_kp"
        best = reps[(reps.source == "logged") & (reps.model == winner) & (reps.group == g)].iloc[0]
        associations = corr[(corr.group == g) & (corr.model == winner) & (corr.source == "logged")]
        labels = {
            "delay_frames": "延迟",
            "tau_s": "一阶时间",
            "startup_s": "启动时间",
            "kp": "位置反馈增益",
            "angle_kp": "外环比例增益",
        }
        sr = "，".join(
            f"{labels[r.first]}与{labels[r.second]}为 {r.spearman:+.2f}"
            for r in associations.itertuples()
            if np.isfinite(r.spearman)
        )
        min_d, max_d = table.delay_frames.min() * DT, table.delay_frames.max() * DT
        delays = f"各折均为 {min_d:.2f} s" if min_d == max_d else f"为 {min_d:.2f}–{max_d:.2f} s"
        boundary = best.boundary_parameters
        hit = (
            f"全量代表配置的 {boundary} 达到搜索边界。"
            if pd.notna(boundary) and boundary
            else "全量代表配置的参数均位于搜索边界内。"
        )
        lines += [
            "",
            f"{SHORT[g]} 的外折 {col} 为 {table[col].min():.4f}–{table[col].max():.4f}，"
            f"延迟{delays}。{hit}" + (f"近优组合的 Spearman 相关系数中，{sr}。" if sr else ""),
        ]
    lines += [
        "",
        "近优集合使用个人最优留一分数加一个按目标分层的标准误作阈值。每一行保留同一次拟合中的整套参数。"
        "组合数量和相关性受搜索网格影响，适合检查参数之间的补偿。现有两名操作者提供两个行为参照，"
        "这些组合的频数不代表人群发生概率。"
        "[个人代表参数](personal_refits.csv) · [完整近优组合](near_optimal_parameters.csv.gz) · "
        "[外折参数与边界](fold_parameters.csv) · [参数相关性](parameter_associations.csv)",
    ]
    return "\n".join(lines) + "\n"
