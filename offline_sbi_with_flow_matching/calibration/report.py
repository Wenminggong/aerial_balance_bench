"""Paired, episode-first analyses of the screening and replication experiments."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from refine_offline_human_intent_estimation.data.core import sha256
from ..metrics import METRICS, TRIAL_KEYS, trial_metrics
from ..protocol import GROUPS, REAL_GROUPS, REPO, dump_json, publish_directory, write_text
from ..scoring import STAT_FIELDS, WINDOWS, prior_replay, score_grid
from ..suite import stage_lock
from .data import CFG, REPLICATE, SCREEN, bayes_file, read, split_keys


FROZEN, PRIOR, BAYES = "frozen_gru", "uniform_prior", "bayes_response"
READOUT = ["domain", "group", "id", "score_time_s", "frame", "source_time_s", "goal_m", "on_grid", "terminal"]
PAIR = ["domain", "group", "id", "goal_m", "window"]
SCORES = [*METRICS, "signed_error"]


def readouts(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, float_precision="round_trip")


def bayes_readouts(exp):
    rows = []
    for split in exp.manifest["splits"]:
        for g, i in split_keys(split, "test"):
            t = exp.real[g, i]
            grid, indices, regular = score_grid(t.times, CFG.score_interval)
            with np.load(bayes_file(g, i), allow_pickle=False) as a:
                if (
                    a["method"].item(),
                    a["variant"].item(),
                    int(a["fold"]),
                    int(a["env_id"]),
                    int(a["episode_id"]),
                ) != ("bayes_continuous", "response", split["fold"], i, 0):
                    raise ValueError("Bayesian archive fold or identity mismatch")
                np.testing.assert_allclose(a["sample_time_s"], t.times, rtol=0, atol=1e-9)
                np.testing.assert_allclose(a["goal"], t.goal, rtol=0, atol=1e-8)
                np.testing.assert_array_equal(a["quantiles"][:, 3], a["estimate"])
                q = a["quantiles"][indices, 1:6]
                frame = pd.DataFrame(q, columns=STAT_FIELDS[:5])
                rows.append(
                    frame.assign(
                        domain="real",
                        group=g,
                        id=i,
                        score_time_s=grid,
                        frame=indices,
                        source_time_s=t.times[indices],
                        goal_m=t.goal,
                        on_grid=regular.astype(int),
                        terminal=(indices == len(t.times) - 1).astype(int),
                        crps=a["crps"][indices],
                        mass_below_010=np.nan,
                        mass_above_060=np.nan,
                    )
                )
    return pd.concat(rows, ignore_index=True)


def collect(exp, phase):
    episodes, physical, records, refined = [], [], [], []
    seeds = (2026,) if phase == "screen" else (2026, 2027, 2028)
    methods = SCREEN if phase == "screen" else REPLICATE
    prior = pd.DataFrame(
        row
        for t in prior_replay([*exp.real.values(), *exp.data.trials("test")], CFG.score_interval)
        for row in t.frame_rows()
    )
    bayes = bayes_readouts(exp)
    fingerprints = {}
    outer = {key: split["fold"] for split in exp.manifest["splits"] for key in split_keys(split, "test")}

    def add(frames, seed, method, fold):
        frames = frames.assign(model=method)
        tab = trial_metrics(frames)
        frames["signed_error"] = frames["median"] - frames["goal_m"]
        bias = []
        for window, (lo, hi) in WINDOWS.items():
            subset = frames.loc[(frames.score_time_s > lo + 1e-9) & (frames.score_time_s <= hi + 1e-9)]
            bias.append(subset.groupby(TRIAL_KEYS).signed_error.mean().reset_index().assign(window=window))
        tab = tab.merge(pd.concat(bias), on=[*TRIAL_KEYS, "window"], validate="1:1")
        episodes.append(tab.assign(seed=seed, fold=fold))
        held_out = frames.loc[frames.domain.eq("real")].copy()
        held_out["outer_fold"] = [outer[k] for k in zip(held_out.group, held_out.id)]
        if fold >= 0 and not held_out.outer_fold.eq(fold).all():
            raise ValueError("Real prediction assigned to the wrong outer fold")
        physical.append(held_out.assign(seed=seed))

    for seed in seeds:
        frozen = readouts(REPO / exp.manifest["weights"][str(seed)]["predictions"])
        add(frozen, seed, FROZEN, -1)
        add(prior, seed, PRIOR, -1)
        add(bayes, seed, BAYES, -1)
        for split in exp.manifest["splits"]:
            test = split_keys(split, "test")
            mask = frozen.domain.eq("simulation") | pd.MultiIndex.from_frame(frozen[["group", "id"]]).isin(
                test
            )
            keys = frozen.loc[mask, READOUT].sort_values(READOUT).reset_index(drop=True)
            for method in methods:
                folder = exp.folder(seed, method, split["fold"])
                path = folder / "evaluation/predictions.csv.gz"
                info = read(folder / "evaluation/record.json")
                digest = sha256(path)
                fit = read(folder / "fit/training.json")
                if (
                    set(map(tuple, fit["train_trials"])) != set(split_keys(split, "train"))
                    or fit["validation_trials"]
                ):
                    raise ValueError(f"Outer calibration-data mismatch: {folder}")
                inner_records = []
                if method != "affine":
                    for inner in split["inner"]:
                        log = read(folder / f"inner_{inner['fold']}/training.json")
                        if set(map(tuple, log["train_trials"])) != set(split_keys(inner, "train")) or set(
                            map(tuple, log["validation_trials"])
                        ) != set(split_keys(inner, "test")):
                            raise ValueError(f"Inner calibration-data mismatch: {folder}")
                        inner_records.append(log)
                if (
                    digest != info["predictions_sha256"]
                    or info["checkpoint_sha256"] != fit["sha256"]
                    or sha256(folder / "fit/correction.pt") != fit["sha256"]
                ):
                    raise ValueError(f"Artifact checksum mismatch: {folder}")
                fingerprints[str(path.relative_to(exp.root))] = digest
                for source in (
                    folder / "evaluation/record.json",
                    folder / "fit/training.json",
                    *folder.glob("inner_*/training.json"),
                ):
                    fingerprints[str(source.relative_to(exp.root))] = sha256(source)
                frames = readouts(path)
                if len(frames) != info["rows"]:
                    raise ValueError(f"Row count differs from evaluation metadata: {path}")
                fine = pd.DataFrame(info["resolution_scores"])
                expected = {(g, i, w) for g, i in test for w in WINDOWS}
                if len(fine) != len(expected) or set(zip(fine.group, fine.id, fine.window)) != expected:
                    raise ValueError(f"Incomplete high-resolution test trials: {folder}")
                refined.append(fine.assign(seed=seed, model=method, domain="real", outer_fold=split["fold"]))
                pd.testing.assert_frame_equal(
                    frames[READOUT].sort_values(READOUT).reset_index(drop=True),
                    keys,
                    check_dtype=False,
                    check_exact=False,
                    rtol=0,
                    atol=1e-9,
                )
                if not np.isfinite(frames[list(STAT_FIELDS)].to_numpy()).all():
                    raise ValueError(f"Invalid posterior summaries: {path}")
                add(frames, seed, method, split["fold"])
                inner_seconds = sum(log["seconds"] for log in inner_records)
                records.append(
                    {
                        k: info[k]
                        for k in (
                            "method",
                            "backbone_seed",
                            "fold",
                            "latency_p50_ms",
                            "latency_p95_ms",
                            "resolution_max_delta_median_m",
                            "resolution_max_delta_crps_m",
                            "device",
                            "hardware",
                            "torch_version",
                            "rows",
                            "real_trials",
                            "simulation_trials",
                        )
                    }
                    | {
                        "updates": fit["updates"],
                        "refit_seconds": fit["seconds"],
                        "inner_seconds": inner_seconds,
                        "evaluation_seconds": info["seconds"],
                    }
                )
    trials = pd.concat(episodes, ignore_index=True)
    real = pd.concat(physical, ignore_index=True)
    idx = ["seed", "model", "group", "id", "frame"]
    if real.duplicated(idx).any():
        raise ValueError("Duplicate out-of-fold readout")
    if (real.groupby(["seed", "model", "group"]).id.nunique().unstack().to_numpy() != [12, 9]).any():
        raise ValueError("Missing real out-of-fold trials")
    return trials, real, pd.DataFrame(records), fingerprints, pd.concat(refined, ignore_index=True)


def summaries(episodes, exp):
    # Average fold fits and then seeds on the same complete trial before uncertainty estimation.
    cols = ["seed", "model", *PAIR]
    by_seed = episodes.groupby(cols, as_index=False)[SCORES].mean()
    trials = by_seed.groupby(cols[1:], as_index=False)[SCORES].mean()
    initial = {(g, i): float(t.values[0, 0]) for (g, i), t in exp.real.items()}
    trials["initial_pb"] = [initial.get((r.group, r.id), np.nan) for r in trials.itertuples()]
    real = trials[trials.domain == "real"].copy()
    real["outside_initial_range"] = ~real.initial_pb.between(0.05, 0.65)
    real["mae_minus_center"] = real.mae - (real.goal_m - 0.35).abs()
    strata = []
    for col in ("goal_m", "outside_initial_range"):
        sub = real.groupby(["model", "window", "group", col], as_index=False).agg(
            n_trials=("id", "size"), **{k: (k, "mean") for k in (*SCORES, "mae_minus_center")}
        )
        sub["value"] = (
            sub[col].map(lambda g: f"{g:.2f}")
            if col == "goal_m"
            else sub[col].map({True: "outside", False: "inside"})
        )
        strata.append(sub.drop(columns=col).assign(stratum=col))
    summary = trials.groupby(["model", "domain", "group", "window"], as_index=False).agg(
        **{k: (k, "mean") for k in SCORES}, n_trials=("id", "size")
    )
    macro = (
        summary.groupby(["model", "domain", "window"], as_index=False)
        .agg(**{k: (k, "mean") for k in SCORES}, n_trials=("n_trials", "sum"))
        .assign(group="macro")
    )
    return (
        by_seed,
        trials,
        pd.concat([summary, macro], ignore_index=True),
        pd.concat(strata, ignore_index=True),
    )


def seed_summaries(by_seed):
    keys = ["seed", "model", "domain", "window"]
    groups = by_seed.groupby([*keys, "group"], as_index=False)[SCORES].mean()
    macro = groups.groupby(keys, as_index=False)[SCORES].mean().assign(group="macro")
    return pd.concat([groups, macro], ignore_index=True)


def contrasts(trials, methods, *, references=(FROZEN, PRIOR, BAYES)):
    rows, individual = [], []
    for method in methods:
        refs = list(references)
        if method.startswith("joint_"):
            refs.append("g_only")
            x_method = method.replace("joint_", "x_")
            if x_method in methods:
                refs.append(x_method)
        if method == "joint_raw":
            refs.append("joint_latent")
        for ref in refs:
            a = trials[trials.model.eq(method)].set_index(PAIR)
            b = trials[trials.model.eq(ref)].set_index(PAIR)
            if ref == BAYES:
                a = a.loc[a.index.get_level_values("domain") == "real"]
            if (
                not a.index.is_unique
                or not b.index.is_unique
                or not a.index.sort_values().equals(b.index.sort_values())
            ):
                raise ValueError(f"Different trials in {method} and {ref}")
            delta = (a[["crps", "mae"]] - b[["crps", "mae"]]).reset_index()
            individual.append(delta.assign(model=method, reference=ref))
            for (domain, window), subset in delta.groupby(["domain", "window"]):
                sample_means, boot_means = [], []
                groups = GROUPS if domain == "simulation" else REAL_GROUPS
                first_ids = None
                for j, g in enumerate(groups):
                    group_rows = subset[subset.group.eq(g)].sort_values("id")
                    ids = group_rows.id.to_numpy()
                    if not len(ids) or (
                        domain == "simulation"
                        and first_ids is not None
                        and not np.array_equal(first_ids, ids)
                    ):
                        raise ValueError("Incomplete matched trial IDs in the paired bootstrap")
                    first_ids = ids
                    vals = group_rows[["crps", "mae"]].to_numpy()
                    rng = np.random.default_rng([2026, 0 if domain == "simulation" else 1 + j])
                    draws = rng.integers(len(vals), size=(2000, len(vals)))
                    sample_means.append(vals.mean(0))
                    boot_means.append(vals[draws].mean(1))
                for g, mean, boot in zip(
                    (*groups, "macro"),
                    [*sample_means, np.mean(sample_means, axis=0)],
                    [*boot_means, np.mean(boot_means, axis=0)],
                ):
                    low, high95, high975 = np.quantile(boot, [0.025, 0.95, 0.975], axis=0)
                    for k, metric in enumerate(("crps", "mae")):
                        rows.append(
                            {
                                "model": method,
                                "reference": ref,
                                "domain": domain,
                                "window": window,
                                "group": g,
                                "metric": metric,
                                "delta": mean[k],
                                "low025": low[k],
                                "upper95": high95[k],
                                "upper975": high975[k],
                                "n_trials": len(subset) if g == "macro" else int(subset.group.eq(g).sum()),
                            }
                        )
    return pd.DataFrame(rows), pd.concat(individual, ignore_index=True)


def precision_contrasts(refined, methods):
    keys = ["seed", *PAIR]
    base = refined.groupby(keys)[["frozen_crps", "frozen_mae"]]
    if (base.max() - base.min()).to_numpy().max() > 1e-6:
        raise ValueError("The high-resolution frozen reference differs across calibration methods")
    reference = base.first().reset_index().rename(columns={"frozen_crps": "crps", "frozen_mae": "mae"})
    scores = pd.concat([refined, reference.assign(model=FROZEN)], ignore_index=True)
    averaged = scores.groupby(["model", *PAIR], as_index=False)[["crps", "mae"]].mean()
    return contrasts(averaged, methods, references=(FROZEN,))[0]


def decisions(ci, methods):
    rows = []
    for method in methods:
        d = ci[
            (ci.model == method) & (ci.domain == "real") & (ci.metric == "crps") & (ci.reference == FROZEN)
        ]
        early = d[d.window == "first_5s"].set_index("group")
        late = d[(d.window == "20_to_30s") & (d.group == "macro")].iloc[0]
        both = bool((early.loc[list(REAL_GROUPS), "delta"] < 0).all())
        rows.append(
            {
                "model": method,
                "primary": method.startswith("joint_"),
                "both_early_lower": both,
                "early_delta_m": early.loc["macro", "delta"],
                "early_upper975_m": early.loc["macro", "upper975"],
                "early_supported": bool(both and early.loc["macro", "upper975"] < 0),
                "late_upper95_m": late.upper95,
                "late_preserved": bool(late.upper95 < 0.01),
            }
        )
    return pd.DataFrame(rows)


def figures(out, physical, individual, methods):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    parts = physical[physical.on_grid.eq(1)].copy()
    parts["mae"] = parts.signed_error.abs()
    per_trial = parts.groupby(["model", "group", "id", "score_time_s"])[["crps", "mae"]].mean()
    curves = (100 * per_trial).groupby(["model", "group", "score_time_s"]).agg(["mean", "std"])
    curves.columns = ["_".join(c) + "_cm" for c in curves.columns]
    curves.reset_index().to_csv(out / "pointwise_real.csv", index=False)
    colors = {
        FROZEN: "#515964",
        PRIOR: "#858585",
        BAYES: "#a95b12",
        "affine": "#ab466e",
        "g_only": "#6b45a0",
        "x_raw": "#269786",
        "x_latent": "#269786",
        "joint_raw": "#176495",
        "joint_latent": "#176495",
    }
    for metric in ("mae", "crps"):
        fig = Figure(figsize=(11, 7), layout="constrained")
        FigureCanvasAgg(fig)
        axes = fig.subplots(2, 2, sharex=True, sharey=True)
        for row, space in enumerate(("raw", "latent")):
            for col, g in enumerate(REAL_GROUPS):
                ax = axes[row, col]
                for m in (FROZEN, PRIOR, BAYES, "affine", "g_only", "x_" + space, "joint_" + space):
                    if m not in (FROZEN, PRIOR, BAYES) and m not in methods:
                        continue
                    d = curves.xs((m, g), level=("model", "group"))
                    t = d.index.to_numpy()
                    avg, sd = d[f"{metric}_mean_cm"].to_numpy(), d[f"{metric}_std_cm"].to_numpy()
                    ax.plot(
                        t,
                        avg,
                        label=m,
                        color=colors[m],
                        ls="--" if m in (BAYES, PRIOR, FROZEN) else "-",
                        lw=2 if m.startswith("joint") else 1.2,
                    )
                    ax.fill_between(
                        t, np.maximum(0, avg - sd), avg + sd, color=colors[m], alpha=0.07, linewidth=0
                    )
                ax.set_title(f"{g}  /  {space}")
                ax.grid(axis="y", alpha=0.24)
                if not col:
                    ax.set_ylabel(f"{metric.upper()} (cm)")
                if row:
                    ax.set_xlabel("Trial time (s)")
                if col:
                    ax.legend(fontsize=8, ncol=2)
        top = (curves[f"{metric}_mean_cm"] + curves[f"{metric}_std_cm"]).max()
        axes[0, 0].set_ylim(0, 1.03 * top)
        fig.savefig(out / f"real_{metric}_over_time.png", dpi=160)
    d = individual[
        (individual.domain == "real")
        & (individual.window == "first_5s")
        & (individual.reference == FROZEN)
        & individual.model.isin(("joint_raw", "joint_latent"))
    ]
    fig = Figure(figsize=(9, 3.8), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for m, marker in (("joint_raw", "o"), ("joint_latent", "s")):
        subset = d[d.model == m].sort_values(["group", "id"])
        ax.plot(range(len(subset)), 100 * subset.crps, marker=marker, label=m, lw=0, alpha=0.85)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(
        range(len(subset)),
        [f"{g.removeprefix('zero_action') or 'ZA'}:{i}" for g, i in zip(subset.group, subset.id)],
        rotation=60,
    )
    ax.set_ylabel("Early CRPS minus frozen GRU (cm)")
    ax.legend()
    fig.savefig(out / "paired_early_crps.png", dpi=160)


def document(work, phase, summary, ci, decision, records, strata, seed_table, fine_ci):
    real = summary[(summary.domain == "real") & (summary.group == "macro")]
    methods = (FROZEN, PRIOR, BAYES, *(SCREEN if phase == "screen" else REPLICATE))
    lines = [
        f"# FMCPE 实物校准{'筛选' if phase=='screen' else '三主干复核'}结果",
        "",
        (
            "种子 2026，六种校正各三折。"
            if phase == "screen"
            else "种子 2026、2027、2028，复核仅目标流、原始序列双流和表示空间双流。单种子消融见 [筛选报告](../analysis_screen/report.md)。"
        ),
        "每个主干与校正配置对 21 条实物轨迹各给出一次折外预测。先在轨迹内计算指标，再对两组等权。位置指标单位为 cm。",
        "",
        "| 方法 | 前 5 s CRPS | 前 5 s MAE | 90% 覆盖 / 宽度 | 全程 CRPS | 20 s 后 CRPS |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m in methods:
        d = real[real.model == m].set_index("window")
        e = d.loc["first_5s"]
        lines.append(
            f"| {m} | {100*e.crps:.2f} | {100*e.mae:.2f} | {100*e.coverage90:.1f}% / {100*e.width90:.2f}"
            f" | {100*d.loc['full','crps']:.2f} | {100*d.loc['20_to_30s','crps']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## 两项主对照",
            "",
            "差值为校正减冻结 GRU。早期判断要求两组点估计均下降且单侧 97.5% 上界低于零。后期容忍值为 1 cm。",
            "",
        ]
    )
    for m in ("joint_raw", "joint_latent"):
        a = decision.set_index("model").loc[m]
        d = ci[
            (ci.model == m)
            & (ci.domain == "real")
            & (ci.window == "first_5s")
            & (ci.metric == "crps")
            & (ci.group == "macro")
        ].set_index("reference")
        refs = [r for r in ("g_only", m.replace("joint_", "x_"), PRIOR, BAYES) if r in d.index]
        cmp = "、".join(f"{r} {100*d.loc[r,'delta']:+.2f} cm" for r in refs)
        lines.append(
            f"- **{m}** 前 5 s CRPS 差值 {100*a.early_delta_m:+.2f} cm，上界 {100*a.early_upper975_m:+.2f} cm，"
            f"早期判据{'满足' if a.early_supported else '未满足'}。20 s 后上界 {100*a.late_upper95_m:+.2f} cm，"
            f"后期保留判据{'满足' if a.late_preserved else '未满足'}。前 5 s 相对其他参照的差值为 {cmp}。"
        )
        gi = d.loc["g_only"]
        lines.append(
            f"  相对仅目标流的双侧 95% 配对区间为 [{100*gi.low025:+.2f}, {100*gi.upper975:+.2f}] cm。"
        )
    early = real[real.window.eq("first_5s")].set_index("model")
    best = early.loc[list(methods[3:]), "crps"].idxmin()
    sim = summary[
        (summary.domain == "simulation") & (summary.group == "macro") & (summary.window == "first_5s")
    ].set_index("model")
    lines.extend(
        [
            "",
            f"按前 5 s 宏平均 CRPS 排序，已校正配置中最低的是 `{best}`（{100*early.loc[best,'crps']:.2f} cm）。"
            f"它相对采集先验、连续贝叶斯 response 的差值分别为 {100*(early.loc[best,'crps']-early.loc[PRIOR,'crps']):+.2f}、"
            f"{100*(early.loc[best,'crps']-early.loc[BAYES,'crps']):+.2f} cm。将同一校正应用到仿真留出集，前 5 s CRPS "
            f"从冻结模型的 {100*sim.loc[FROZEN,'crps']:.2f} 变为 {100*sim.loc[best,'crps']:.2f} cm。"
            "这些排序是本批数据的描述统计。",
        ]
    )
    if phase == "replicate":
        lines.extend(
            [
                "",
                "## 跨主干一致性",
                "",
                "表内为各主干实物前 5 s 的宏平均 CRPS 与配对差，单位为 cm。各主干共享同一批实物轨迹。",
                "",
                "| 主干种子 | 校正方法 | CRPS | 相对冻结 | 相对仅目标流 |",
                "|---:|---|---:|---:|---:|",
            ]
        )
        s = seed_table[
            (seed_table.domain == "real") & (seed_table.group == "macro") & (seed_table.window == "first_5s")
        ]
        for seed, part in s.groupby("seed"):
            scores = part.set_index("model").crps * 100
            for m in REPLICATE:
                lines.append(
                    f"| {seed} | {m} | {scores[m]:.2f} | {scores[m]-scores[FROZEN]:+.2f} | {scores[m]-scores['g_only']:+.2f} |"
                )
        pivot = 100 * s.pivot(index="seed", columns="model", values="crps")
        dispersion = "、".join(f"{m} {(pivot[m]-pivot[FROZEN]).std():.2f} cm" for m in REPLICATE)
        lines.extend(["", f"各方法相对冻结主干的配对差在三个种子之间的样本标准差分别为 {dispersion}。"])
    lines.extend(
        [
            "",
            "## 实物分组与仿真回放",
            "",
            "每格为前 5 s CRPS / 全程中位数 MAE，单位为 cm。",
            "",
            "| 方法 | zero_action | zero_action_mj | 仿真 weak | 仿真 middle | 仿真 strong |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for m in (FROZEN, *methods[3:]):
        row = [m]
        for g in (*REAL_GROUPS, *GROUPS):
            d = summary[(summary.group == g) & (summary.model == m)].set_index("window")
            row.append(f"{100*d.loc['first_5s','crps']:.2f} / {100*d.loc['full','mae']:.2f}")
        lines.append("| " + " | ".join(row) + " |")
    lines.extend(
        [
            "",
            "仿真每组 200 条，先对同一测试轨迹的三个实物折评分取平均。",
            "",
            "## 初始球位与指定目标",
            "",
            "表内为前 5 s 的两组等权均值。正偏差表示高估目标位置。最后一列是中位数 MAE 减去固定猜测 0.35 m 的 MAE。",
            "",
            "| 分层 | 方法 | CRPS（cm） | 有符号偏差（cm） | 相对固定中点 MAE（cm） |",
            "|---|---|---:|---:|---:|",
        ]
    )
    sub = (
        strata[strata.window.eq("first_5s")]
        .groupby(["stratum", "value", "model"])[["crps", "signed_error", "mae_minus_center"]]
        .mean()
    )
    for label, col, values in (
        ("目标（m）", "goal_m", ("0.25", "0.35", "0.45")),
        ("起点", "outside_initial_range", ("inside", "outside")),
    ):
        for v in values:
            for m in (FROZEN, "g_only", "joint_raw", "joint_latent"):
                d = sub.loc[(col, v, m)]
                lines.append(
                    f"| {label} {v} | {m} | {100*d.crps:.2f} | {100*d.signed_error:+.2f} | {100*d.mae_minus_center:+.2f} |"
                )
    lines.extend(
        [
            "",
            "起点以 0.05–0.65 m 分层，范围内有 12 条，范围外有 9 条。逐组试验数与各窗口见[分层表](real_strata.csv)。",
            "",
            "## 推断耗时与数值敏感性",
            "",
            "| 方法 | 单前缀 P50 / P95（ms） | 最大 CRPS 分辨率差（cm） | 内层与重拟合累计（s） |",
            "|---|---:|---:|---:|",
        ]
    )
    for m, r in records.groupby("method"):
        lines.append(
            f"| {m} | {r.latency_p50_ms.median():.2f} / {r.latency_p95_ms.median():.2f} | "
            f"{100*r.resolution_max_delta_crps_m.max():.3f} | {(r.inner_seconds+r.refit_seconds).sum():.1f} |"
        )
    hardware = "、".join(records.hardware.unique())
    lines.extend(
        [
            "",
            f"单前缀耗时在 {hardware} 上按 5 秒原生前缀从复位回放，表内为各拟合的中位数。"
            "表中最大 CRPS 分辨率差取每折首条试验的 1、5、15、25 s。为核对数值误差对方法排序的影响，"
            "另用加倍代理数、总粒子数和积分步数在全部 21 条留出实物轨迹上重新评分，沿用相同权重和配对重采样。",
            "",
            "| 前 5 s 配对 CRPS（cm） | 常规分辨率，差值 [95% 区间] | 加倍分辨率，差值 [95% 区间] |",
            "|---|---:|---:|",
        ]
    )
    for m in ("joint_raw", "joint_latent"):
        for ref in (FROZEN, "g_only"):
            table_row = [f"{m} 减 {ref}"]
            for tab in (ci, fine_ci):
                a = tab[
                    (tab.model == m)
                    & (tab.reference == ref)
                    & (tab.domain == "real")
                    & (tab.group == "macro")
                    & (tab.metric == "crps")
                    & (tab.window == "first_5s")
                ].iloc[0]
                table_row.append(f"{100*a.delta:+.2f} [{100*a.low025:+.2f}, {100*a.upper975:+.2f}]")
            lines.append("| " + " | ".join(table_row) + " |")
    lines.extend(
        [
            "",
            "配对区间使用 2,000 次组内整轨迹重采样，条件于已有主干和折拟合。实物数据已用于形成假设，本次判断限于当前两组悬停数据与三个指定目标。"
            "[加倍分辨率的逐轨迹评分](real_high_resolution_by_seed.csv) · [加倍分辨率的配对区间](real_high_resolution_intervals.csv)",
            "",
            "[完整窗口、覆盖率和宽度](summary.csv) · [逐种子分组](summary_by_seed.csv) · [逐种子逐轨迹](episodes_by_seed.csv) · [配对区间](paired_intervals.csv) · [资源与分辨率](jobs.csv)",
            "",
            "![实物 CRPS](real_crps_over_time.png)",
            "",
            "![实物中位数 MAE](real_mae_over_time.png)",
            "",
            "![逐试验配对变化](paired_early_crps.png)",
            "",
            "曲线阴影为试验间 ±1 个样本标准差，下界截在 0。",
        ]
    )
    write_text(work / "report.md", "\n".join(lines) + "\n")


def report(exp, phase):
    with stage_lock(exp.root, "report"):
        return _write_report(exp, phase)


def _write_report(exp, phase):
    out = exp.root / f"analysis_{phase}"
    episodes, physical, records, hashes, refined = collect(exp, phase)
    by_seed, trials, summary, strata = summaries(episodes, exp)
    seeds = seed_summaries(by_seed)
    methods = SCREEN if phase == "screen" else REPLICATE
    ci, individual = contrasts(trials, methods)
    fine_ci = precision_contrasts(refined, methods)
    decision = decisions(ci, methods)
    existing = out.is_dir()
    staging = (
        TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") if existing else publish_directory(out)
    )
    with staging as tmp:
        work = Path(tmp)
        for name, table in (
            ("episodes_by_seed", by_seed),
            ("summary_by_seed", seeds),
            ("trials", trials),
            ("summary", summary),
            ("real_strata", strata),
            ("paired_intervals", ci),
            ("paired_trials", individual),
            ("decisions", decision),
            ("jobs", records),
            ("real_high_resolution_by_seed", refined),
            ("real_high_resolution_intervals", fine_ci),
        ):
            table.to_csv(work / f"{name}.csv", index=False)
        physical.to_csv(work / "real_oof.csv.gz", index=False)
        figures(work, physical, individual, methods)
        document(work, phase, summary, ci, decision, records, strata, seeds, fine_ci)
        dump_json(work / "sources.json", hashes)
        if existing:
            for item in sorted(work.iterdir(), key=lambda p: p.name == "sources.json"):
                item.replace(out / item.name)
    sections = [("跨主干复核", "replicate"), ("单主干筛选", "screen")]
    text = [
        "# FMCPE 后验校准实验结果",
        "",
        "同一批 21 条实物试验按完整轨迹留出。前 5 s 是预设主要窗口，(20,30] s 用来检查后期精度。"
        "三主干汇总先对同一条轨迹的评分取平均，再对两组实物数据等权。",
        "",
    ]
    for title, p in sections:
        folder = exp.root / f"analysis_{p}"
        if folder.is_dir():
            text.extend([f"## [{title}](analysis_{p}/report.md)", ""])
            for a in pd.read_csv(folder / "decisions.csv").itertuples():
                if a.primary:
                    text.append(
                        f"- {a.model} 前 5 s 宏平均 CRPS 相对原始模型变化 {100*a.early_delta_m:+.2f} cm，"
                        f"早期判据{'满足' if a.early_supported else '未满足'}，后期保留判据{'满足' if a.late_preserved else '未满足'}。"
                    )
            text.append("")
            s = pd.read_csv(folder / "summary.csv")
            early = s[(s.domain == "real") & (s.group == "macro") & (s.window == "first_5s")].set_index(
                "model"
            )
            text.extend(
                ["| 方法 | 前 5 s CRPS（cm） | 中位数 MAE（cm） | 90% 覆盖率 |", "|---|---:|---:|---:|"]
            )
            for m in (FROZEN, PRIOR, BAYES, *(SCREEN if p == "screen" else REPLICATE)):
                a = early.loc[m]
                text.append(f"| {m} | {100*a.crps:.2f} | {100*a.mae:.2f} | {100*a.coverage90:.1f}% |")
            text.append("")
            candidates = SCREEN if p == "screen" else REPLICATE
            best = early.loc[list(candidates), "crps"].idxmin()
            text.extend(
                [
                    f"在本阶段接受评估的校正配置中，{best} 的前 5 s CRPS 最低。该方法与仅用采集先验的差值为 "
                    f"{100*(early.loc[best,'crps']-early.loc[PRIOR,'crps']):+.2f} cm，与连续贝叶斯 response "
                    f"的差值为 {100*(early.loc[best,'crps']-early.loc[BAYES,'crps']):+.2f} cm。",
                    "",
                ]
            )
            if p == "replicate":
                late = s[(s.domain == "real") & (s.group == "macro") & (s.window == "20_to_30s")].set_index(
                    "model"
                )
                sim = s[
                    (s.domain == "simulation") & (s.group == "macro") & (s.window == "first_5s")
                ].set_index("model")
                text.extend(
                    [
                        f"表示空间双流的名义 90% 区间在前 5 s 平均宽 {100*early.loc['joint_latent','width90']:.2f} cm，实际覆盖 "
                        f"{100*early.loc['joint_latent','coverage90']:.1f}%。后 10 s 仅目标流的 CRPS 为 {100*late.loc['g_only','crps']:.2f} cm，"
                        f"冻结主干为 {100*late.loc[FROZEN,'crps']:.2f} cm。把表示空间双流应用到仿真留出轨迹，"
                        f"前 5 s CRPS 从 {100*sim.loc[FROZEN,'crps']:.2f} 升至 {100*sim.loc['joint_latent','crps']:.2f} cm。",
                        "",
                    ]
                )
            else:
                text.extend(
                    [
                        "仿射校正在单主干筛选中接受评估。跨主干复核的配置按预设方案固定为仅目标流和两种双流。",
                        "",
                    ]
                )
    text.extend(
        [
            "实物训练与测试按轨迹分开。三个主干共享这 21 条试验以及三个指定目标，区间反映本批数据的试验间波动。",
            "",
        ]
    )
    text.extend(
        ["[数据与实现协议](../../docs/fmcpe_calibration.md) · [归档复现与因果性检查](selfcheck.json)", ""]
    )
    write_text(exp.root / "report.md", "\n".join(text) + "\n")
    return {"report": str(out / "report.md")}
