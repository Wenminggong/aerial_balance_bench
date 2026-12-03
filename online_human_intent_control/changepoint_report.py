"""Episode-level contrasts for the closed-loop changepoint and historical estimators."""
from __future__ import annotations

from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from . import ablation_report as base
from .config import ROOT, read_yaml
from .intent_change_replay.scoring import false_drops, first_confirmation
from .reporting import save_yaml
from .velocity_audit import file_digest


def event_rows(directory, labels):
    """Actual applied weights use the decision clock. Never count fallback as a confirmed drop."""
    rows = []
    dt = read_yaml(directory / "resolved_config.yaml")["step_dt"]
    boundary, width, dwell = round(20/dt), round(1/dt), round(.1/dt)
    with np.load(directory / "rollout.npz") as a:
        first = a["sample_valid"] & (a["episode_id"] == 0)
        weight = a["velocity_weight_weight"].astype(float)
        fallback = a["acados_nmpc_fallback"].astype(bool)
        for i, mask in enumerate(first.T):
            w = weight[mask, i]
            available = ~fallback[mask, i]
            row = dict(**labels, env_id=i, steps=len(w))
            if labels["task"] == "fixed":
                # Split at missing commands so every reference and hold uses actual decisions.
                edges = np.flatnonzero(np.diff(np.r_[False, available, False]))
                times = [false_drops(w[start:stop], dt) + start*dt for start, stop in edges.reshape(-1, 2)]
                alarms = np.concatenate(times) if times else np.empty(0)
                row.update(false_startup=int((alarms < 5).sum()), false_steady=int((alarms >= 5).sum()),
                           steady_seconds=max(0., len(w)*dt-5))
            else:
                reached = len(w) > boundary
                baseline = (w[boundary-width:boundary].mean() if reached and available[boundary-width:boundary].all()
                            else np.nan)
                eligible = bool(baseline >= .4 - 1e-7)
                hit = (first_confirmation((w[boundary:] <= baseline-.10+1e-12) & available[boundary:], dwell)
                       if eligible else None)
                delay = hit*dt if hit is not None else np.nan
                row.update(reached_switch=reached, pre_weight=baseline, eligible=eligible,
                           low_start=bool(np.isfinite(baseline) and not eligible), delay_s=delay)
                for horizon in (1, 3, 5):
                    row[f"by_{horizon}s"] = int(delay <= horizon)
            rows.append(row)
    return rows


def contrast_table(windows, held, protocol):
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    rows = []
    for cohort, subset in (("all", windows), ("held70", windows[windows.env_id.isin(held)])):
        subset = subset[subset.full]
        for (task, group, interval), frame in subset.groupby(["task", "group", "window"]):
            if interval not in {base.PRIMARY[task], "post1", "post3", "post5"}:
                continue
            for metric in ("ball_mae_cm", "intent_mae_cm", "actual_weight", "executed_rms_m_s"):
                sampled = {}
                for key, group_frame in frame.groupby(["estimator", "weight"]):
                    values = group_frame[metric].dropna().to_numpy()
                    if len(values):
                        draws = rng.choice(values, (protocol["bootstrap_replicates"], len(values)))
                        sampled[key] = len(values), values.mean(), draws.mean(axis=1)
                def add(kind, weight, keys, coefficients):
                    if any(key not in sampled for key in keys):
                        ns = [sampled.get(key, (0,))[0] for key in keys]
                        diff = low = high = np.nan
                    else:
                        ns, means, draws = zip(*(sampled[key] for key in keys))
                        diff = np.dot(coefficients, means)
                        low, high = np.quantile(np.asarray(coefficients) @ np.asarray(draws), [.025, .975])
                    rows.append(dict(cohort=cohort, task=task, group=group, window=interval, metric=metric,
                                     contrast=kind, weight=weight, counts="/".join(map(str, ns)),
                                     difference=diff, ci_low=low, ci_high=high))
                for weight in sorted(windows.weight.unique()):
                    add("change_minus_original", weight, [("change", weight), ("original", weight)], [1, -1])
                for reference in ("time", "fixed_0.75"):
                    pair = [("change", "raw"), ("change", reference)]
                    add("raw_minus_reference", reference, pair, [1, -1])
                    add("interaction", reference, pair+[("original", "raw"), ("original", reference)], [1, -1, -1, 1])
    return pd.DataFrame(rows)


def response_figure(out, curves):
    metrics = [("posterior_sd_cm", "Decision posterior SD (cm)"), ("between_variance_cm2", "Between-branch variance (cm²)"),
               ("target_weight", "Requested weight"), ("actual_weight", "Applied weight"),
               ("executed_rms_m_s", "Executed speed RMS (m/s)"), ("ball_mae_cm", "Ball MAE (cm)")]
    fig, axes = base.plt.subplots(3, 2, figsize=(11, 9), sharex=True, layout="constrained")
    for ax, (key, label) in zip(axes.flat, metrics):
        for (group, estimator), frame in curves.groupby(["group", "estimator"]):
            x = frame["endpoint_s" if key in ("between_variance_cm2", "executed_rms_m_s", "ball_mae_cm") else "decision_s"]-20
            keep = (x >= -2) & (x <= 6)
            if frame[key].notna().any():
                color = dict(weak="#24578c", middle="#ae5820", strong="#238458")[group]
                ax.plot(x[keep], frame.loc[keep, key], color=color, ls="-" if estimator=="change" else "--",
                        lw=1.2, label=f"{group} {estimator}")
        ax.axvline(0, color="black", lw=.8)
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
    axes[0, 0].legend(ncol=2, fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Time from hidden goal switch (s)")
    base.save_figure(out, fig, "closed_loop_response")


def recovery_comparisons(episodes, held, protocol):
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    rows = []
    switched = episodes[episodes.task == "switch"]
    for cohort, subset in (("all", switched), ("held70", switched[switched.env_id.isin(held)])):
        for group, cases in subset.groupby("group"):
            for outcome in ("ball", "intent"):
                metric = outcome + "_recovery_s"
                for name, a, b in (("raw_minus_time", ("change", "raw"), ("change", "time")),
                                   ("change_minus_original", ("change", "raw"), ("original", "raw"))):
                    summaries = []
                    for estimator, weight in (a, b):
                        times = cases.loc[(cases.estimator==estimator) & (cases.weight==weight), metric]
                        flags = times.notna().to_numpy(dtype=float) * 100
                        means = rng.choice(flags, (protocol["bootstrap_replicates"], len(flags))).mean(axis=1)
                        summaries.append((len(flags), times.notna().sum(), flags.mean(), times.median(), means))
                    n_a, hit_a, rate_a, median_a, draws_a = summaries[0]
                    n_b, hit_b, rate_b, median_b, draws_b = summaries[1]
                    lo, hi = np.quantile(draws_a - draws_b, [.025, .975])
                    rows.append(dict(cohort=cohort, group=group, outcome=outcome, contrast=name, n_a=n_a, n_b=n_b,
                                     recovered_a=hit_a, recovered_b=hit_b, rate_a_pct=rate_a, rate_b_pct=rate_b,
                                     difference_pp=rate_a-rate_b, ci_low=lo, ci_high=hi,
                                     median_a_s=median_a, median_b_s=median_b))
    return pd.DataFrame(rows)


def render(out, summaries, diag, contrasts, drops, recovery):
    data = summaries[summaries.cohort == "complete"].set_index(base.KEYS + ["window", "metric"])["mean"]
    lines = ["# 变点贝叶斯与 reactive NMPC 闭环消融", "",
             f"seed 2027，共 {len(diag)} 组、{diag.first_episodes.sum()} 个正式首回合。"
             f"{diag.complete.sum()} 个跑满，提前终止 {diag.first_episodes.sum()-diag.complete.sum()} 个，"
             f"NMPC 回退 {diag.fallback_steps.sum()} 步。另有两个独立 smoke 回合。", "",
             "## 闭环响应", "",
             "表中为三档分别计算的整回合均值。变化量均为前者减后者，MAE 单位为 cm，"
             "括号为 2,000 次独立整回合 bootstrap 的描述性 95% 区间。", "",
             "|指标与比较|weak|middle|strong|", "|---|---:|---:|---:|"]
    def contrast_line(title, task, window, metric, name, weight, cohort="all"):
        table = contrasts[(contrasts.task==task) & (contrasts.window==window) & (contrasts.metric==metric)
                          & (contrasts.contrast==name) & (contrasts.weight==weight) & (contrasts.cohort==cohort)]
        table = table.set_index("group").reindex(base.GROUPS)
        vals = [f"{r.difference:+.2f} [{r.ci_low:+.2f}, {r.ci_high:+.2f}]" for r in table.itertuples()]
        lines.append("|" + "|".join([title, *vals]) + "|")
        return table
    estimate = contrast_line("切换后前 5 s 意图 MAE，新 raw − 原 raw", "switch", "post5", "intent_mae_cm", "change_minus_original", "raw")
    contrast_line("固定目标意图 MAE，新 raw − 原 raw", "fixed", "entire", "intent_mae_cm", "change_minus_original", "raw")
    ball = contrast_line("切换后 20 s 球 MAE，新 raw − 新 time", "switch", "post", "ball_mae_cm", "raw_minus_reference", "time")
    contrast_line("切换后 20 s 球 MAE，新 raw − 原 raw", "switch", "post", "ball_mae_cm", "change_minus_original", "raw")
    contrast_line("切换后 20 s 球 MAE，新 time − 原 time", "switch", "post", "ball_mae_cm", "change_minus_original", "time")
    contrast_line("切换后前 5 s 球 MAE，新 raw − 新 time", "switch", "post5", "ball_mae_cm", "raw_minus_reference", "time")
    contrast_line("固定目标球 MAE，新 raw − 新 time", "fixed", "entire", "ball_mae_cm", "raw_minus_reference", "time")
    contrast_line("切换后 20 s 球 MAE，新 raw − 新固定 0.75", "switch", "post", "ball_mae_cm", "raw_minus_reference", "fixed_0.75")
    contrast_line("切换后 20 s 球 MAE，两估计器 raw − time 的差值之差", "switch", "post", "ball_mae_cm", "interaction", "time")
    contrast_line("留出 70 个编号，切换后 20 s 球 MAE，新 raw − 新 time", "switch", "post", "ball_mae_cm", "raw_minus_reference", "time", "held70")
    lines += ["", f"估计响应方面，变点 raw 在 {int((estimate.difference<0).sum())}/3 档降低了切换初期意图 MAE，"
              f"其中 {int((estimate.ci_high<0).sum())} 档的差值区间整体低于零。", "",
              "|raw 切换后权重回落|已分配|起点过低|1 s 内|3 s 内|5 s 内|", "|---|---:|---:|---:|---:|---:|"]
    for (estimator, group), frame in drops[drops.task=="switch"].groupby(["estimator","group"]):
        rates = [f"{frame[f'by_{n}s'].mean():.0%}" for n in (1,3,5)]
        lines.append("|"+"|".join([f"{estimator} / {group}", str(len(frame)), str(int(frame.low_start.sum())), *rates])+"|")
    three = drops[drops.task=="switch"].groupby(["estimator","group"])["by_3s"].mean().unstack(0)
    inc = int((three.change > three.original).sum())
    lines += ["", f"权重响应方面，变点 raw 的 3 s 内回落率在 {inc}/3 档高于原 raw。"
              "回落以切换前末秒实际权重的均值为参考，连续 6 个有效决策低 0.10 才确认，分母为全部分配回合。", "",
              f"球位置方面，在切换后 20 s，变点 raw 相对同估计器 time 在 {int((ball.difference<0).sum())}/3 档降低球 MAE，"
              f"{int((ball.ci_high<0).sum())} 档区间整体低于零，{int((ball.ci_low>0).sum())} 档整体高于零。"
              "该比较同时包含控制介入时机和平均权重水平的影响。", "",
              "## 七种权重的完整比较", "",
              "每格依次为球 MAE（cm）、估计 MAE（cm）、实际平均权重、提交速度 RMS（cm/s）。", "",
              "|任务与权重|weak|middle|strong|", "|---|---:|---:|---:|"]
    for task, window in base.PRIMARY.items():
        for weight in sorted(diag.weight.unique()):
            vals = []
            for group in base.GROUPS:
                key = (task,group,weight,window)
                vals.append(" / ".join(f"{data[key+(m,)]*scale:.2f}" for m, scale in [
                    ("ball_mae_cm",1),("intent_mae_cm",1),("actual_weight",1),("submitted_rms_m_s",100)]))
            lines.append("|"+"|".join([f"{task} / {weight}", *vals])+"|")
    savings = []
    best_fixed = []
    for group in base.GROUPS:
        def post(weight, metric):
            return data[("switch", group, weight, "post", metric)]
        savings.append(100*(1-post("raw", "submitted_rms_m_s")/post("time", "submitted_rms_m_s")))
        candidates = sorted(w for w in diag.weight.unique() if w.startswith("fixed_"))
        best = min(candidates, key=lambda w: post(w, "ball_mae_cm"))
        best_fixed.append(f"{group} 为 {best[6:]}（{post(best, 'ball_mae_cm'):.2f} cm）")
    lines += ["", f"切换后，三档 raw 的提交速度 RMS 比 time 低 {min(savings):.0f}%–{max(savings):.0f}%。"
              "各档固定系数中球 MAE 最低的样本均值分别是" + "、".join(best_fixed) + "。"
              "这些系数来自本次固定网格的事后比较。整体结果支持变点 raw 可以在较低控制强度下达到与 time 相近的精度，"
              "对方差调度独立提高控制精度的证据仍然有限。"]
    lines += ["", "## 切换前后的变点 raw 调度", "",
              "每项为完整回合的等权均值。标准差列按决策时刻取样，分支间方差按转移后发布时间取样。", "",
              "|行为|窗口（s）|目标 SD（cm）|分支间方差（cm²）|目标权重|实际权重|执行速度 RMS（cm/s）|",
              "|---|---|---:|---:|---:|---:|---:|"]
    for group in base.GROUPS:
        for window, interval in (("pre1", "(19,20]"), ("post1", "(20,21]"), ("post3", "(20,23]"),
                                 ("post5", "(20,25]")):
            key = ("switch", group, "raw", window)
            vals = [f"{data[key+(metric,)]*scale:.3f}" for metric, scale in [
                ("posterior_sd_cm", 1), ("between_variance_cm2", 1), ("target_weight", 1),
                ("actual_weight", 1), ("executed_rms_m_s", 100)]]
            lines.append("|"+"|".join([group, interval, *vals])+"|")
    lines += ["", "## 恢复与固定目标代价", "",
              "恢复要求进入新目标 ±2 cm 并连续保持 1 s。中位时间只统计恢复者。", "",
              "|行为及权重|球恢复率 / 中位秒|意图恢复率 / 中位秒|原生成功率|", "|---|---:|---:|---:|"]
    for r in diag[diag.task=="switch"].itertuples():
        lines.append(f"|{r.group} / {r.weight}|{r.ball_recovery_rate:.0%} / {r.ball_recovery_median_s:.2f}|"
                     f"{r.intent_recovery_rate:.0%} / {r.intent_recovery_median_s:.2f}|{r.native_success:.0%}|")
    lines += ["", "切换后球恢复率的差值按全部分配回合计算。两组中位秒数分别只使用各自恢复的回合。", "",
              "|比较|行为|恢复率差及 95% 区间（百分点）|中位秒数（前者 / 后者）|", "|---|---|---:|---:|"]
    for r in recovery[(recovery.cohort=="all") & (recovery.outcome=="ball")].itertuples():
        label = "变点 raw 减 time" if r.contrast=="raw_minus_time" else "变点 raw 减原 raw"
        lines.append(f"|{label}|{r.group}|{r.difference_pp:+.0f} [{r.ci_low:+.0f}, {r.ci_high:+.0f}]|"
                     f"{r.median_a_s:.2f} / {r.median_b_s:.2f}|")
    lines += ["", "|固定目标 raw|前 5 s 误回落回合|稳定期误回落回合|", "|---|---:|---:|"]
    for (estimator, group), f in drops[drops.task=="fixed"].groupby(["estimator","group"]):
        lines.append(f"|{estimator} / {group}|{(f.false_startup>0).sum()} / {len(f)}|{(f.false_steady>0).sum()} / {len(f)}|")
    lines += ["", "固定系数与 time 给出同一权重规则下更换估计器的闭环效果。raw 同时改变参考中位数和方差反馈，"
              "差值之差仅描述 raw 相对收益随估计器的变化。所有区间限于单 seed，留出编号与主分析共享同一批起点。", "",
              "完整回合与有效前缀的样本数、后验区间覆盖率和宽度、限幅及控制量见[窗口表](windows.csv)。"
              "逐组早停原因、恢复失败数与求解回退见[诊断表](diagnostics.csv)。"
              "估计器逐格差值和留出子集见[跨估计器比较](estimator_contrasts.csv)。"]
    (out / "report_zh.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def extended_report(output, manifest, episodes, windows, curves, summaries, diag, differences):
    out = output / "comparison"
    protocol = manifest["identity"]["protocol"]
    history = ROOT / protocol["historical"]
    snapshots = output / "protocol/inputs"
    old_manifest = read_yaml(snapshots / protocol["historical"] / "protocol/manifest.yaml")
    split = read_yaml(snapshots / protocol["replay"] / "protocol/sources.yaml")["split"]
    held = set(split["evaluate"])
    if len(held) != 70 or held.intersection(split["develop"]):
        raise ValueError("Unexpected replay holdout IDs")
    old_episodes, old_windows, raw_curves, drops, history_sources = [], [], [], [], []
    for key, row in manifest["identity"]["cases"].items():
        if row[0] == "smoke":
            continue
        labels = dict(zip(base.KEYS, row[1:]))
        last = old_manifest["attempts"][key][-1]
        folder = history / last["directory"]
        if last["status"] != "complete" or file_digest(folder/"rollout.npz") != last["archive_sha256"]:
            raise ValueError(f"Unverified historical archive: {key}")
        e, w, c = base.read_cell(folder, labels, change_response=True)
        old_episodes.append(e)
        old_windows.append(w)
        history_sources.append(dict(cell=key, directory=last["directory"], sha256=last["archive_sha256"]))
        if labels["weight"] == "raw":
            current = output / manifest["attempts"][key][-1]["directory"]
            for estimator, path in (("original", folder), ("change", current)):
                drops.extend(event_rows(path, dict(labels, estimator=estimator)))
            if labels["task"] == "switch":
                raw_curves.append(c.assign(estimator="original"))
    old_windows = pd.concat(old_windows, ignore_index=True)
    all_windows = pd.concat((windows.assign(estimator="change"), old_windows.assign(estimator="original")), ignore_index=True)
    contrasts = contrast_table(all_windows, held, protocol)
    comparison_episodes = pd.concat((episodes.assign(estimator="change"),
                                     pd.concat(old_episodes, ignore_index=True).assign(estimator="original")))
    recovery = recovery_comparisons(comparison_episodes, held, protocol)
    drops = pd.DataFrame(drops)
    raw_curves.append(curves[(curves.task=="switch") & (curves.weight=="raw")].assign(estimator="change"))
    response = pd.concat(raw_curves, ignore_index=True)
    for name, table in (("historical_sources", pd.DataFrame(history_sources)), ("estimator_contrasts", contrasts),
                        ("weight_drop_episodes", drops), ("response_curves", response), ("recovery_contrasts", recovery)):
        table.to_csv(out / f"{name}.csv", index=False)
    response_figure(out, response)
    render(out, summaries, diag, contrasts, drops, recovery)
    shutil.copy2(__file__, out / "changepoint_report.py")
    save_yaml(dict(history=protocol["historical"], formal_groups=len(history_sources), held_env_ids=sorted(held),
                   report_sha256=file_digest(Path(__file__)), report_md_sha256=file_digest(out/"report_zh.md")),
              out / "comparison_sources.yaml")


def generate(output):
    base.generate(output, extended_report=extended_report)
