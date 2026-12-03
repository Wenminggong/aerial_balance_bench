"""Episode-level analysis of the reactive velocity-weight ablation, from frozen trajectories."""
from __future__ import annotations

from itertools import product
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import ROOT, read_yaml
from .reactive_report import masked_mean
from .reporting import save_yaml
from .velocity_audit import file_digest
from .weight_ablation import GROUPS

KEYS = ["task", "group", "weight"]
PRIMARY = {"fixed": "entire", "switch": "post"}
WINDOWS = {
    "fixed": {"first5": (0, 5), "entire": (0, 30), "last5": (25, 30)},
    "switch": {"entire": (0, 40), "pre": (0, 20), "post": (20, 40), "post5": (20, 25),
               "last5": (35, 40), "pre1": (19, 20), "post1": (20, 21)},
}


def recovery(error_cm, valid, boundary, dwell, dt):
    """Time of the first confirmation (the last sample of a full in-zone dwell)."""
    inside = (error_cm[boundary:] <= 2.) & valid[boundary:]
    result = np.full(valid.shape[1], np.nan)
    if len(inside) >= dwell:
        count = np.vstack((np.zeros(valid.shape[1], dtype=int), inside.cumsum(axis=0)))
        reached = (count[dwell:] - count[:-dwell]) == dwell
        ever = reached.any(axis=0)
        result[ever] = (np.argmax(reached[:, ever], axis=0) + dwell) * dt
    return result


def read_cell(directory, labels, *, change_response=False):
    cfg = read_yaml(directory / "resolved_config.yaml")
    dt = cfg["step_dt"]
    horizon = round(cfg["environment"]["env"]["episode_length_s"] / dt)
    boundary = round(20 / dt)
    with np.load(directory / "rollout.npz", allow_pickle=False) as data:
        valid = data["sample_valid"] & (data["episode_id"] == 0)
        ticks = np.arange(1, len(valid) + 1)[:, None]
        lengths = valid.sum(axis=0)
        env_ids = np.arange(len(lengths))
        end = (lengths - 1, env_ids)
        terminated = data["terminated"]
        if (np.any(lengths == 0) or not np.array_equal(valid, ticks <= lengths)
                or not np.array_equal(valid & (terminated | data["truncated"]), ticks == lengths)):
            raise ValueError(f"Invalid first-episode transitions: {directory}")
        complete = (lengths == horizon) & ~terminated[end]
        g = data["step_pg"]
        ball = 100 * abs(data["step_pb"].astype(float) - g)
        intent = 100 * abs(data["estimate"] - g)
        decision_error = 100 * abs(data["policy_estimate"] - g)
        quantiles = data["policy_velocity_weight_quantiles"]
        covered = (quantiles[..., 1] <= g) & (g <= quantiles[..., 5])
        active = valid & data["policy_control_active"].astype(bool)
        fallback = data["acados_nmpc_fallback"].astype(bool)
        applied = active & ~fallback
        weights = data["velocity_weight_weight"]
        fields = {
            "ball_mae_cm": (ball, valid), "intent_mae_cm": (intent, valid),
            "decision_error_cm": (decision_error, active),
            "posterior_sd_cm": (100 * np.sqrt(data["policy_velocity_weight_goal_variance"]), active),
            "coverage90": (covered, active), "target_weight": (data["policy_velocity_weight_target"], active),
            "actual_weight": (weights, applied),
            "high_weight_error_fraction": ((weights >= .9) & (decision_error > 2.), applied),
            "acceleration_limited_fraction": (data["velocity_weight_acceleration_limited"], applied),
            "velocity_limited_fraction": (data["velocity_weight_velocity_limited"], applied),
        }
        if change_response:
            fields["width90_cm"] = (100 * (quantiles[..., 5] - quantiles[..., 1]), active)
            if "posterior_jump_probability" in data.files:
                fields["jump_probability"] = (data["posterior_jump_probability"], valid)
                fields["between_variance_cm2"] = (10000 * data["posterior_between_variance"], valid)
        for name, key in (("submitted", "step_command_z"), ("executed", "step_executed_command_z"),
                          ("increment", "actions")):
            values = data[key].reshape(valid.shape).astype(float)
            fields[name + "_rms_m_s"] = (values ** 2, valid)
        for name, (values, mask) in fields.items():
            if not np.isfinite(values[mask]).all():
                raise ValueError(f"Nonfinite {name}: {directory}")
        zone = cfg["environment"]["unified_tracking_evaluator"]["target_zone"]
        outside = np.max(np.where(valid & (ball > zone * 100), ticks, 0), axis=0)
        success = (outside < lengths) & (outside + 1 < horizon)
        benchmark = read_yaml(directory / "benchmark_metrics.yaml")
        if not np.isclose(success.mean(), benchmark["constant_success_rate"], atol=1e-6, rtol=0):
            raise ValueError(f"Native success differs: {directory}")
        switched = labels["task"] == "switch"
        episodes = pd.DataFrame(dict(**labels, env_id=env_ids, steps=lengths, full=complete, early=~complete,
            native_success=success, g0_m=g[0], initial_ball_m=data["observations"][0, :, 0],
            g1_m=data["schedule_second_goal"][0] if switched else np.nan, active_steps=active.sum(0),
            fallback_steps=(active & fallback).sum(0), reached_switch=(lengths > boundary) & switched,
            terminated=terminated[end], truncated=data["truncated"][end]))
        for cause in ("theta", "ball", "task"):
            episodes["termination_" + cause] = data["step_termination_" + cause][end].astype(bool) & terminated[end]
        if switched:
            for name, values in (("ball", ball), ("intent", intent)):
                episodes[name + "_recovery_s"] = recovery(values, valid, boundary, round(1 / dt), dt)
        windows = []
        intervals = dict(WINDOWS[labels["task"]])
        if switched and change_response:
            intervals["post3"] = (20, 23)
        for name, (start, stop) in intervals.items():
            interval = (ticks > round(start / dt)) & (ticks <= round(stop / dt))
            samples = (valid & interval).sum(0)
            frame = episodes[KEYS + ["env_id", "full"]].copy()
            frame["window"], frame["samples"] = name, samples
            frame["whole_window"] = samples == round((stop - start) / dt)
            for metric, (values, mask) in fields.items():
                mean = masked_mean(values, mask & interval, 0)
                frame[metric] = np.sqrt(mean) if "_rms_" in metric else mean
            windows.append(frame)
        curve = pd.DataFrame(dict(**labels, endpoint_s=ticks[:, 0] * dt, decision_s=(ticks[:, 0]-1)*dt,
                                  n_valid=valid.sum(1), n_applied=applied.sum(1)))
        for metric, (values, mask) in fields.items():
            mean = masked_mean(values, mask, 1)
            curve[metric] = np.sqrt(mean) if "_rms_" in metric else mean
    return episodes, pd.concat(windows), curve


def summarize(windows):
    metrics = windows.columns[windows.columns.get_loc("whole_window") + 1:].tolist()
    rows = []
    for keys, frame in windows.groupby(KEYS + ["window"]):
        for cohort, selected in (("complete", frame[frame.full]), ("prefix", frame[frame.samples > 0])):
            for metric in metrics:
                values = selected[metric].dropna()
                rows.append(dict(zip(KEYS + ["window"], keys), cohort=cohort, metric=metric,
                    first_episodes=len(frame), entered=int((frame.samples > 0).sum()),
                    covered=int(frame.whole_window.sum()), included=len(values), samples=int(selected.samples.sum()),
                    mean=values.mean(), median=values.median(), p90=values.quantile(.9)))
    return pd.DataFrame(rows)


def comparisons(windows, episodes, protocol):
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    rows = []
    fixed = [f"fixed_{w:.2f}" for w in protocol["fixed_weights"]]
    pairs = [("fixed_0.50", fixed[-1]), ("fixed_0.75", fixed[-1]), ("time", "fixed_0.75"),
             *(("raw", other) for other in [*fixed, "time"])]
    def compare(task, group, window, metric, sets):
        estimates = {}
        for weight, data in sorted(sets.items()):
            x = np.asarray(data, float)
            x = x[np.isfinite(x)]
            if len(x):
                draws = rng.integers(len(x), size=(protocol["bootstrap_replicates"], len(x)))
                estimates[weight] = (len(x), x.mean(), x[draws].mean(axis=1))
        for a, b in pairs:
            n1, m1, s1 = estimates.get(a, (0, np.nan, None))
            n2, m2, s2 = estimates.get(b, (0, np.nan, None))
            lo, hi = np.quantile(s1 - s2, [.025, .975]) if n1 and n2 else (np.nan, np.nan)
            rows.append(dict(task=task, group=group, window=window, metric=metric, method=a, reference=b,
                             n_method=n1, n_reference=n2, difference=m1-m2, ci_low=lo, ci_high=hi))
    for (task, group, window), frame in windows.groupby(["task", "group", "window"]):
        for metric in ("ball_mae_cm", "intent_mae_cm"):
            compare(task, group, window, metric, {w: f[metric] for w, f in frame[frame.full].groupby("weight")})
    for (task, group), frame in episodes.groupby(["task", "group"]):
        compare(task, group, "entire", "native_success_pp",
                {w: 100*f.native_success for w, f in frame.groupby("weight")})
        if task == "switch":
            for name in ("ball", "intent"):
                compare(task, group, "post", name+"_recovery_pp",
                        {w: 100*f[name+"_recovery_s"].notna() for w, f in frame.groupby("weight")})
    return pd.DataFrame(rows)


def episode_summary(episodes):
    rows = []
    for keys, frame in episodes.groupby(KEYS):
        jump = frame.g1_m - frame.g0_m
        row = dict(zip(KEYS, keys), first_episodes=len(frame), complete=int(frame.full.sum()),
                   early_rate=frame.early.mean(), native_success=frame.native_success.mean(),
                   fallback_steps=int(frame.fallback_steps.sum()),
                   fallback_rate=frame.fallback_steps.sum()/max(frame.active_steps.sum(), 1),
                   jump_left=int((jump<0).sum()), jump_right=int((jump>0).sum()),
                   mean_abs_jump_cm=100*jump.abs().mean())
        for reason in ("theta", "ball", "task"):
            row["termination_" + reason] = int(frame["termination_" + reason].sum())
        if keys[0] == "switch":
            row["early_before_switch"] = int((~frame.reached_switch).sum())
            for name in ("ball", "intent"):
                t = frame[name+"_recovery_s"]
                row.update({name+"_recovered": int(t.notna().sum()), name+"_recovery_rate": t.notna().mean(),
                            name+"_not_recovered_after_switch": int((frame.reached_switch & t.isna()).sum()),
                            name+"_recovery_median_s": t.median()})
        rows.append(row)
    return pd.DataFrame(rows)


def save_figure(out, figure, name):
    for extension in ("png", "pdf"):
        figure.savefig(out / f"{name}.{extension}", dpi=150)
    plt.close(figure)


def figures(out, curves, summary, diagnostics):
    colors = dict(zip(sorted(curves.weight.unique()), plt.get_cmap("tab10").colors))
    for task, frame in curves.groupby("task"):
        metrics = [("ball_mae_cm", "Ball MAE (cm)"), ("intent_mae_cm", "Intent MAE (cm)"),
                   ("actual_weight", "Applied weight")]
        fig, axes = plt.subplots(3, 3, figsize=(13, 8), sharex=True, sharey="row", layout="constrained")
        for col, group in enumerate(GROUPS):
            for row, (metric, label) in enumerate(metrics):
                ax = axes[row, col]
                for weight, f in frame[frame.group == group].groupby("weight"):
                    ax.plot(f.decision_s if metric == "actual_weight" else f.endpoint_s, f[metric],
                            color=colors[weight], label=weight, lw=1.4)
                if task == "switch":
                    ax.axvline(20, color="black", ls=":", lw=1)
                ax.grid(alpha=.2)
                if row == 0: ax.set_title(group)
                if col == 0: ax.set_ylabel(label)
                if row == 2: ax.set_xlabel("Episode time (s)")
        axes[0, -1].legend(fontsize=7, ncol=2)
        save_figure(out, fig, f"{task}_trajectories")
    metrics = [("decision_error_cm", "Decision-time intent MAE (cm)"), ("posterior_sd_cm", "Posterior SD (cm)"),
               ("coverage90", "90% interval coverage"), ("actual_weight", "Applied weight"),
               ("target_weight", "Requested weight"), ("high_weight_error_fraction", "High weight & error >2 cm")]
    fig, axes = plt.subplots(3, 2, figsize=(10, 9), sharex=True, layout="constrained")
    frame = curves[(curves.task == "switch") & (curves.weight == "raw")]
    for ax, (metric, label) in zip(axes.flat, metrics):
        for group, f in frame.groupby("group"):
            ax.plot(f.decision_s - 20, f[metric], label=group)
        ax.axvline(0, color="black", ls=":", lw=1)
        ax.grid(alpha=.2)
        ax.set_ylabel(label)
    axes[0, 0].legend()
    for ax in axes[-1]: ax.set_xlabel("Time from goal change (s)")
    save_figure(out, fig, "switch_raw_response")
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained", sharex=True)
    for row, (task, window) in enumerate(PRIMARY.items()):
        selected = summary[(summary.task == task) & (summary.window == window) & (summary.cohort == "complete")]
        for col, (metric, label) in enumerate([("ball_mae_cm", "Ball MAE (cm)"), ("intent_mae_cm", "Intent MAE (cm)"),
                                                ("success", "Native success (%)")]):
            ax = axes[row, col]
            for group, color in zip(GROUPS, ("#2069a3", "#ab5122", "#347653")):
                if metric == "success":
                    values = diagnostics[(diagnostics.task == task) & (diagnostics.group == group)].set_index("weight").native_success*100
                else:
                    values = selected[(selected.group == group) & (selected.metric == metric)].set_index("weight")["mean"]
                fixed = sorted(w for w in values.index if w.startswith("fixed_"))
                ax.plot([float(w.split("_")[1]) for w in fixed], values[fixed], "o-", color=color, label=group)
                weight_window = "entire" if metric == "success" else window
                weights = summary[(summary.task == task) & (summary.window == weight_window) &
                                  (summary.group == group) & (summary.cohort == "complete") &
                                  (summary.metric == "actual_weight")].set_index("weight")["mean"]
                for w, marker in (("time", "^"), ("raw", "D")):
                    ax.plot(weights[w], values[w], marker=marker, color=color, ls="none", markeredgecolor="black")
            ax.set_ylabel(label)
            ax.set_title(f"{task} / {window}" if metric != "success" else f"{task} / entire")
            ax.grid(alpha=.2)
            if row == 1: ax.set_xlabel("Fixed or mean applied weight")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Fixed weights (circles), time (triangles), raw (diamonds)")
    save_figure(out, fig, "fixed_weight_response")


def write_report(out, summaries, diag, diffs):
    data = summaries[summaries.cohort == "complete"].set_index(KEYS + ["window", "metric"])
    def mean(task, group, weight, window, metric):
        return data.loc[(task, group, weight, window, metric), "mean"]
    def fmt(x):
        return f"{x:.2f}" if np.isfinite(x) else "—"
    lines = ["# Reactive NMPC 动作权重消融", "",
             f"每组 100 个首回合，seed 2027。42 个正式组共 {int(diag.first_episodes.sum()):,} 回合，"
             f"{int(diag.complete.sum()):,} 个跑满任务时长，求解回退共 {diag.fallback_steps.sum()} 步。"
             "另有 2 个 weak 切换 smoke 回合。表中误差是完整回合等权的均值，单位为 cm。", "",
             "## 主要闭环结果", "",
             "固定目标使用完整 30 s，目标切换使用切换后 20 s。每格依次为球位置 MAE 和意图估计 MAE。", "",
             "|任务|权重|weak|middle|strong|", "|---|---|---:|---:|---:|"]
    for task, window in PRIMARY.items():
        for weight in sorted(diag.weight.unique()):
            values = [f"{mean(task,g,weight,window,'ball_mae_cm'):.2f} / {mean(task,g,weight,window,'intent_mae_cm'):.2f}" for g in GROUPS]
            lines.append("|"+"|".join([task, weight, *values])+"|")
    lines += ["", "## 预先指定的差值", "",
              "数值为前者减后者的球 MAE，括号为 2,000 次独立整回合 bootstrap 的描述性 95% 区间。", "",
              "|任务与窗口|对比|weak|middle|strong|", "|---|---|---:|---:|---:|"]
    counts = {}
    for task, window in [*PRIMARY.items(), ("switch", "post5")]:
        for a, b in [("fixed_0.50","fixed_1.00"), ("fixed_0.75","fixed_1.00"), ("time","fixed_0.75"), ("raw","fixed_0.75"), ("raw","time")]:
            f = diffs[(diffs.task==task)&(diffs.window==window)&(diffs.method==a)&(diffs.reference==b)&
                      (diffs.metric=="ball_mae_cm")].set_index("group").loc[list(GROUPS)]
            counts[(task,window,a,b)] = (int((f.ci_high<0).sum()), int((f.ci_low>0).sum()))
            values = [f"{r.difference:+.2f} [{r.ci_low:+.2f}, {r.ci_high:+.2f}]" for r in f.itertuples()]
            lines.append("|"+"|".join([f"{task} / {window}", f"{a} − {b}", *values])+"|")
    lines += ["", "## 切换后估计误差与实时权重", "",
              "raw 使用动作前已发布的后验。下表每格依次为决策估计 MAE（cm）、后验标准差（cm）、90% 区间覆盖率和实际权重。", "",
              "|行为|切换前 1 s|切换后第 1 s|切换后前 5 s|高权重且误差 >2 cm 的后 20 s 步数比例|",
              "|---|---:|---:|---:|---:|"]
    for group in GROUPS:
        values = []
        for window in ("pre1", "post1", "post5"):
            x = [mean("switch",group,"raw",window,m) for m in ("decision_error_cm","posterior_sd_cm","coverage90","actual_weight")]
            values.append(f"{x[0]:.2f} / {x[1]:.2f} / {x[2]:.1%} / {x[3]:.3f}")
        frac = mean("switch",group,"raw","post","high_weight_error_fraction")
        lines.append("|"+"|".join([group,*values,f"{frac:.1%}"])+"|")
    lines += ["", "## 平均权重与控制量", "",
              "各格依次为实际平均权重和提交速度 RMS（cm/s），固定任务取 30 s 全程，切换任务取后 20 s。", "",
              "|任务|方案|weak|middle|strong|", "|---|---|---:|---:|---:|"]
    for task, window in PRIMARY.items():
        for weight in ("fixed_0.50", "fixed_0.75", "fixed_1.00", "time", "raw"):
            values = [f"{mean(task, g, weight, window, 'actual_weight'):.3f} / "
                      f"{100*mean(task, g, weight, window, 'submitted_rms_m_s'):.2f}" for g in GROUPS]
            lines.append("|"+"|".join([task, weight, *values])+"|")
    lines += ["", "## 新目标恢复情况", "",
              "恢复要求在 ±2 cm 内连续保持 1 s，时间从切换计至首次满足完整保持时长。恢复率分母包含所有分配的首回合。中位时间仅统计恢复者。", "",
              "|行为|方案|球恢复率 / 中位秒数|估计恢复率 / 中位秒数|切换前早停|原生全回合成功率|",
              "|---|---|---:|---:|---:|---:|"]
    for r in diag[diag.task=="switch"].itertuples():
        lines.append(f"|{r.group}|{r.weight}|{r.ball_recovery_rate:.0%} / {fmt(r.ball_recovery_median_s)}|"
                     f"{r.intent_recovery_rate:.0%} / {fmt(r.intent_recovery_median_s)}|{r.early_before_switch:.0f}|{r.native_success:.0%}|")
    lines += ["", "## 如何判读这次消融", ""]
    for task, window in PRIMARY.items():
        def directions(a,b):
            lower, higher = counts[(task,window,a,b)]
            return f"{lower} 档降低、{higher} 档升高、{3-lower-higher} 档区间跨零"
        means = "、".join(f"{mean(task,g,'raw',window,'actual_weight'):.3f}" for g in GROUPS)
        lines.append(f"- {task} 任务中，固定 0.50 相对全量的球 MAE 为{directions('fixed_0.50','fixed_1.00')}。"
                     f"raw 相对固定 0.75 为{directions('raw','fixed_0.75')}，相对 time 为{directions('raw','time')}。"
                     f"三档 raw 的实际平均权重依次为 {means}。")
    lines += ["", "各档固定系数的最低样本均值仅用于描述固定网格的性能范围。"
              "表中最后两列的正值表示动态方案的误差较高。", "",
              "|任务|人模型|固定网格中最低均值的系数|该系数球 MAE（cm）|raw 减该系数（cm）|time 减该系数（cm）|",
              "|---|---|---:|---:|---:|---:|"]
    for (task, window), group in product(PRIMARY.items(), GROUPS):
        weights = sorted(w for w in diag.weight.unique() if w.startswith("fixed_"))
        fixed = {w: mean(task, group, w, window, "ball_mae_cm") for w in weights}
        available = {w: m for w, m in fixed.items() if np.isfinite(m)}
        if available:
            w = min(available, key=available.get)
            base = fixed[w]
            lines.append(f"|{task}|{group}|{w.split('_')[1]}|{base:.2f}|"
                         f"{mean(task,group,'raw',window,'ball_mae_cm')-base:+.2f}|"
                         f"{mean(task,group,'time',window,'ball_mae_cm')-base:+.2f}|")
    lines.append("")
    for group in GROUPS:
        def raw(window, metric):
            return mean("switch", group, "raw", window, metric)
        err = raw("post1","decision_error_cm") - raw("pre1","decision_error_cm")
        sd = raw("post1","posterior_sd_cm") - raw("pre1","posterior_sd_cm")
        weight = raw("post1","actual_weight") - raw("pre1","actual_weight")
        lines.append(f"- {group} 切换后首秒相对切换前一秒，决策估计 MAE 变化 {err:+.2f} cm，"
                     f"后验标准差变化 {sd:+.2f} cm，实际权重变化 {weight:+.3f}。")
    lines += ["", "实际权重和控制命令强度须结合窗口表判断。固定 0.75 根据独立历史 reactive 轨迹预先指定。"
              "切换后原估计器继续累积旧目标观测。误差变大而后验标准差不随之上升时，方差信号对该次跳变的反映有限。"
              "本轮只比较三类策略，策略差值同时包含权重水平和施加时机的影响。单 seed 的描述性区间跨零时，方法间差异仍未确定。", "",
              "完整回合与全部有效前缀的分母、样本数、MAE 中位数及 P90、控制量 RMS 和限幅见 [窗口表](windows.csv)。"
              "方向、跳变量、早停原因、恢复失败数和回退率见[组别诊断](diagnostics.csv)。"
              "决策时刻和物理转移终点分别归档，切换以第 1,201 次转移为起点。"]
    primary = diffs[((diffs.task == "fixed") & (diffs.window == "entire")) |
                    ((diffs.task == "switch") & (diffs.window == "post"))]
    primary = primary[(primary.metric == "ball_mae_cm") & (primary.method == "raw")]
    def directional(reference):
        subset = primary[primary.reference == reference]
        lo, hi = int((subset.ci_high < 0).sum()), int((subset.ci_low > 0).sum())
        return f"{lo} 个区间低于零、{hi} 个高于零、{len(subset)-lo-hi} 个包含零"
    lines[3:3] = ["", "六个预先指定的任务与行为组合中，raw 相对固定 0.75 的球位置 MAE 差值有"
                   + directional("fixed_0.75") + "。raw 相对纯时间调度有" + directional("time") + "。"
                   "比较不同固定系数时，结合其平均控制强度、切换后恢复率和误差分布判断。"]
    (out / "report_zh.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def generate(output: Path, *, extended_report=None):
    manifest = read_yaml(output / "protocol/manifest.yaml")
    for section in ("inputs", "runtime"):
        for name, expected in manifest["identity"][section].items():
            relative = Path(name).relative_to(ROOT) if Path(name).is_absolute() else Path(name)
            if file_digest(output / "protocol" / section / relative) != expected:
                raise ValueError(f"Frozen {section} snapshot changed: {name}")
    frames, windows, curves = [], [], []
    protocol = manifest["identity"]["protocol"]
    sources = []
    for key, row in manifest["identity"]["cases"].items():
        attempts = manifest["attempts"].get(key, [])
        if not attempts or attempts[-1]["status"] != "complete":
            raise ValueError(f"Incomplete group: {key}")
        last = attempts[-1]
        directory = output / last["directory"]
        if last["archive_sha256"] != file_digest(directory / "rollout.npz"):
            raise ValueError(f"Archive changed: {directory}")
        stem = key.replace("/", "__") + "__" + directory.name + ".yaml"
        cfg = read_yaml(directory / "resolved_config.yaml")
        if read_yaml(output / "protocol" / stem) != cfg["experiment"]:
            raise ValueError(f"Frozen and executed configuration differ: {directory}")
        if row[0] == "smoke":
            continue
        e, w, c = read_cell(directory, dict(zip(KEYS, row[1:])), change_response=extended_report is not None)
        frames.append(e)
        windows.append(w)
        curves.append(c)
        sources.append(dict(cell=key, attempt=last["directory"], sha256=last["archive_sha256"]))
    episodes, windows, curves = (pd.concat(x, ignore_index=True) for x in (frames, windows, curves))
    summaries = summarize(windows)
    diagnostics = episode_summary(episodes)
    diffs = comparisons(windows, episodes, protocol)
    out = output / "comparison"
    out.mkdir(exist_ok=True)
    for name, table in [("episodes", episodes), ("episode_windows", windows), ("curves", curves),
                        ("windows", summaries), ("diagnostics", diagnostics), ("contrasts", diffs),
                        ("sources", pd.DataFrame(sources))]:
        table.to_csv(out / (name + ".csv"), index=False)
    figures(out, curves, summaries, diagnostics)
    if extended_report is None:
        write_report(out, summaries, diagnostics, diffs)
    else:
        extended_report(output, manifest, episodes, windows, curves, summaries, diagnostics, diffs)
    shutil.copy2(__file__, out / "ablation_report.py")
    save_yaml(dict(status="complete", formal_groups=len(sources), formal_first_episodes=len(episodes),
                   complete_episodes=int(episodes.full.sum()), early=int(episodes.early.sum()),
                   fallback_steps=int(episodes.fallback_steps.sum()), smoke_first_episodes=2,
                   audited_formal_transitions=int(episodes.steps.sum()),
                   bootstrap_replicates=protocol["bootstrap_replicates"], bootstrap_seed=protocol["bootstrap_seed"],
                   report_sha256=file_digest(Path(__file__))), output / "protocol/completion.yaml")
