"""Publish tables, paired trajectory figures and conclusions for this run."""
from __future__ import annotations

import json
from pathlib import Path
import warnings
from xml.etree import ElementTree

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from refine_offline_human_intent_estimation.data.core import sha256
from ..protocol import DT, dump_json, publish_directory
from .analysis import I, SHAPE, paired_comparisons, read_cases, real_shapes, separations, whole_disturbance_gates
from .protocol import read_manifest
from .simulation import smoke_checks

NAMES = {"A": "Operator A", "B": "Operator B", "middle_pid": "Middle PID", "zero": "Zero hand command"}
COLORS = ("#2d6b93", "#776394", "#c56428", "#596867")


def band(ax, series, label, color):
    time = np.arange(1, len(series) + 1) * DT
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all lanes may have already terminated
        mean = np.nanmean(series, axis=1)
        low, high = np.nanpercentile(series, [25, 75], axis=1)
    ax.plot(time, mean, color=color, label=label, lw=1.4)
    ax.fill_between(time, low, high, alpha=.13, color=color, linewidth=0)


def finish(fig, directory, name):
    fig.savefig(directory / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def figures(out, m, balls, reps, pairs, by_goal, chosen_id):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), sharey=True, layout="constrained")
    for ax, name in zip(axes, ("A", "B")):
        for goal, color in zip(m["goals"], COLORS):
            band(ax, 100 * balls[name, goal], f"Goal {goal * 100:.0f} cm", color)
            ax.axhline(100 * goal, color=color, lw=.8, ls="--")
        ax.set(title=NAMES[name], xlabel="Time (s)", xlim=(0, 30))
    axes[0].set_ylabel("Ball position (cm)")
    axes[1].legend()
    finish(fig, out, "ball_tracking.png")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), layout="constrained")
    for name, color in zip(NAMES, COLORS):
        band(axes[0], 100 * (balls[name, .45] - balls[name, .25]), NAMES[name], color)
        band(axes[1], 100 * (balls[name, .35] - .35), NAMES[name], color)
    for ax, ref, label in zip(axes, [20, 0], ["Side-target separation (cm)", "Center-target signed drift (cm)"]):
        ax.axhline(ref, color="black", lw=.8, ls="--")
        ax.set(xlabel="Time (s)", ylabel=label, xlim=(0, 30))
    axes[1].legend(fontsize=8)
    finish(fig, out, "separation_drift.png")

    matrix = pairs.pivot(index="profile", columns="ou_id", values="passed").loc[list(m["profiles"]), m["disturbance_ids"]]
    fig, (ax, errors_ax) = plt.subplots(1, 2, figsize=(11, 5.5), sharey=True,
                                         gridspec_kw={"width_ratios": [3, 1.2]}, layout="constrained")
    from matplotlib.colors import ListedColormap
    ax.imshow(matrix, cmap=ListedColormap(["#eed4c3", "#278273"]), vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(matrix.columns)), labels=matrix.columns, rotation=45)
    ax.set_yticks(range(len(matrix)), labels=[f"{n}   {int(matrix.loc[n].sum())}/12" for n in matrix.index])
    ax.set(xlabel="Archived disturbance ID", title="Three-goal gate per disturbance  /  green = pass")
    late = by_goal.groupby("profile").late_mae_m.mean().reindex(matrix.index) * 100
    errors_ax.barh(np.arange(len(late)), late, color="#496981", height=.65)
    errors_ax.set(xlabel="Late ball MAE (cm)", title="Three goals, equal weight")
    ax.set_ylim(len(matrix) - .5, -.5)
    finish(fig, out, "joint_gates.png")

    ci = m["disturbance_ids"].index(chosen_id)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 5.6), sharex=True, layout="constrained")
    for col, name in enumerate(("A", "B")):
        trace = reps[name, .35][:, ci]
        x = np.arange(1, len(trace) + 1) * DT
        axes[0, col].plot(x, trace[:, I["human_target_vel_z"]] * 100, color=COLORS[0], label="Command", lw=2)
        axes[0, col].plot(x, trace[:, I["human_vel_z"]] * 100, color=COLORS[2], label="Measured", ls="--", lw=1)
        axes[0, col].set(title=f"{NAMES[name]}  /  OU {chosen_id}", ylabel="Hand velocity (cm/s)")
        axes[1, col].plot(x, np.rad2deg(trace[:, I["theta"]]), color=COLORS[1], lw=1)
        axes[1, col].set(xlabel="Time (s)", ylabel="Beam angle (deg)", xlim=(0, 30))
    axes[0, 1].legend()
    finish(fig, out, "hand_servo.png")


def format_num(x, scale=1, places=2):
    return f"{x * scale:.{places}f}" if np.isfinite(x) else "—"


def write_report(out, m, trials, profile_table, delta, contrasts, real, chosen_id):
    profiles = profile_table.set_index("profile")
    lines = ["# 随机悬停工况下的分人模型闭环验证", "",
             f"共 {len(trials)} 条正式 Isaac 轨迹，{int(trials.complete.sum())} 条正常达到 30 s。"
             "每个目标从球位 0.35 m、静止状态开始。A、B、原中等强度 PID 和零手速对照共享 12 条无人机扰动。"
             "同时通过两个侧向目标的后段 MAE ≤5 cm 和中心目标的后段 MAE ≤3 cm，且三次均完成，才记该扰动通过。", "",
             "## 闭环能力", "",
             "| 配置 | 完成轨迹 | 三目标通过扰动 | 0.25 m 后段 MAE（cm） | 0.35 m 后段 MAE（cm） | 0.45 m 后段 MAE（cm） |",
             "|---|---:|---:|---:|---:|---:|"]
    for name in NAMES:
        part = trials[trials.profile == name]
        vals = [format_num(part.loc[part.goal == g, "late_mae_m"].mean(), 100) for g in m["goals"]]
        lines.append(f"| {name} | {part.complete.sum()}/36 | {profiles.loc[name, 'passes']}/12 | "
                     + " | ".join(vals) + " |")
    if profiles.loc["middle_pid", "profile_pass"]:
        lines.extend(["", f"原中等强度 PID 在同一批扰动上通过 {profiles.loc['middle_pid', 'passes']}/12，"
                      "表明这组初态、无人机工况及人端执行机构能够达到预设的追踪精度。"])
    lines.extend(["", "后段取 (20, 30] s，表内均值限于正常完成的轨迹。"
                  "全部提前终止均计入通过率分母，各格的有效轨迹数保存在分目标表。"
                  "[分目标统计](by_goal.csv) · [提前终止及原因](early_terminations.csv) · [模型相对对照的配对差与区间](paired_comparisons.csv)",
                  "", "![两名操作者及三个目标，球位均值与四分位带](ball_tracking.png)", "",
                  "在同一扰动内对三个目标等权计算后段 MAE，再对完整配对的扰动求均值。下表给出个人模型减去对照的差值及按扰动重采样的 95% 区间。负值表示个人模型误差较小。", "",
                  "| 个人模型 | 对照 | 完整配对数 | MAE 差（cm） | 95% 区间（cm） |",
                  "|---|---|---:|---:|---:|"])
    for r in contrasts[(contrasts.goal == "all") & (contrasts.metric == "late_mae_m")].itertuples():
        lines.append(f"| {r.profile} | {r.reference} | {r.paired_n} | {format_num(r.difference, 100)} | "
                     f"[{format_num(r.lower, 100)}, {format_num(r.upper, 100)}] |")
    lines.extend(["", "## 目标分离与中心漂移", "",
                  "| 配置 | 1 s 分离（cm） | 3 s | 5 s | 20–30 s | 中心后段有符号漂移（cm） |",
                  "|---|---:|---:|---:|---:|---:|"])
    for name in NAMES:
        part = delta[delta.profile == name]
        values = [format_num(part[k].mean(), 100) for k in ("at_1s_m", "at_3s_m", "at_5s_m", "late_m")]
        drift = trials.loc[(trials.profile == name) & (trials.goal == .35), "late_signed_m"].mean()
        lines.append(f"| {name} | " + " | ".join([*values, format_num(drift, 100)]) + " |")
    null = delta[delta.profile == "zero"]
    lines.extend(["", "分离取同一扰动下 0.45 m 目标轨迹减去 0.25 m 目标轨迹，理想后段分离为 20 cm。"
                  f"零手速对照在所有配对有效帧上的最大绝对分离为 {format_num(null.max_abs_m.max(), 100, 4)} cm。"
                  "图中实线为仍有观测的扰动均值，阴影为第 25–75 百分位。"
                  "[逐扰动分离](goal_separation.csv) · [逐秒有效样本数](curve_counts.csv)",
                  "", "![配对分离及中心漂移](separation_drift.png)", ""])
    for name in ("A", "B"):
        p = m["profiles"][name]
        separation = delta.loc[delta.profile == name, "late_m"].mean()
        drift = trials.loc[(trials.profile == name) & (trials.goal == .35), "late_signed_m"].mean()
        offset = -p["bias"] / p["kp"]
        lines.append(f"- **{name}** 的两个侧向目标相距 20 cm，后段球位分离 "
                     f"{format_num(separation, 100)} cm，中心目标的平均有符号偏移为 "
                     f"{format_num(drift, 100)} cm。在球静止、梁水平、手速为零的假设下，"
                     f"原式给出的球位偏移为 −b/kₚ = {100 * offset:+.2f} cm。")
    lines.extend(["", "上述静态计算用于解释偏移的方向和量级。B 的计算平衡点超出三个目标对应的梁上可行位置。"
                  "实际闭环还受到梁角、球速、端部接触和无人机扰动影响。",
                  "",
                  "## 参数敏感性与试采判断", ""])
    for name in ("A", "B"):
        near = profiles.loc[[n for n in profiles.index if n.startswith(name + "_near")]]
        good = near[near.profile_pass].index.tolist()
        rep = bool(profiles.loc[name, "profile_pass"])
        if rep and len(good) >= m["gates"]["min_neighbors"]:
            conclusion = "满足预定的局部试采条件，可围绕已通过的实测联合参数进行小规模试采。"
        elif rep:
            conclusion = "代表参数可用于这个工况，目前应将试采限制在已通过的联合参数附近。"
        elif good:
            conclusion = "代表参数未达标，已通过的近优组合值得换用独立扰动复验。"
        else:
            conclusion = "已检查组合均未达标，暂缓以这一参数区域生成定目标训练轨迹。"
        lines.append(f"- **{name}** 的代表通过 {profiles.loc[name, 'passes']}/12 条扰动，"
                     f"六套近优组合各自通过 {near.passes.min()}–{near.passes.max()}/12 条，"
                     f"达到门槛的组合共 {len(good)}/6 套。{conclusion}"
                     + (" 通过的组合为 " + "、".join(good) + "。" if good else ""))
    lines.extend(["", "| 近优参数端点 | 位置增益（s⁻¹） | 后段两目标分离（cm） | 中心后段漂移（cm） | 通过扰动 |",
                  "|---|---:|---:|---:|---:|"])
    for name in ("A_near1", "A_near2", "B_near1", "B_near2"):
        sep = delta.loc[delta.profile == name, "late_m"].mean()
        drift = trials.loc[(trials.profile == name) & (trials.goal == .35), "late_signed_m"].mean()
        lines.append(f"| {name} | {m['profiles'][name]['kp']:+.4f} | {format_num(sep, 100)} | "
                     f"{format_num(drift, 100)} | {profiles.loc[name, 'passes']}/12 |")
    lines.extend(["", "near1 和 near2 各取同人近优集合中位置增益最小和最大的原始行。"
                  "每行的延迟和其他增益也随之变化，因此表中差异反映联合参数的闭环表现。"])
    lines.extend(["", "图中每格对应同一条扰动下三个目标的联合结果。代表参数的门槛为 10/12 条扰动，"
                  "个人参数区域的门槛另要求至少 4/6 套近优组合达标。右侧横条给出同一配置在三个目标上等权的后段 MAE。"
                  "这六套按联合参数覆盖选取，比例只描述本轮抽查。"
                  "[组合参数与通过数](profiles.csv) · [分目标失败记录](paired_gates.csv)",
                  "", "![各参数组合与扰动的三目标通过情况](joint_gates.png)", "",
                  "## 操作行为与人端执行", "",
                  "| 操作者/来源 | 前 5 s 越阈时刻（s） | 截尾率 | 低速占比 | 换向次数 | 手速 RMS（cm/s） |",
                  "|---|---:|---:|---:|---:|---:|"])
    behavior_means = {}
    for name in ("A", "B"):
        for label, frame in (("仿真", trials[trials.profile == name]), ("实物", real[real.person == name])):
            mean = frame.groupby("goal")[list(SHAPE)].mean().mean()
            behavior_means[name, label] = mean
            lines.append(f"| {name} {label} | {mean.onset_s:.2f} | {mean.censored:.1%} | {mean.quiet:.1%} | "
                         f"{mean.reversals:.2f} | {100 * mean.hand_rms:.2f} |")
    if all(behavior_means[n, "仿真"].onset_s > behavior_means[n, "实物"].onset_s
           and behavior_means[n, "仿真"].reversals < behavior_means[n, "实物"].reversals for n in ("A", "B")):
        lines.extend(["", "两名代表在仿真中均比对应的真人更晚越过手速阈值，前 5 s 的动作换向也更少。"
                      "B 的真人和模拟都表现出较长的低速阶段，但模拟还压低了实际观测到的短时纠偏。"])
    lines.extend(["", "行为指标从第 6 帧初始化后对齐。两组实物是固定位置悬停，球的初始误差与本轮不同。"
                  "这些数值描述启动、停顿与动作幅值，不能单独证明真实环境的目标估计会改善。"
                  "[真人逐试验指标](real_behavior.csv) · [仿真逐轨迹指标](trials.csv)", "",
                  f"下图固定中心目标，取两名代表在三个目标上失败格数之和最多的扰动 {chosen_id}，并列取较小编号。"
                  f"A、B 的全程指令与实际手速 RMSE 分别平均为 "
                  f"{100 * trials.loc[trials.profile == 'A', 'servo_rmse_m_s'].mean():.4f} 和 "
                  f"{100 * trials.loc[trials.profile == 'B', 'servo_rmse_m_s'].mean():.4f} cm/s。",
                  "", "![中心目标的人端执行速度与梁角](hand_servo.png)", "",
                  f"使用归档 OU 分量重建无人机增量的最大绝对误差为 {m['hover_replay_max_error']:.2g} m/s。"
                  f"全部反馈配置按各自的闭环步前状态独立复算后，目标手速最大绝对误差为 "
                  f"{trials.replay_max_m_s.max():.3g} m/s。"
                  "[运行清单与输入指纹](../prepared/manifest.json) · [物理设置与资产指纹](../physics.json) · [设计与复现命令](../../../docs/human_model_closed_loop.md)"])
    validation = out.parent / "validation/pytest.xml"
    if validation.is_file():
        suites = ElementTree.parse(validation).getroot().iter("testsuite")
        counts = {k: 0 for k in ("tests", "failures", "errors", "skipped")}
        for suite in suites:
            for key in counts:
                counts[key] += int(suite.get(key, 0))
        lines.extend(["", f"兼容性、时序、数据分析和原离线实验回归共执行 {counts['tests']} 项，"
                      f"失败 {counts['failures']}，错误 {counts['errors']}，跳过 {counts['skipped']}。"
                      "[逐项测试记录](../validation/pytest.xml)"])
    (out / "report.md").write_text("\n".join(lines) + "\n")


def report(root: Path):
    m = read_manifest(root)
    smoke_checks(root, m)
    trials, balls, reps = read_cases(root, m)
    pairs, profiles = whole_disturbance_gates(trials, m)
    delta, contrasts, real = separations(balls, m), paired_comparisons(trials, m), real_shapes()
    fails = trials[trials.profile.isin(("A", "B"))].groupby("ou_id").goal_pass.sum()
    chosen_id = int(fails.idxmin())
    by_goal = trials.groupby(["profile", "goal"]).agg(
        n=("ou_id", "count"), completed=("complete", "sum"), goal_passes=("goal_pass", "sum"),
        n_early=("early_mae_m", "count"), n_late=("late_mae_m", "count"), early_mae_m=("early_mae_m", "mean"),
        late_mae_m=("late_mae_m", "mean"), late_signed_m=("late_signed_m", "mean"),
        improvement_m=("late_improvement_m", "mean"), max_error_m=("max_abs_error_m", "max"),
    ).reset_index()
    counts = [dict(profile=n, goal=g, second=s, n=int(np.isfinite(p[s * 60 - 1]).sum()))
              for (n, g), p in balls.items() for s in range(1, 31)]
    target = root / "analysis"
    if target.exists():
        checks = json.loads((target / "complete.json").read_text())
        if (checks["signature"] != m["signature"] or
                not all(sha256(target / k) == v for k, v in checks["files"].items())):
            raise ValueError("Published report signature mismatch")
        return target
    with publish_directory(target) as out:
        params = pd.DataFrame.from_dict(m["profiles"], orient="index").rename_axis("profile").reset_index()
        for filename, frame in (("trials", trials), ("early_terminations", trials[~trials.complete]),
                                ("by_goal", by_goal), ("paired_gates", pairs), ("goal_separation", delta),
                                ("profiles", profiles.merge(params, on="profile")), ("paired_comparisons", contrasts),
                                ("curve_counts", pd.DataFrame(counts)), ("real_behavior", real)):
            frame.to_csv(out / (filename + ".csv"), index=False)
        figures(out, m, balls, reps, pairs, by_goal, chosen_id)
        write_report(out, m, trials, profiles, delta, contrasts, real, chosen_id)
        dump_json(out / "complete.json", dict(signature=m["signature"], n=len(trials),
                                             files={p.name: sha256(p) for p in out.iterdir()}))
    print(profiles.to_string(index=False))
    return target
