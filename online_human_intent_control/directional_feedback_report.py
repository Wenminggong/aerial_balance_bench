"""Figures and Chinese report for the archived directional-feedback analysis."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .directional_feedback import AnalysisConfig, DISTANCE_LABELS, METHODS, STRENGTHS, TIME_LABELS, finite_mean

METHOD_NAMES = {"bayes_continuous": "Bayesian / wait", "window_average": "Average / wait"}
METHOD_ZH = {"bayes_continuous": "贝叶斯＋等待", "window_average": "平均位置＋等待"}
STATUS_ZH = {
    "favorable_two_sided": "有利的双侧方向证据",
    "insufficient_side_coverage": "证据不足：单侧回答回合不足",
    "not_above_chance_on_both_sides": "双侧尚未均高于随机水平",
    "contrary_to_direction_assumption": "至少一侧与可靠方向假设不符",
}


def pct(value: float) -> str:
    return f"{value * 100:.1f}%" if np.isfinite(value) else "—"


def number(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}" if np.isfinite(value) else "—"


def table(headers: list[str], rows: list[list[Any]]) -> str:
    clean = lambda x: str(x).replace("|", r"\|")
    return "\n".join(["| " + " | ".join(map(clean, headers)) + " |",
                      "| " + " | ".join("---" for _ in headers) + " |"]
                     + ["| " + " | ".join(map(clean, row)) + " |" for row in rows])


def _panels(plt, title: str):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    fig.suptitle(title)
    for i, method in enumerate(METHODS):
        for j, strength in enumerate(STRENGTHS):
            axes[i, j].set_title(f"{METHOD_NAMES[method]} / {strength}")
    return fig, axes


def _line(ax, x, rows, key, label, color, ci=True):
    ax.plot(x, [row[key] * 100 for row in rows], marker="o", markersize=3, label=label, color=color)
    if ci and rows and key + "_ci_low" in rows[0]:
        low = np.asarray([row[key + "_ci_low"] for row in rows]) * 100
        high = np.asarray([row[key + "_ci_high"] for row in rows]) * 100
        ax.fill_between(x, low, high, color=color, alpha=0.12)


def make_figures(output: Path, suite: Path, tables: dict, cfg: AnalysisConfig) -> list[dict]:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    directory = output / "figures"
    directory.mkdir()
    def save(fig, name):
        fig.savefig(directory / (name + ".png"), dpi=170)
        fig.savefig(directory / (name + ".pdf"))
        plt.close(fig)

    for kind in ("distance_reliability", "distance_availability", "time_evolution", "query_latency"):
        fig, axes = _panels(plt, kind.replace("_", " ").title())
        for i, method in enumerate(METHODS):
            for j, strength in enumerate(STRENGTHS):
                ax = axes[i, j]
                match = lambda r: r["method"] == method and r["strength"] == strength
                if kind.startswith("distance"):
                    rows = [r for r in tables["window_summary"] if match(r) and r["axis"] == "reference"
                            and r["time_bin"] == -1 and r["distance_bin"] >= 0 and r["side"] == 0]
                    x = np.arange(len(rows))
                    if kind == "distance_reliability":
                        for side, label, color in ((-1, "q < goal", "#1f77b4"), (1, "q > goal", "#d95f02")):
                            side_rows = [r for r in tables["window_summary"] if match(r) and r["axis"] == "reference"
                                         and r["time_bin"] == -1 and r["distance_bin"] >= 0 and r["side"] == side]
                            _line(ax, x, side_rows, "accuracy", label, color)
                        _line(ax, x, rows, "balanced_accuracy", "Both sides, equal weight", "#333333")
                        ax.axhline(50, color="gray", linestyle=":", linewidth=1)
                    else:
                        _line(ax, x, rows, "stable_coverage", "Stable / complete windows", "#7570b3")
                        _line(ax, x, rows, "response_rate", "Answer / stable windows", "#1b9e77")
                        qs = [r for r in tables["query_summary"] if match(r) and r["side"] == 0 and r["distance_bin"] >= 0]
                        _line(ax, x, qs, "query_coverage", "Ever answered / episodes", "#d95f02", ci=False)
                    ax.set_xticks(x)
                    ax.set_xticklabels(DISTANCE_LABELS, rotation=30, ha="right")
                    ax.set_xlabel("|Frozen reference - true goal| (cm)")
                elif kind == "time_evolution":
                    rows = [r for r in tables["window_summary"] if match(r) and r["axis"] == "reference"
                            and r["distance_bin"] == -1 and r["time_bin"] >= 0 and r["side"] == 0]
                    x = np.arange(len(rows))
                    _line(ax, x, rows, "accuracy", "Accuracy given stable answer", "#2166ac")
                    _line(ax, x, rows, "response_rate", "Answer / stable windows", "#1b9e77")
                    _line(ax, x, rows, "stable_coverage", "Stable / complete windows", "#7570b3")
                    ax.set_xticks(x)
                    ax.set_xticklabels(TIME_LABELS)
                    ax.set_xlabel(f"Window end after activation (s); W={cfg.window_s:g} s")
                else:
                    rows = [r for r in tables["latency_summary"] if match(r)]
                    x = [r["elapsed_s"] for r in rows]
                    _line(ax, x, rows, "answer_coverage", "First answer by deadline / all episodes", "#1b9e77", ci=False)
                    _line(ax, x, rows, "accuracy", "First-answer accuracy by deadline", "#2166ac")
                    ax.set_xlabel("Deadline after activation (s)")
                ax.set_ylim(-3, 103)
                ax.set_ylabel("Percent")
                ax.grid(alpha=0.2)
                if i == 0 and j == 0:
                    ax.legend(fontsize=7, loc="lower right")
        save(fig, kind)

    fig, axes = _panels(plt, "First-query accuracy versus latency: predefined sensitivity settings")
    for i, method in enumerate(METHODS):
        for j, strength in enumerate(STRENGTHS):
            ax = axes[i, j]
            rows = [r for r in tables["sensitivity_summary"] if r["method"] == method
                    and r["strength"] == strength and r["distance_bin"] == -1]
            base = next(r for r in rows if r["scenario"] == "primary")
            for prefix, label, color, marker in (
                ("window_", "Window length", "#2166ac", "o"),
                ("response_", "Response threshold", "#d95f02", "s"),
                ("stability_", "Stability scale", "#1b9e77", "^"),
            ):
                family = sorted([base] + [r for r in rows if r["scenario"].startswith(prefix)],
                                key=lambda r: r["delay_p50_s"])
                ax.plot([r["delay_p50_s"] for r in family], [100*r["first_query_accuracy"] for r in family],
                        color=color, marker=marker, label=label, alpha=.8)
                for r in family:
                    if prefix == "window_" and r["scenario"] != "primary":
                        ax.annotate(f'W={r["window_s"]:g}s\ncov={100*r["query_coverage"]:.0f}%',
                                    (r["delay_p50_s"], 100*r["first_query_accuracy"]),
                                    xytext=(3, -22), textcoords="offset points", fontsize=6)
            ax.scatter([base["delay_p50_s"]], [100*base["first_query_accuracy"]], s=100, marker="*", color="black", label="Primary", zorder=5)
            ax.set_xlabel("Median time to first answer after activation (s)")
            ax.set_ylabel("First-answer accuracy (%)")
            ax.set_ylim(40, 103)
            ax.grid(alpha=.2)
            if i == 0 and j == 0:
                ax.legend(fontsize=7)
    save(fig, "sensitivity_tradeoff")

    fig, ax = plt.subplots(figsize=(12, 6), constrained_layout=True)
    order = [(m, s) for m in METHODS for s in STRENGTHS]
    status_number = {"insufficient_side_coverage": 0, "not_above_chance_on_both_sides": 1,
                     "contrary_to_direction_assumption": 2, "favorable_two_sided": 3}
    colors = ["#eeeeee", "#fee08b", "#f46d43", "#91cf60"]
    matrix = np.zeros((len(order), len(DISTANCE_LABELS)))
    for i, (method, strength) in enumerate(order):
        rows = [r for r in tables["direction_evidence"] if r["method"] == method and r["strength"] == strength and r["distance_bin"] >= 0]
        for j, row in enumerate(rows):
            matrix[i, j] = status_number[row["status"]]
            ax.text(j, i, f'{row["below_answers"]} / {row["above_answers"]}\n{pct(row["balanced_accuracy"])}',
                    ha="center", va="center", fontsize=9)
    ax.imshow(matrix, cmap=ListedColormap(colors), vmin=-0.5, vmax=3.5, aspect="auto")
    ax.set_xticks(np.arange(len(DISTANCE_LABELS)))
    ax.set_xticklabels(DISTANCE_LABELS)
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels([f"{METHOD_NAMES[m]} / {s}" for m, s in order])
    ax.set_xlabel("|Frozen reference - true goal| (cm)")
    ax.set_title(f"First executable query: counts below / above; balanced accuracy\nSupport requires >= {cfg.minimum_answered_episodes_per_side} answers per side and both Wilson lower bounds > 50%")
    ax.legend(handles=[Patch(facecolor=c, label=l) for c, l in zip(colors, (
        "Insufficient side coverage", "Not above chance on both sides", "Contrary on a side", "Favorable two-sided evidence"))],
        loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8)
    save(fig, "first_query_evidence")

    fig, axes = _panels(plt, "Adjacent valid feedback and consecutive wrong answers")
    for i, method in enumerate(METHODS):
        for j, strength in enumerate(STRENGTHS):
            rows = [r for r in tables["episode_correlations"] if r["method"] == method and r["strength"] == strength]
            ax = axes[i, j]
            ax.hist([r["longest_wrong_run_s"] for r in rows], bins=np.arange(0, 16, cfg.window_s),
                    color="#4c78a8", edgecolor="white")
            agreement = finite_mean(np.array([r["same_sign_fraction"] for r in rows]))
            ax.text(0.98, 0.94, f"Adjacent sign agreement: {pct(agreement)}\nEpisode-weighted; valid adjacent pairs only",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8)
            ax.set_xlabel("Longest consecutive stable wrong-answer run (s)")
            ax.set_ylabel("Episodes")
    save(fig, "feedback_persistence")

    cases = []
    for method, strength in order:
        rows = [r for r in tables["windows"] if r["method"] == method and r["strength"] == strength]
        chosen = []
        for category in ("correct", "wrong", "silent"):
            def eligible(row):
                return (row["stable"] and not row["response"]) if category == "silent" else (
                    row["answered"] and row["reference_correct"] == (1 if category == "correct" else 0))
            candidates = [r for r in rows if eligible(r)]
            selected = min(candidates, key=lambda r: (r["env_id"], r["window_index"])) if candidates else None
            chosen.append((category, selected))
            if selected:
                cases.append({k: selected[k] for k in (
                    "method", "strength", "env_id", "episode_id", "window_index", "start_s", "end_s",
                    "reference_error_m", "human_velocity_mean_m_s", "reference_correct")}
                    | {"category": category, "selection": "lowest env_id, then earliest window; no manual selection"})
        path = suite / "runs" / f"{method}__wait_then_hold__{strength}"
        with np.load(path / "rollout.npz", allow_pickle=False) as archive:
            needed = ("episode_id", "policy_time_s", "policy_control_active", "policy_robot_target",
                      "step_pb", "step_pg", "step_human_vel_z", "step_human_pos_z",
                      "step_human_pos_ref_z", "step_human_pid_target_vel_z", "step_human_pos_feedback_vel_z")
            data = {key: archive[key] for key in needed}
        dt = next(r["dt_s"] for r in tables["cohort_audit"] if r["method"] == method and r["strength"] == strength)
        fig, axes = plt.subplots(3, 3, figsize=(16, 10), constrained_layout=True)
        fig.suptitle(f"Deterministic cases: {METHOD_NAMES[method]} / {strength}")
        for j, (category, row) in enumerate(chosen):
            if row is None:
                for ax in axes[:, j]:
                    ax.text(0.5, 0.5, f"No {category} case", ha="center", transform=ax.transAxes)
                    ax.set_axis_off()
                continue
            env = row["env_id"]
            selected = data["episode_id"][:, env] == 0
            t = data["policy_time_s"][selected, env].astype(float) + dt
            value = lambda key: data[key][selected, env]
            active = value("policy_control_active")
            activation = next(q["activation_time_s"] for q in tables["episode_queries"]
                              if q["method"] == method and q["strength"] == strength and q["env_id"] == env)
            axes[0, j].plot(t, value("step_pb") * 100, label="Ball", color="#2166ac")
            axes[0, j].plot(t, value("step_pg") * 100, "--", label="True goal", color="#333333")
            axes[0, j].plot(t, np.where(active, value("policy_robot_target") * 100, np.nan), label="Frozen reference", color="#d95f02")
            axes[0, j].set_title(f"{category}; env={env}; selected [{row['start_s']:g}, {row['end_s']:g}] s")
            axes[0, j].set_ylabel("Ball coordinate (cm)")
            axes[1, j].plot(t, value("step_human_vel_z") * 100, label="Measured human velocity", color="#2166ac")
            axes[1, j].axhspan(-cfg.response_threshold_m_s * 100, cfg.response_threshold_m_s * 100, color="gray", alpha=0.15)
            axes[1, j].set_ylabel("Human velocity (cm/s)")
            twin = axes[1, j].twinx()
            twin.plot(t, (value("step_human_pos_z") - value("step_human_pos_ref_z")) * 100, ":", color="#d95f02")
            twin.set_ylabel("Human offset (cm)", color="#d95f02")
            axes[2, j].plot(t, value("step_human_pid_target_vel_z"), label="PID term", color="#1b9e77")
            axes[2, j].plot(t, -value("step_human_pos_feedback_vel_z"), label="Negative recenter term", color="#d95f02")
            axes[2, j].set_ylabel("Internal components (m/s)")
            for ax in axes[:, j]:
                ax.axvspan(row["start_s"], row["end_s"], color="#ffd92f", alpha=0.3)
                ax.axvline(activation, color="black", linestyle=":", linewidth=1)
                ax.set_xlim(max(0, activation - 2), t[-1])
                ax.grid(alpha=0.2)
                ax.legend(fontsize=7, loc="best")
            axes[2, j].set_xlabel("Episode time (s)")
        save(fig, f"cases_{method}_{strength}")
    return cases


def write_report(output: Path, suite: Path, tables: dict, cfg: AnalysisConfig) -> None:
    evidence = tables["direction_evidence"]
    supported = [r for r in evidence if r["distance_bin"] >= 0 and r["status"] == "favorable_two_sided"]
    small = [r for r in supported if r["distance_bin"] <= 2]
    tiny = [r for r in supported if r["distance_bin"] <= 1]
    exploratory_tiny = [r for r in tables["sensitivity_evidence"] if r["scenario"] not in ("primary", "full_horizon_only")
                        and r["distance_bin"] in (0, 1) and r["status"] == "favorable_two_sided"]
    total = sum(r["formal_episodes"] for r in tables["cohort_audit"])
    full = sum(r["full_horizon_episodes"] for r in tables["cohort_audit"])
    overall_queries = [r for r in tables["query_summary"] if r["distance_bin"] == -1 and r["side"] == 0]
    overall_windows = [r for r in tables["window_summary"] if r["axis"] == "reference" and r["distance_bin"] == -1
                       and r["time_bin"] == -1 and r["side"] == 0]
    declining = []
    for method in METHODS:
        for strength in STRENGTHS:
            rows = [r for r in tables["window_summary"] if r["method"] == method and r["strength"] == strength
                    and r["axis"] == "reference" and r["distance_bin"] == -1 and r["side"] == 0]
            early = next(r for r in rows if r["time_bin"] == 2)
            late = next(r for r in rows if r["time_bin"] == 4)
            if early["accuracy"] > late["accuracy"] and early["response_rate"] > late["response_rate"]:
                declining.append(f"{METHOD_ZH[method]} / {strength}")
    lines = [
        "# 等待组中人的方向性修正：离线分析", "",
        f"使用两个等待组、三档人模型的 {total:,} 个正式首回合，其中 {full:,} 个完整达到时限，"
        f"{total-full} 个未完整达到时限。只读分析已有仿真日志，没有运行新仿真、训练反馈概率模型或修改输入。",
        "", "## 1. 核心结论", "",
        f"按预设的首次可执行查询判据，共有 **{len(supported)} 个“方法×人模型×距离区间”**满足"
        f"“两侧各至少 {cfg.minimum_answered_episodes_per_side} 个回答回合，且两侧 Wilson 95% 下限均大于 50%”。"
        f"其中 1 cm 以内有 {len(small)} 个，5 mm 以内有 {len(tiny)} 个。",
        "",
        ("**这些数据支持下一步开展带噪声、允许无回答的概率二分仿真验证，但不支持把瞬时方向当作可靠的硬二分判据。**"
         if supported else "**当前主设置尚未提供满足预设门槛的距离分层证据；应先改善查询条件。**"),
        "",
        f"预设敏感性分析另有 {len(exploratory_tiny)} 个非主设置的细距离分层达到门槛，"
        "说明反馈积累时长与强度门槛值得继续研究。这些结果不是独立留出验证，不能据此宣称已解决毫米级定位。",
        "",
        "这一数量是满足门槛的分层数量，不是独立研究次数，也不是实际二分定位的成功率。"
        "高正确率必须与明确回答率、两侧样本量及等待时间一起解释。",
        "",
        table(["方法", "人模型", "首次查询回答/正式回合", "首次查询正确率 [Wilson 95%]", "查询延迟中位数 / P90 (s)"],
              [[METHOD_ZH[r["method"]], r["strength"], f'{r["answered_episodes"]}/{r["formal_episodes"]}',
                f'{pct(r["accuracy"])} [{pct(r["accuracy_ci_low"])}, {pct(r["accuracy_ci_high"])}]',
                f'{number(r["delay_p50_s"])} / {number(r["delay_p90_s"])}'] for r in overall_queries]),
        "",
        "延迟从控制激活起计，包含稳定和反馈积累时间。没有回答的回合不计入延迟分位数，"
        "但保留在覆盖率分母中。首次回答的选取不读取目标，也不挑选回答正确的时刻。",
        "", "## 2. 数据审计与统计口径", "",
        f"来源：{suite}。每组独立统计，相同 seed 不代表方法之间可以严格配对。",
        "",
        table(["方法", "人模型", "正式 / 完整 / 提前终止回合", "激活回合", "有稳定窗口回合", "有回答回合", "完整 / 稳定 / 回答窗口"],
              [[METHOD_ZH[r["method"]], r["strength"], f'{r["formal_episodes"]} / {r["full_horizon_episodes"]} / {r["terminated_episodes"]}',
                r["activated_episodes"], r["episodes_with_stable_window"], r["episodes_with_answer"],
                f'{r["complete_windows"]} / {r["stable_windows"]} / {r["answered_windows"]}'] for r in tables["cohort_audit"]]),
        "",
        "- 只分析 episode_id=0 的有效前缀；自动 reset 后的轨迹、缺帧窗口和不足一个窗口的尾部另行计数。",
        "- 冻结参考使用 policy_robot_target；持续更新的意图估计不参与本分析。",
        "- policy_time_s 是动作时刻，step_* 的状态时间为 policy_time_s + dt。"
        "整数帧索引构造 (起点, 终点] 窗口，避免浮点边界多计一帧。",
        "- 距离分箱左闭右开；0–0.25 cm 包含零距离，但零距离没有左右标签。时间分箱按窗口结束时间归属，右端闭合。",
        "- 按距离分层的回合分母包含已激活、具有冻结参考的回合；总体查询覆盖率的分母是所有正式回合。"
        "时间统计只用当时可观察的前缀，另列 observed_to_deadline_episodes，不对早停后的时间补齐。",
        "", "### 稳定条件与方向信号", "",
        f"主窗口 {cfg.window_s:g} s；窗口内最大跟踪偏差 ≤ {cfg.tracking_limit_m*1000:g} mm，位置极差 ≤ "
        f"{cfg.position_range_limit_m*1000:g} mm，球速 ≤ {cfg.speed_limit_m_s:g} m/s，梁角 ≤ "
        f"{cfg.angle_limit_deg:g}°，角速度 ≤ {cfg.angular_speed_limit_rad_s:g} rad/s。"
        f"实测人端速度均值绝对值 > {cfg.response_threshold_m_s:g} m/s 才视为明确回答。",
        "",
        "正向人端竖直运动对应球向较小坐标修正，主正确性为 **(q−g) × mean(h) > 0**；"
        "辅助正确性为 **(mean(p)−g) × mean(h) > 0**。稳定与回答门槛不读取 g。"
        "无明确回答不等于位于目标，也不自动记作方向错误。",
        "", "### 分母与不确定性", "",
        "- 稳定覆盖率 = 稳定窗口 / 完整控制窗口；明确回答率 = 稳定且有回答窗口 / 稳定窗口。",
        "- 回答正确率 = 正确窗口 / 有明确方向标签的稳定回答窗口；正确产出率 = 正确窗口 / 完整控制窗口。",
        "- 主窗口统计先在回合内部计算比率，再对有定义的回合等权平均；raw_* 列另给窗口直接汇总值。"
        "正确率不包括该单元内无回答的回合，它们仍影响覆盖率。",
        f"- 多窗口区间使用 {cfg.bootstrap_samples:,} 次整回合 bootstrap，seed={cfg.seed}；"
        "同一回合的左右侧记录保持共同重采样。区间均为逐项区间，未作多重比较校正。",
        "- 两侧等权正确率是两侧回合均值的平均；缺少任一侧为 NaN。首次查询每回合最多一个样本，使用 Wilson 区间。",
        "- 全对或全错的 bootstrap 可能退化为点区间，已用 accuracy_bootstrap_degenerate 标记。"
        "这不表示没有不确定性；证据判定使用首次查询的 Wilson 区间。",
        "", "## 3. 距离、目标侧别与可用性", "",
        table(["方法", "人模型", "稳定覆盖率", "稳定后明确回答率", "回答正确率", "两侧等权正确率", "完整窗口正确产出率"],
              [[METHOD_ZH[r["method"]], r["strength"], pct(r["stable_coverage"]), pct(r["response_rate"]),
                pct(r["accuracy"]), pct(r["balanced_accuracy"]), pct(r["correct_yield"])] for r in overall_windows]),
        "",
        "下面只使用首次可执行查询判定；“证据不足”不等于“方向性不存在”。"
        "全部距离×时间×左右侧窗口统计及实际球位置辅助判据保存在 window_summary.csv。",
        "",
        "两个等待组覆盖的距离分布不同：平均位置组在 middle、strong 下更集中于近目标区域。"
        "因此不能用总体回答正确率直接给两个估计器排序；按距离、侧别比较才更接近本轮问题。",
        "",
    ]
    for method in METHODS:
        lines += [f"### {METHOD_ZH[method]}", "",
                  table(["人模型", "|q−g| (cm)", "下侧 / 上侧回答数", "下侧正确率 [95%]", "上侧正确率 [95%]", "回答覆盖率", "判定"],
                        [[r["strength"], r["distance_cm"], f'{r["below_answers"]} / {r["above_answers"]}',
                          f'{pct(r["below_accuracy"])} [{pct(r["below_ci_low"])}, {pct(r["below_ci_high"])}]',
                          f'{pct(r["above_accuracy"])} [{pct(r["above_ci_low"])}, {pct(r["above_ci_high"])}]',
                          pct(r["query_coverage"]), STATUS_ZH[r["status"]]]
                         for r in evidence if r["method"] == method and r["distance_bin"] >= 0]), ""]
    lines += [
        "![距离分层方向正确率](figures/distance_reliability.png)", "",
        "![距离分层可用性](figures/distance_availability.png)", "",
        "![首次查询双侧证据](figures/first_query_evidence.png)", "",
        "### 1 cm 与 5 mm 以内", "",
        ("1 cm 以内达到门槛的分层：" + "；".join(
            f'{METHOD_ZH[r["method"]]} / {r["strength"]} / {r["distance_cm"]} cm' for r in small)
         if small else "1 cm 以内没有分层达到预设双侧门槛，不能把远处的正确率直接外推到这里。"),
        "",
        ("5 mm 以内主设置存在达到门槛的分层，仍须对照跟踪尺度和实际球位置判据。"
         if tiny else "5 mm 以内主设置没有分层达到预设门槛。这并不只是样本稀少：平均位置组的 middle、strong "
         "在该范围已有较多双侧回合，但首次短窗口回答仍未满足双侧下限要求。"),
        "",
        "以下列出所有在 5 mm 以内达标的非主设置（探索性敏感性结果），不据此替换主设置的结论：",
        "",
        table(["设置", "方法", "人模型", "|q−g| (cm)", "下侧 / 上侧回答数", "两侧等权正确率", "回答覆盖率", "延迟中位数 (s)"],
              [[r["scenario"], METHOD_ZH[r["method"]], r["strength"], r["distance_cm"],
                f'{r["below_answers"]} / {r["above_answers"]}', pct(r["balanced_accuracy"]),
                pct(r["query_coverage"]), number(r["delay_p50_s"])] for r in exploratory_tiny]),
        "",
        "主门槛允许 5 mm 跟踪偏差，与最小距离分箱同量级。球跨目标或参考侧别与实际球侧别不一致时，"
        "针对 q 的回答可能受影响。须对照实际位置判据与 2.5 mm 稳定门槛的敏感性结果；"
        "精细分箱本身不等于实现了同尺度的定位精度。",
        "",
        "label_comparison.csv 在同一批按冻结参考距离选出的窗口上并列计算两种正确率，"
        "并列出回答时的侧别不一致和球跨目标数量；它避免把重新按实际距离分组后的样本变化误认为判据改进。",
        "", "## 4. 保持时间、首次查询与反馈持续性", "",
        table(["方法", "人模型", "激活后窗口终点 (s)", "稳定覆盖率", "明确回答率", "回答正确率", "回答回合数"],
              [[METHOD_ZH[r["method"]], r["strength"], r["elapsed_s"], pct(r["stable_coverage"]),
                pct(r["response_rate"]), pct(r["accuracy"]), r["answered_episodes"]]
               for r in tables["window_summary"] if r["axis"] == "reference" and r["distance_bin"] == -1 and r["time_bin"] >= 0 and r["side"] == 0]),
        "",
        "这里各时间段使用同样长的窗口。可观察回合与距离构成也会随时间变化；"
        "同距离的时间分层见 window_summary.csv，跨回合趋势不能直接视为个体内因果效应。",
        "",
        ("以下组的 2–5 s 回答正确率与明确回答率均高于 10–15 s：" + "；".join(declining) + "。"
         "数据不支持“等待越久越可靠”的统一规律，应同时考虑状态、反馈时长与强度。"
         if declining else "时间分层结果需同时结合稳定覆盖率与回答率解释，不能只比较有回答时的正确率。"),
        "",
        "![固定窗口下的时间变化](figures/time_evolution.png)", "",
        "![首次查询覆盖率及正确率](figures/query_latency.png)", "",
    ]
    correlation_rows = []
    for method in METHODS:
        for strength in STRENGTHS:
            rs = [r for r in tables["episode_correlations"] if r["method"] == method and r["strength"] == strength]
            duration = [r["longest_wrong_run_s"] for r in rs]
            correlation_rows.append([
                METHOD_ZH[method], strength, sum(r["adjacent_answer_pairs"] > 0 for r in rs),
                pct(finite_mean(np.array([r["same_sign_fraction"] for r in rs]))),
                " / ".join(number(float(np.percentile(duration, p))) for p in (50, 90)),
            ])
    lines += [
        table(["方法", "人模型", "有相邻回答对的回合", "相邻方向一致率", "最大连续误向时长中位数 / P90 (s)"], correlation_rows),
        "",
        "相邻方向一致可能来自稳定正确反馈，也可能来自持续偏向，本身不能量化新增信息。"
        "CSV 同时保存方向／错误 lag-1 相关系数及有效配对数；常量序列相关系数记 NaN。"
        "连续窗口不能直接当作独立 Bernoulli 回答连乘似然。",
        "",
        "![反馈持续性](figures/feedback_persistence.png)", "",
        "## 5. 误向、静默与机制诊断", "",
        table(["方法", "人模型", "类别", "回合数", "|实测均速| (mm/s)", "|人端偏移| (cm)",
               "|PID| / |回中项| (m/s)", "球跨目标比例", "fallback 比例"],
              [[METHOD_ZH[r["method"]], r["strength"], r["category"], r["episodes"],
                number(r["abs_human_velocity_m_s"] * 1000), number(r["abs_human_offset_m"] * 100),
                f'{number(r["abs_pid_m_s"],3)} / {number(r["abs_recenter_m_s"],3)}',
                pct(r["goal_crossing_fraction"]), pct(r["fallback_fraction"])] for r in tables["mechanism_summary"]]),
        "",
        "比例和幅度先在回合内汇总再等权平均。人端高度偏移包含历史积累；内部 PID 和回中项只作解释，"
        "不能替代实测信号并宣称得到可部署判断器。这里研究的是仿真人模型，不能直接证明真人同样可靠。",
        "",
        "诊断应检查：误向是否出现在稳定且球未跨目标的窗口；PID 与相减的回中项是否幅值接近；"
        "实测净反馈是否远小于内部控制分量。下面用贝叶斯组的错误窗口量化这些关联，不能据此单独识别因果贡献。",
        "",
        table(["人模型", "错误窗口", "球跨目标比例", "PID 与实测反馈反向比例", "|PID| / |回中项| / |实测均速| (m/s)"],
              [[r["strength"], r["windows"], pct(r["goal_crossing_fraction"]),
                pct(r["pid_opposes_net_feedback_fraction"]),
                " / ".join(number(r[k], 4) for k in ("abs_pid_m_s", "abs_recenter_m_s", "abs_human_velocity_m_s"))]
               for r in tables["mechanism_summary"] if r["method"] == "bayes_continuous" and r["category"] == "stable_wrong"]),
        "",
        "典型轨迹按类别选择最小 env_id，再取该回合最早符合条件的窗口，没有手工挑选。"
        "缺少类别时保留空面板。阴影为被选窗口，竖线为控制激活；回中项以相减的符号绘制。",
        "",
    ]
    for method in METHODS:
        for strength in STRENGTHS:
            lines += [f'![{METHOD_ZH[method]} {strength} 典型轨迹](figures/cases_{method}_{strength}.png)', ""]
    lines += [
        "## 6. 预设敏感性分析", "",
        "一次仅改变窗口长度、回答阈值或稳定门槛，另有仅完整首回合分析。"
        "所有设置均保留，不按观察到的准确率挑选最佳参数；每项的按距离汇总和首次查询均可追溯。",
        "",
        "长窗口的收益同时包含更多时间平均、更严格的持续稳定要求和更晚的查询时刻，"
        f"不能全部归因于平均操作。固定 {cfg.window_s:g} s 的时间分层用于单独观察保持时间变化。",
        "",
        table(["方法", "人模型", "设置", "稳定覆盖率", "明确回答率", "窗口回答正确率", "首次查询正确率", "回合回答覆盖率", "延迟中位数 (s)"],
              [[METHOD_ZH[r["method"]], r["strength"], r["scenario"], pct(r["stable_coverage"]),
                pct(r["response_rate"]), pct(r["accuracy"]), pct(r["first_query_accuracy"]),
                pct(r["query_coverage"]), number(r["delay_p50_s"])]
               for r in tables["sensitivity_summary"] if r["distance_bin"] == -1]),
        "",
        "![准确率、等待时间与覆盖率的取舍](figures/sensitivity_tradeoff.png)",
        "",
        "1–2 s 窗口可作为后续仿真的候选设置，与主设置同时保留作比较；5 s 窗口提供较长时间平均，"
        "但也可能明显增加等待和无回答比例。这是当前敏感性结果提供的设计线索，尚不是独立验证过的最优参数。",
        "", "## 7. 对下一步概率二分的建议与边界", "",
        "1. 将有双侧证据的距离、人模型和时间条件作为下一阶段的候选工作区间；"
        "没有覆盖的区域保留未知，不把总体准确率当成位置无关的回答概率。",
        "距离分层只用于离线评价；未来机器人不能使用真实目标距离选择参数，应依据可观测状态、反馈强度和自身后验不确定度决策。",
        "2. 以可观测稳定条件触发查询，同时设置无回答分支。若晚期正确率较高但回答率下降，"
        "须权衡时间与信息，不应只延长等待。",
        "3. 近目标优先检查实际跟踪误差和跨目标窗口。分箱细于跟踪尺度时，"
        "应保留不确定区间或停止缩小；静默不表示达到目标。",
        "4. 固定参考下的连续回答有共同历史，不应直接累计为独立证据。"
        "本轮不拟合似然，也不从这些观察数据推断最优查询策略。",
        "5. 每回合通常只有一个冻结参考，该参考由此前的人机运动估计得到，并非随机施加。"
        "两侧证据主要来自不同回合，不能证明同一人在连续二分查询中可靠换向，"
        "也不能消除参考选择与历史状态的混杂。",
        "",
        "**本轮回答的是“已有闭环条件下，方向反馈在哪里、何时可用”，"
        "不直接验证主动二分收敛性、真人泛化能力或最终定位精度。**",
        "", "## 8. 文件与复现", "",
        "- analysis_config.yaml、source_manifest.json：参数、输入及代码哈希、版本、命令和输入未变验证。",
        "- cohort_audit.csv：回合、窗口及异常计数；windows.csv.gz：主设置窗口；episode_queries.csv：每回合首次查询或无回答原因。",
        "- window_summary.csv：两种距离轴 × 距离 × 时间 × 侧别，含回合 bootstrap 区间及原始计数。",
        "- label_comparison.csv：同一批窗口的参考/实际位置正确率对照；validation.json：统计计数、因果查询和分母一致性核查。",
        "- query_summary.csv、direction_evidence.csv、latency_summary.csv：首次查询 Wilson 区间、双侧判断及截止时间覆盖。",
        "- mechanism_summary.csv、episode_correlations.csv、case_selection.csv：机制、连续性与确定性案例选择。",
        "- sensitivity_summary.csv、sensitivity_queries.csv、sensitivity_evidence.csv：全部预设敏感性结果。",
        "- figures/：PNG 和 PDF；无数据不补成零，区间是逐项区间。",
        "",
        "从仓库根目录运行以下命令；目录非空时拒绝覆盖，复现请使用新的输出目录。",
        "",
        "~~~bash",
        "python3 scripts/analyze_human_directional_feedback.py \\",
        f"  --suite {suite} \\",
        "  --output online_human_intent_control/results/directional_feedback_wait_001_reproduction \\",
        "  --config online_human_intent_control/results/directional_feedback_wait_001/analysis_config.yaml",
        "~~~", "",
    ]
    (output / "report_zh.md").write_text("\n".join(lines), encoding="utf-8")
