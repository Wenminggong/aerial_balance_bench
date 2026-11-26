"""Compare archived first-episode cohorts without loading Isaac or large rollouts."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import yaml

from .reporting import save_yaml, write_csv

GROUPS = ("weak", "middle", "strong")
COMBINATIONS = (("window_average", "wait_then_hold"), ("window_average", "follow"),
                ("bayes_continuous", "wait_then_hold"), ("bayes_continuous", "follow"))
LABELS = ("Average / wait {wait:g} s", "Average / follow", "Bayesian / wait {wait:g} s", "Bayesian / follow")
COLORS = ("#2171b5", "#6baed6", "#d94801", "#fd8d3c")
METRICS = ("ball_full_mae", "ball_full_rmse", "ball_last5_mae", "ball_last5_rmse",
           "ball_after_activation_mae", "intent_full_mae", "intent_last5_mae",
           "frozen_target_abs_error", "reference_total_variation", "action_rms", "command_rms",
           "nmpc_failure_rate")


def read_csv(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def mean_interval(values, rng):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return float("nan"), float("nan"), float("nan"), 0
    means = values[rng.integers(0, len(values), size=(2000, len(values)))].mean(axis=1)
    return float(values.mean()), *np.percentile(means, [2.5, 97.5]).tolist(), len(values)


def compare_suite(root: str | Path):
    root = Path(root)
    validity_path = root / "result_validity.yaml"
    validity = yaml.safe_load(validity_path.read_text()) if validity_path.exists() else {}
    output = root / "comparison"
    output.mkdir(exist_ok=True)
    cases, table = {}, []
    waits, horizons, sizes = set(), set(), set()
    rng = np.random.default_rng(2026)
    for group in GROUPS:
        for method, strategy in COMBINATIONS:
            directory = root / "runs" / f"{method}__{strategy}__{group}"
            if not (directory / "summary.yaml").exists():
                continue
            summary = yaml.safe_load((directory / "summary.yaml").read_text())
            if summary["status"] != "complete":
                continue
            rows = read_csv(directory / "episodes.csv")
            cohort = [row for row in rows if row.get("evaluation_cohort", "True") == "True"]
            completed = [row for row in cohort if row["end_status"] != "unfinished"]
            config_path = directory / "resolved_config.yaml"
            config = yaml.safe_load(config_path.read_text()) if config_path.exists() else {}
            wait = float(config.get("control", {}).get("wait_seconds", 10))
            horizon = float(config.get("environment", {}).get("env", {}).get("episode_length_s", 30))
            dt = float(config.get("step_dt", 1/60))
            full = [ep for ep in completed if ep["end_status"] == "timeout"
                    and float(ep["duration_s"]) >= horizon-1.1*dt]
            waits.add(wait)
            horizons.add(horizon)
            sizes.add(len(cohort))
            metadata_path = directory / "resolved_run.yaml"
            metadata = yaml.safe_load(metadata_path.read_text()) if metadata_path.exists() else {}
            row = {"human_group": group, "estimator": method, "strategy": strategy,
                   "completed_episodes": len(completed), "archived_episodes": len(rows),
                   "full_horizon_episodes": len(full), "wait_seconds": wait, "episode_length_s": horizon,
                   "performance_cohort": "full_horizon_only",
                   "additional_autoreset_episodes": len(rows) - len(cohort),
                   "terminated_episodes": summary["terminated_episodes"],
                   "termination_rate": summary["termination_rate"],
                   "not_activated_episodes": summary["not_activated_episodes"],
                   "estimator_workers": config.get("experiment", {}).get("runner", {}).get("estimator_workers", 1),
                   "acados_batch_io": metadata.get("acados_batch_io", "stagewise"),
                   "benchmark_success_rate": summary["benchmark"].get("constant_success_rate", np.nan),
                   "benchmark_convergence_time_s": summary["benchmark"].get("constant_convergence_time", np.nan)}
            for metric in METRICS:
                selected = completed if metric == "nmpc_failure_rate" else full
                mean, low, high, count = mean_interval([float(ep[metric]) for ep in selected], rng)
                row.update({metric: mean, metric + "_ci_low": low, metric + "_ci_high": high,
                            metric + "_valid_episodes": count})
                all_values = np.asarray([float(ep[metric]) for ep in completed])
                finite = all_values[np.isfinite(all_values)]
                row["all_episodes_"+metric] = float(finite.mean()) if len(finite) else np.nan
            for name, values in summary["timing"].items():
                for quantile in ("p50_s", "p95_s", "p99_s"):
                    row[name + "_" + quantile] = values[quantile]
            table.append(row)
            curve_path = directory / "error_curves_full_horizon.csv"
            curve = read_csv(curve_path) if curve_path.exists() and curve_path.stat().st_size else []
            cases[(group, method, strategy)] = (row, curve)
    if len(waits) > 1 or len(horizons) > 1 or len(sizes) > 1:
        raise ValueError("A comparison suite must have a common wait time, horizon, and cohort size")
    wait, horizon, size = next(iter(waits), 15), next(iter(horizons), 30), next(iter(sizes), 500)
    labels = [label.format(wait=wait) for label in LABELS]
    write_csv(table, output / "comparison.csv")
    save_yaml({"completed_scenarios": len(table), "expected_scenarios": 12,
               "units": "meters, seconds, rates in [0,1]; figures use cm and percent",
               "confidence_intervals": "2000 independent episode bootstrap resamples; seed 2026; percentile 95%",
               "cohort": f"First episode of each of {size} environments; includes early terminations",
               "primary_performance": "Only full-horizon initial episodes; early terminations excluded from performance, retained in completion and solver statistics. All-episode means are also saved.",
               "all_data": "rollout.npz and episodes.csv retain every additional autoreset episode, including unfinished ones",
               "pairing": "Same seed; asynchronous resets prevent claiming strict paired trials",
               "runtime_comparability": "Check acados_batch_io and estimator_workers columns before comparing timings. Native flat IO and CPU partitions passed bitwise equivalence tests.",
               "survivorship": "Primary errors are conditional on completing the full horizon. Consult completion rates, valid counts and all_episodes_* audit means.",
               "result_validity": validity},
              output / "comparison_metadata.yaml")
    if not table:
        return table
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    panels = (("ball_full_mae", "Ball MAE, entire episode (cm)\nFull-duration initial episodes", 100),
              ("ball_last5_mae", f"Ball MAE, t = {horizon-5:g}–{horizon:g} s (cm)\nFull-duration initial episodes", 100),
              ("intent_full_mae", "Intent MAE, entire episode (cm)\nFull-duration initial episodes", 100),
              ("termination_rate", "Early termination (%)", 100),
              ("benchmark_success_rate", "Native success, all initial episodes (%)", 100),
              ("nmpc_failure_rate", "NMPC failure, all initial episodes (%)", 100))
    for ax, (metric, title, scale) in zip(axes.flat, panels):
        for c, (method, strategy) in enumerate(COMBINATIONS):
            for g, group in enumerate(GROUPS):
                if (group, method, strategy) not in cases:
                    continue
                row = cases[(group, method, strategy)][0]
                value = row[metric] * scale
                x = g + (c - 1.5) * .2
                ax.bar(x, value, .18, color=COLORS[c], label=labels[c] if g == 0 else None)
                if metric + "_ci_low" in row and np.isfinite(value):
                    lo, hi = row[metric + "_ci_low"] * scale, row[metric + "_ci_high"] * scale
                    ax.errorbar(x, value, yerr=[[max(0, value-lo)], [max(0, hi-value)]], fmt="none", color="black", capsize=2, lw=.8)
        ax.set_xticks(range(3), GROUPS)
        ax.set_title(title)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4)
    fig.savefig(output / "performance_comparison.png", dpi=180)
    fig.savefig(output / "performance_comparison.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(3, 3, figsize=(15, 10), sharex=True, constrained_layout=True)
    for g, group in enumerate(GROUPS):
        axes[0, g].set_title(f"Cooperative human: {group}")
        for c, (method, strategy) in enumerate(COMBINATIONS):
            if (group, method, strategy) not in cases:
                continue
            row, curve = cases[(group, method, strategy)]
            if not curve:
                continue
            t = np.asarray([float(x["time_s"]) for x in curve])
            for r, metric in enumerate(("ball", "intent")):
                y = 100*np.asarray([float(x[metric+"_mae"]) for x in curve])
                axes[r, g].plot(t, y, color=COLORS[c], label=labels[c], lw=1.5)
                if metric+"_sem" in curve[0]:
                    sem = 196*np.asarray([float(x[metric+"_sem"]) for x in curve])
                    axes[r, g].fill_between(t, np.maximum(0, y-sem), y+sem, color=COLORS[c], alpha=.10)
            count = np.asarray([float(x["ball_samples"]) for x in curve])
            axes[2, g].plot(t, count, color=COLORS[c], lw=1.5)
        axes[2, g].set_xlabel("Episode time (s)")
        for ax in axes[:, g]:
            ax.axvline(wait, color="gray", linestyle="--", alpha=.7, lw=1)
            ax.set_xlim(0, horizon)
            ax.set_ylim(bottom=0)
            ax.grid(alpha=.2)
    for ax, label in zip(axes[:, 0], ("Ball MAE (cm)", "Intent MAE (cm)", "Full-horizon initial episodes")):
        ax.set_ylabel(label)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4)
    fig.savefig(output / "error_trajectories.png", dpi=180)
    fig.savefig(output / "error_trajectories.pdf")
    plt.close(fig)
    write_reports(table, output, validity=validity, size=size, horizon=horizon, wait=wait)
    print(f"Comparison saved to {output}", flush=True)
    return table


def write_reports(table, output, *, validity, size, horizon, wait):
    """Write Markdown reports independently of simulation and figure generation."""
    lines = [f"# Online closed-loop comparison: {len(table)}/12 scenarios complete.", "",
             f"{size} parallel environments per scenario; first episode per environment; {horizon:g} s horizon; wait = {wait:g} s; freeze = latest.",
             "", "All executed episodes, including failures and subsequent autoresets, are retained in each `rollout.npz`.", "",
             "Primary performance uses full-horizon episodes only; early terminations remain in failure statistics and `all_episodes_*` audit columns. Errors in cm.", ""]
    if validity:
        lines[2:2] = [f"Result validity: `{validity.get('status', 'see result_validity.yaml')}`; consult [result_validity.yaml](../result_validity.yaml) before interpreting numerical errors.", ""]
    for group in GROUPS:
        selected = [row for row in table if row["human_group"] == group]
        lines.extend(["## " + group.upper(), "",
                      "| Estimator | Strategy | Ball MAE | Ball MAE, last 5 s | Valid n | Intent MAE | Terminated | NMPC failure |",
                      "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for row in selected:
            lines.append(f"| `{row['estimator']}` | `{row['strategy']}` | {100*row['ball_full_mae']:.3f} | "
                         f"{100*row['ball_last5_mae']:.3f} | {row['ball_last5_mae_valid_episodes']} | "
                         f"{100*row['intent_full_mae']:.3f} | {row['terminated_episodes']}/{row['completed_episodes']} | "
                         f"{100*row['nmpc_failure_rate']:.3f}% |")
        lines.append("")
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    chinese = [f"# 在线闭环评估：已完成 {len(table)}/12 组。", "",
               f"每组 {size} 个并行环境，统计每个环境的首个回合；回合长度 {horizon:g} s，等待策略在 {wait:g} s 冻结最新估计。",
               "", "所有已执行回合均保存在向量化 NPZ 和 `episodes.csv` 中，包括提前终止及自动重置后的未完成回合。", "",
               "主要性能仅统计完整时长回合；提前终止保留在完成率和求解失败统计中，包含早停的均值另存 `all_episodes_*` 列。误差单位 cm。", ""]
    if validity.get("note_zh"):
        chinese[2:2] = ["结果有效性说明：" + validity["note_zh"].strip(), ""]
    method_names = {"window_average": "average-position", "bayes_continuous": "连续贝叶斯（人响应）"}
    strategy_names = {"wait_then_hold": f"等待 {wait:g} s 后冻结", "follow": "持续跟随"}
    for group in GROUPS:
        chinese.extend([f"## cooperative 人模型：{group}", "",
                        "| 估计器 | 控制策略 | 全程球 MAE | 最后 5 s 球 MAE | 有效 n | 全程意图 MAE | 完整回合 | 提前终止 | NMPC 失败率 |",
                        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        selected = [row for row in table if row["human_group"] == group]
        for row in selected:
            chinese.append(
                f"| {method_names[row['estimator']]} | {strategy_names[row['strategy']]} | "
                f"{100*row['ball_full_mae']:.3f} | "
                f"{100*row['ball_last5_mae']:.3f} | {row['ball_last5_mae_valid_episodes']} | "
                f"{100*row['intent_full_mae']:.3f} | "
                f"{row['full_horizon_episodes']}/{row['completed_episodes']} | "
                f"{row['terminated_episodes']}/{row['completed_episodes']} | "
                f"{100*row['nmpc_failure_rate']:.3f}% |")
        chinese.append("")
    chinese.extend([
        "## 数据与图表", "",
        "- [comparison.csv](comparison.csv) 包含独立回合 bootstrap 95% 区间、有效样本数、动作统计、求解失败率及整批计算耗时。",
        "- [performance_comparison.png](performance_comparison.png) / [PDF](performance_comparison.pdf) 比较主要误差、提前终止率、原生成功率与求解失败率。",
        "- [error_trajectories.png](error_trajectories.png) / [PDF](error_trajectories.pdf) 展示完整时长首回合的球误差、估计误差及有效数量。",
        "", "共享 seed 不保证不同策略之间严格配对；提前终止会改变后续随机数消耗。", "",
        "离线最优参数保持冻结；在线控制会改变输入分布。若目录附有 protocol_note.yaml，请同时查看坐标版本与参数来源说明。",
    ])
    (output / "report_zh.md").write_text("\n".join(chinese) + "\n", encoding="utf-8")
