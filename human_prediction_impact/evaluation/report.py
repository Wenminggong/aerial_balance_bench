"""Generate reports from completed runs only; never invent missing results."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import yaml

from ..protocol import GRID_DESIGN, METHODS, Condition
from ..storage import GIB, tree_bytes
from .analyze import bootstrap_mean


def csv_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def generate_report(study: Path, manifest: dict, cfg: dict) -> None:
    (study / "tables").mkdir(exist_ok=True)
    (study / "figures").mkdir(exist_ok=True)
    rows, comparisons, intervals, forecast_rows = [], [], [], []
    groups = {}
    for task in manifest["tasks"]:
        if task.get("status") != "complete":
            continue
        path = study / task["completed_path"]
        summary = json.loads((path / "summary.json").read_text())
        row = {"condition": Condition(**task["condition"]).key, "method": task["method"],
               **task["condition"], **{k: v for k, v in summary.items() if not isinstance(v, dict)},
               "process_wall_s": task.get("process_wall_s"), "path": str(path.relative_to(study))}
        rows.append(row)
        with np.load(path / "episode_metrics.npz", allow_pickle=False) as f:
            metrics = {k: f[k].copy() for k in f.files}
        groups.setdefault(row["condition"], {})[task["method"]] = metrics
        for metric, values in metrics.items():
            mean, low, high = bootstrap_mean(values, cfg["bootstrap_samples"], cfg["seed"])
            intervals.append({"condition": row["condition"], "method": task["method"], "metric": metric,
                              "mean": mean, "ci_low": low, "ci_high": high, "finite_episodes": int(np.isfinite(values).sum())})
        forecasts = json.loads((path / "forecast.json").read_text())
        for kind in ("human_velocity", "oracle_command"):
            for lead, metrics in forecasts[kind].items():
                forecast_rows.append({"condition": row["condition"], "method": task["method"], "kind": kind,
                                      "lead_steps": int(lead), "offset_s": forecasts["offsets_s"][int(lead)], **metrics})
        for field, metrics in (forecasts["delay_state"] or {}).items():
            forecast_rows.append({"condition": row["condition"], "method": task["method"], "kind": "delay_state_"+field,
                                  "lead_steps": forecasts["delay_endpoint"], **metrics})
    pairs = [(METHODS[1], METHODS[0]), (METHODS[2], METHODS[1]), (METHODS[3], METHODS[1])]
    if cfg.get("design") == GRID_DESIGN:
        pairs.append((METHODS[3], METHODS[2]))
    for condition, methods in groups.items():
        for candidate, baseline in pairs:
            if candidate not in methods or baseline not in methods:
                continue
            for metric in sorted(methods[candidate].keys() & methods[baseline].keys()):
                diff = methods[candidate][metric] - methods[baseline][metric]
                mean, low, high = bootstrap_mean(diff, cfg["bootstrap_samples"], cfg["seed"])
                comparisons.append({"condition": condition, "candidate": candidate, "baseline": baseline,
                                    "metric": metric, "mean_difference": mean, "ci_low": low, "ci_high": high,
                                    "paired_finite_episodes": int(np.isfinite(diff).sum())})
    csv_rows(study / "tables/results.csv", rows)
    csv_rows(study / "tables/intervals.csv", intervals)
    csv_rows(study / "tables/paired_differences.csv", comparisons)
    csv_rows(study / "tables/forecast_errors.csv", forecast_rows)
    if cfg.get("design") == GRID_DESIGN:
        from .grid_report import render_grid_report
        render_grid_report(study, manifest, cfg, rows, groups, forecast_rows)
        return
    if rows:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for sweep, field, label in (("delay", "delay", "Delay (control steps)"),
                                    ("response", "tau_ms", "Response tau (ms)"),
                                    ("horizon", "horizon", "NMPC horizon (steps)")):
            selected = [r for r in rows if (r["tau_ms"] == 0 and r["horizon"] == 30 if sweep == "delay" else
                                           r["delay"] == 0 and r["horizon"] == 30 if sweep == "response" else
                                           r["delay"] == 0 and r["tau_ms"] == 0)]
            fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), constrained_layout=True)
            for method in METHODS:
                points = sorted([r for r in selected if r["method"] == method], key=lambda x: x[field])
                if not points:
                    continue
                for ax, metric in zip(axes, ("failure_penalized_rmse", "survival")):
                    centers = [r[metric] for r in points]
                    ci = [next(v for v in intervals if v["condition"] == r["condition"] and v["method"] == method
                               and v["metric"] == metric) for r in points]
                    ax.errorbar([r[field] for r in points], centers,
                                yerr=[[max(0, y-c["ci_low"]) for y, c in zip(centers, ci)],
                                      [max(0, c["ci_high"]-y) for y, c in zip(centers, ci)]],
                                marker="o", capsize=3, label=method)
                    ax.set(xlabel=label, ylabel=metric)
                    ax.grid(alpha=.25)
            axes[0].legend(fontsize=7)
            fig.savefig(study / f"figures/{sweep}.svg")
            plt.close(fig)
    complete = len(rows) == len(manifest["tasks"])
    preflight_note = (
        "本次启动显式使用 --skip-preflight，未执行仿真预检；这不表示当前代码已通过新的预检。"
        "既有预检任务状态保留，详见 manifest.yaml。"
        if manifest.get("preflight_mode") == "skipped_by_request" else
        "预检结果见preflight下的summary.json，包含手部运动范围、命令跟踪误差及无人机响应残差。"
    )
    text = ["# 人行为预测影响实验" + ("：最终报告" if complete else "：中间报告"), "",
            f"完成 {len(rows)}/{len(manifest['tasks'])} 次评估；本报告仅包含已完成并验证的结果。",
            "", "## 实验设置", "", "```yaml", yaml.safe_dump(cfg, sort_keys=False).strip(), "```", "",
            "恒定目标 uniform[0.1,0.6] m；初始球位置同区间且距目标至少 0.05 m。",
            "环境采样 delay±2 步、tau±20 ms（零值不随机化），控制模型使用中心值。",
            "四种方法共享代价、约束及执行响应配置。tau=0 表示零目标响应时间常数，保留物理补偿。",
            "Oracle 是控制边界的正弦命令采样，区间内采用常值；并非实际手速的精确预览或严格性能上界。", "",
            "## 结果", "", "|条件|方法|完成20s比例|RMSE(m)|失败惩罚RMSE(m)|", "|---|---|---:|---:|---:|"]
    text += [f"|{r['condition']}|{r['method']}|{r['survival']:.3f}|{r['rmse']:.5f}|{r['failure_penalized_rmse']:.5f}|" for r in rows]
    text += ["", "仅统计每个环境首个 episode，保留失败样本。失败惩罚RMSE对失败后的剩余步采用0.5m误差。",
             "维持误差仅对存活 episode 的5–20s统计。benchmark原指标定义保持不变。",
             "[完整指标](tables/results.csv) · [逐点95%区间](tables/intervals.csv) · "
             "[配对差异](tables/paired_differences.csv) · [预测误差](tables/forecast_errors.csv)", "",
             "差异定义为 candidate − baseline；对于误差越低越好，对于完成率越高越好。",
             "Bootstrap按episode重采样5000次，区间为逐点区间；只覆盖sine、单seed和本配置样本数。", "",
             "## 资源和数据", "", f"当前study占用：{tree_bytes(study)/GIB:.3f} GiB。",
             "已完成任务的进程耗时包含启动与写盘，见results.csv；控制耗时为整批wall time，不代表单环境实时性。",
             "原始数据在各runs目录的rollout.h5，60Hz、原始精度、gzip无损压缩。",
             preflight_note,
             "每步预览由保存的测量/ARJ状态/正弦参数重建，重建验证容差rtol=atol=1e-6。",
             "协方差与创新保存统计量；全部异常索引保留，完整异常快照每episode最多10次。",
             "配置及代码见protocol_resolved.yaml、provenance和各run的resolved_run.yaml。",
             "", f"调度状态：{manifest.get('status', 'running')}。{manifest.get('message', '')}"]
    if rows:
        text += ["", "![延时扫描](figures/delay.svg)", "![响应扫描](figures/response.svg)", "![Horizon扫描](figures/horizon.svg)"]
    (study / "report.md").write_text("\n".join(text)+"\n")
