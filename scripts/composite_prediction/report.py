"""Human-readable forecast evaluation from paired saved scores."""

from __future__ import annotations

from itertools import groupby
import numpy as np
from matplotlib.figure import Figure

from .fit import LEADS


def ranges(steps):
    result = []
    for _, group in groupby(enumerate(steps), key=lambda x: x[1] - x[0]):
        segment = [x[1] for x in group]
        result.append(str(segment[0]) if len(segment) == 1 else f"{segment[0]}–{segment[-1]}")
    return "、".join(result) or "无"


def report(out, fit, frozen, curves, bands, summaries):
    text = [
        "# 两种人行为的离线手速预测",
        "",
        "预测和基线共享实测轨迹与动作前观测。主测试均为名义延时 18 步、τ=0、N=30 的 Measured 轨迹，每类 48 个首个 episode。random-walk 使用 seed 1907，cooperative 使用 seed 2909。这些数据曾用于 ARJ 研究，本次专用预测器在选型和冻结之后使用它们评分。",
        "",
        "综合改善率 G 为五个提前量上 RMSE 相对常值外推的降幅均值。每个 episode 等权；区间基于 5000 次整 episode 配对重采样。验收要求 G 至少 5%，且其 95% 区间下界大于零。",
        "",
        "| 行为 | 冻结模型 | 完整预测 G [95% CI] | 半幅预测 G | 校准 ARJ G | 验收 |",
        "|---|---|---:|---:|---:|---|",
    ]
    fig = Figure(figsize=(10, 6.5), layout="constrained")
    axes = fig.subplots(2, 2, sharex="col")
    primary = [s for s in summaries if s["split"] == "primary"]
    for s in primary:
        mode, name, m = s["behavior"], s["selected"], s["scores"]
        g = m[name]
        passed = g["G"] >= 5 and g["ci_low"] > 0
        text.append(
            f"| {mode} | {name} | {g['G']:.2f}% [{g['ci_low']:.2f}, {g['ci_high']:.2f}] | {m['half_preview']['G']:.2f}% | {m['calibrated_arj']['G']:.2f}% | {'通过' if passed else '未达到'} |"
        )
    text.extend(
        [
            "",
            "常值外推对应 γ=0，G=0。半幅对应 γ=0.5，完整预测对应 γ=1。零步预测固定为当前实测手速。",
            "",
        ]
    )
    for col, s in enumerate(primary):
        mode, name = s["behavior"], s["selected"]
        data = {
            key: [
                r
                for r in curves
                if r["source"] == s["source"] and r["split"] == "primary" and r["method"] == key
            ]
            for key in s["scores"]
        }
        lines = data[name]
        g = fit[mode]["development_loss"]
        text.extend(
            [
                f"## {mode}",
                "",
                "开发集综合改善率为 " + "，".join(f"{k} {100*(1-v):.2f}%" for k, v in g.items()) + "。",
            ]
        )
        spec = frozen["modes"][mode]["candidates"][name]
        if mode == "random-walk":
            text.append(
                f"一参数 OU 的有效衰减率为 {frozen['modes'][mode]['candidates']['ou']['rate']:.4f} s⁻¹。带回中候选由 108 组训练参数中选出，升格要求开发集再改善 1 个百分点。"
            )
        else:
            text.append(
                f"冻结特征组为 {name}，岭系数为 {spec['regularization']:g}。开发集最优 1 个百分点以内取较简单的特征组。三个反馈模型在主测试上的 G 分别为 "
                + "，".join(f"{k} {s['scores'][k]['G']:.2f}%" for k in ("pd", "state", "history"))
                + "。"
            )
        text.extend(
            [
                "",
                "| 提前量 | 实测常值 RMSE | 校准 ARJ RMSE | 半幅 RMSE | 完整 RMSE | 完整减常值 [95% CI] |",
                "|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for j in LEADS:
            r = lines[j]
            text.append(
                f"| {j/60:.2f} s | {data['measured'][j]['rmse']:.6f} | {data['calibrated_arj'][j]['rmse']:.6f} | {data['half_preview'][j]['rmse']:.6f} | {r['rmse']:.6f} | {r['delta_rmse']:+.6f} [{r['delta_rmse_lo']:+.6f}, {r['delta_rmse_hi']:+.6f}] |"
            )
        worse = [r["lead"] for r in lines[1:] if r["delta_rmse"] > 0]
        significant = sum(r["delta_rmse_hi"] < 0 for r in lines[1:])
        text.extend(
            [
                "",
                f"单位为 m/s。正提前量中，完整预测有 {significant}/60 个逐点区间完全低于零。点估计变差的控制步为 {ranges(worse)}。各提前量的区间为逐点区间。",
                "",
            ]
        )
        if mode == "random-walk":
            text.extend(
                [
                    "按预测起点的积分手部位移分层，第 48 步结果如下。位移区间取自模拟器死区范围，单个 episode 的实际死区不参与预测。",
                    "",
                    "| 绝对位移 (m) | 有效配对数 | 常值 RMSE | OU RMSE | 带回中 RMSE |",
                    "|---|---:|---:|---:|---:|",
                ]
            )
            for label in ("below_0.03", "0.03_to_0.08", "above_or_equal_0.08"):
                band = {
                    r["method"]: r
                    for r in bands
                    if r["split"] == "primary" and r["lead"] == 48 and r["displacement_m"] == label
                }
                line = " | ".join(
                    f"{band[k]['rmse']:.6f}" if band[k]["rmse"] is not None else "—"
                    for k in ("measured", "ou", "recenter")
                )
                text.append(f"| {label} | {band['measured']['pairs']} | {line} |")
            text.append("")
        for key, label in (
            ("measured", "Measured hold"),
            ("calibrated_arj", "Calibrated ARJ"),
            ("half_preview", "Half preview"),
            (name, "Full preview"),
        ):
            axes[0, col].plot(
                [r["seconds"] for r in data[key]], [r["rmse"] for r in data[key]], label=label
            )
        axes[0, col].set(title=mode, ylabel="Hand velocity RMSE (m/s)")
        axes[0, col].legend(fontsize=8)
        ax = axes[1, col]
        x = [r["seconds"] for r in lines[1:]]
        ax.axhline(0, color="0.45", linewidth=0.8)
        ax.fill_between(
            x,
            [r["delta_rmse_lo"] for r in lines[1:]],
            [r["delta_rmse_hi"] for r in lines[1:]],
            alpha=0.22,
        )
        ax.plot(x, [r["delta_rmse"] for r in lines[1:]])
        ax.set(xlabel="Lead time (s)", ylabel="Full minus hold RMSE (m/s)")
    fig.savefig(out / "forecast_accuracy.png", dpi=165)
    text.extend(
        ["## 迁移检查", "", "| 行为 | 来源 | episode 数 | 完整预测 G [95% CI] |", "|---|---|---:|---:|"]
    )
    for s in summaries:
        if s["split"] == "transfer":
            g = s["scores"][s["selected"]]
            text.append(
                f"| {s['behavior']} | {s['source']} | {s['episodes']} | {g['G']:.2f}% [{g['ci_low']:.2f}, {g['ci_high']:.2f}] |"
            )
    text.extend(
        [
            "",
            "同一 seed 和环境编号在不同控制器与工况下保持同组。迁移结果逐个日志报告，配对轨迹之间可能相关。单一主测试 seed 及日志中的控制器限制了结论的适用范围；闭环协作性能仍待验证。",
            "",
            "[误差曲线](forecast_accuracy.png) · [各提前量的 MAE、RMSE、配对差与区间](leads.csv) · [位移分层](displacement.csv) · [冻结参数](frozen.json) · [划分和指纹](manifest.json)",
        ]
    )
    (out / "report.md").write_text("\n".join(text) + "\n")
