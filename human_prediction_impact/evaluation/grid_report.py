"""Paired delay × response interactions and per-cell control outcomes."""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from ..protocol import METHODS, Condition, conditions
from ..storage import PAIR_FIELDS
from .analyze import bootstrap_mean
from .report import csv_rows

# Scale fractions to percentages before taking differences (percentage points).
METRICS = {
    "failure_penalized_rmse": ("Penalized position RMSE (cm)", "失败惩罚位置 RMSE（cm）", 100.),
    "target_zone_fraction": ("Time within ±1 cm (%)", "目标 ±1 cm 时间（%）", 100.),
    "survival": ("Completed 20 s (%)", "20 s 完成率（%）", 100.),
}
LABELS = ("Reactive", "Measured", "ARJ", "Oracle")


def _pairing_fields(attempt: Path, condition: Condition) -> dict:
    with h5py.File(attempt / "rollout.h5", "r") as f:
        fields = {k: f["initial"][k][:] for k in ("observations", *PAIR_FIELDS)}
    fields["delay_step"] = fields["delay_step"].astype(np.float64) - condition.delay
    fields["velocity_response_tau_s"] = fields["velocity_response_tau_s"].astype(np.float64) - condition.tau_ms / 1000
    return fields


def interaction_contrasts(study: Path, cfg: dict, rows: list, groups: dict) -> list[dict]:
    """Difference in ARJ gains across the four corners, with a verified paired CI."""
    d0, d1 = min(cfg["delay_steps"]), max(cfg["delay_steps"])
    t0, t1 = min(cfg["tau_ms"]), max(cfg["tau_ms"])
    corners = [Condition(d, tau, cfg["horizons"][0]) for d, tau in ((d1,t1),(d1,t0),(d0,t1),(d0,t0))]
    paths = {(r["condition"], r["method"]): study / r["path"] for r in rows}
    reference = None
    reason = ""
    ready = all((c.key, m) in paths for c in corners for m in METHODS[1:3])
    if ready:
        # Within-cell identity has already been checked before either result was
        # committed. Cross-cell pairing must compare jitter, not nominal values.
        for c in corners:
            fields = _pairing_fields(paths[c.key, METHODS[1]], c)
            if reference is None:
                reference = fields
                continue
            for k, base in reference.items():
                same = (base.shape == fields[k].shape and np.allclose(base, fields[k], rtol=0, atol=1e-7)
                        if k == "velocity_response_tau_s" else np.array_equal(base, fields[k]))
                if not same:
                    reason = f"{c.key}: {k}"
                    break
            if reason:
                break
    output = []
    for metric, sign, unit in (("failure_penalized_rmse", -1, "cm"), ("target_zone_fraction", 1, "pp")):
        row = dict(metric=metric, unit=unit, candidate=METHODS[2], baseline=METHODS[1],
                   low_delay=d0, high_delay=d1, low_tau_ms=t0, high_tau_ms=t1,
                   estimate=None, ci_low=None, ci_high=None, paired_episodes=0,
                   status="pending", pairing_mismatch=reason)
        if ready:
            gains = []
            for c in corners:
                data = groups[c.key]
                gains.append(sign * METRICS[metric][2] * (data[METHODS[2]][metric] - data[METHODS[1]][metric]))
            hi_hi, hi_lo, lo_hi, lo_lo = gains
            row.update(estimate=float(hi_hi.mean()-hi_lo.mean()-lo_hi.mean()+lo_lo.mean()), status="unpaired")
            if not reason:
                contrast = hi_hi - hi_lo - lo_hi + lo_lo
                mean, low, high = bootstrap_mean(contrast, cfg["bootstrap_samples"], cfg["seed"])
                row.update(estimate=mean, ci_low=low, ci_high=high, status="paired", paired_episodes=len(contrast))
        output.append(row)
    return output


def _heatmaps(path, panels, titles, cfg, label, *, gains):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    finite = panels[np.isfinite(panels)]
    bound = max(float(np.max(np.abs(finite))) if finite.size else 0., 1e-9)
    fig, axes = plt.subplots(1, len(titles), figsize=(3*len(titles)+1, 3.3), sharey=True,
                             constrained_layout=True, squeeze=False)
    for ax, matrix, title in zip(axes[0], panels, titles):
        im = ax.imshow(np.ma.masked_invalid(matrix), aspect="auto", origin="lower", vmin=-bound if gains else 0.,
                       vmax=bound, cmap="RdBu" if gains else "viridis")
        ax.set_facecolor("#eeeeee")
        ax.set(xticks=range(len(cfg["tau_ms"])), xticklabels=cfg["tau_ms"], xlabel="Response τ (ms)",
               yticks=range(len(cfg["delay_steps"])), yticklabels=cfg["delay_steps"], title=title)
        for i, j in np.ndindex(matrix.shape):
            v = matrix[i, j]
            color = im.cmap(im.norm(v))[:3] if np.isfinite(v) else (1., 1., 1.)
            ink = "black" if np.dot(color, [.299,.587,.114]) > .5 else "white"
            ax.text(j, i, f"{v:.2f}" if np.isfinite(v) else "—", ha="center", va="center", color=ink)
    axes[0, 0].set_ylabel("Delay (control steps)")
    fig.colorbar(im, ax=axes.ravel().tolist(), label=label)
    fig.savefig(path)
    plt.close(fig)


def render_grid_report(study: Path, manifest: dict, cfg: dict, rows: list, groups: dict,
                       forecast_rows: list) -> None:
    contrasts = interaction_contrasts(study, cfg, rows, groups)
    csv_rows(study / "tables/interaction_contrasts.csv", contrasts)
    cells = conditions(cfg)
    lookup = {(r["condition"], r["method"]): r for r in rows}
    text = ["# 延时与无人机响应时间的复合影响", "",
            f"已验证 {len(rows)}/{len(manifest['tasks'])} 次正式评估。预检模式为 "
            f"{manifest.get('preflight_mode', 'enabled')}。调度状态为 {manifest.get('status', 'pending')}。",
            manifest.get("message", ""), "",
            f"每项取 {cfg['episodes']} 个首个 episode，最长 {cfg['episode_length_s']:g} s，"
            f"NMPC horizon 为 {cfg['horizons'][0]} 步。灰色或横线表示该方法的结果尚未完成。",
            "正增益表示误差减小或比例提高。目标区时间以计划的完整时长为分母，"
            "提前失败后的剩余时长按 0.5 m 位置误差计入惩罚 RMSE。", "",
            "[实验协议](protocol_resolved.yaml) · [结果及维持误差、fallback](tables/results.csv) · "
            "[逐方法区间](tables/intervals.csv) · [格内四组配对比较](tables/paired_differences.csv) · "
            "[人速度和延时末端状态预测误差](tables/forecast_errors.csv)"]
    shape = (len(METHODS), len(cfg["delay_steps"]), len(cfg["tau_ms"]))
    for metric, (label, heading, scale) in METRICS.items():
        panels = np.full(shape, np.nan)
        text.extend(["", f"## {heading}", "", "|D（步）|τ（ms）|" + "|".join(LABELS) + "|",
                     "|---:|---:|---:|---:|---:|---:|"])
        for c in cells:
            values = []
            for j, m in enumerate(METHODS):
                row = lookup.get((c.key, m))
                v = scale * row[metric] if row else np.nan
                panels[j, cfg["delay_steps"].index(c.delay), cfg["tau_ms"].index(c.tau_ms)] = v
                values.append(f"{v:.3f}" if np.isfinite(v) else "—")
            text.append(f"|{c.delay}|{c.tau_ms}|" + "|".join(values) + "|")
        if rows:
            sign = -1 if metric == "failure_penalized_rmse" else 1
            gains = sign * np.stack([panels[2]-panels[1], panels[3]-panels[2]])
            for suffix, matrices, titles, is_gain in (("methods", panels, LABELS, False),
                    ("gains", gains, ("ARJ over Measured", "Oracle over ARJ"), True)):
                name = f"grid_{metric}_{suffix}.svg"
                unit = "cm" if metric == "failure_penalized_rmse" else "pp"
                _heatmaps(study / "figures" / name, matrices, titles, cfg,
                          f"Improvement ({unit})" if is_gain else label, gains=is_gain)
                text.extend(["", f"![{heading} {suffix}](figures/{name})"])
    text.extend(["", "## 已完成任务的维持精度和运行诊断", "",
                 "维持误差统计存活 episode 的 5–20 s。fallback 以各 episode 的有效控制步占比取平均。"
                 "最后两列是名义延时末端的球位置和梁角预测 RMSE。", "",
                 "|D（步）|τ（ms）|方法|维持 RMSE（cm）|solver fallback（%）|ARJ fallback（%）|球位置（cm）|梁角（rad）|",
                 "|---:|---:|---|---:|---:|---:|---:|---:|"])
    endpoints = {(r["condition"], r["method"], r["kind"]): r["rmse"] for r in forecast_rows
                 if r["kind"] in ("delay_state_pb", "delay_state_theta")}
    for r in rows:
        key = (r["condition"], r["method"])
        fields = [(r.get("maintenance_rmse"), 100), (r.get("solver_fallback"), 100),
                  (r.get("arj_fallback"), 100), (endpoints.get((*key, "delay_state_pb")), 100),
                  (endpoints.get((*key, "delay_state_theta")), 1)]
        formatted = ["—" if val is None else f"{val*scale:.4f}" for val, scale in fields]
        text.append(f"|{r['delay']}|{r['tau_ms']}|{r['method']}|" + "|".join(formatted) + "|")
    text.extend(["", "## 预测收益的交互作用", "",
                 "以 ARJ 相对 Measured 的收益 G 计算 [G(30,500)−G(30,100)]−[G(10,500)−G(10,100)]。"
                 f"配对区间按共同环境编号做 {cfg['bootstrap_samples']} 次 bootstrap（逐点 95%）。", ""])
    for r in contrasts:
        if r["status"] == "pending":
            result = "等待四角对应的方法完成"
        elif r["status"] == "unpaired":
            result = f"{r['estimate']:.3f} {r['unit']}，跨格配对未通过（{r['pairing_mismatch']}），配对区间不可用"
        else:
            result = f"{r['estimate']:.3f} {r['unit']}，95% CI [{r['ci_low']:.3f}, {r['ci_high']:.3f}]"
        text.append(f"- {METRICS[r['metric']][1]}：{result}。")
    text.extend(["", "[交互量与配对核验](tables/interaction_contrasts.csv)。结果适用于本次正弦人行为、"
                 f"seed={cfg['seed']} 和所测正延时、正响应时间范围。"])
    (study / "report.md").write_text("\n".join(text)+"\n")
