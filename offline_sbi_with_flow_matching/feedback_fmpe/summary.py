"""Render the independent experiment report from the verified metric tables."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ..protocol import MODELS, REAL_GROUPS, Protocol
from .data import FeedbackPrepared
from .report import BAYES, GRU, LABELS, WINDOW_LABELS


def render_report(run: Path, data: FeedbackPrepared, winner: str) -> str:
    analysis, comparison = run / "analysis", run / "real_comparison"
    candidates = pd.read_csv(analysis / "architecture_selection.csv").set_index("model")
    summary = pd.read_csv(analysis / "summary.csv").set_index(["domain", "group", "window", "model"])
    window = pd.read_csv(comparison / "window_mae_cm.csv").set_index(["group", "window"])
    delta = pd.read_csv(comparison / "paired_deltas_cm.csv").set_index(["group", "window", "reference"])
    training = pd.read_csv(analysis / "training.csv")
    resolutions = json.loads((run / "evaluation/manifest.json").read_text())["cells"]
    new = f"feedback_startup/{winner}"

    def contrast(group: str, period: str, method: str) -> str:
        row = delta.loc[group, period, method]
        return f"{row.new_minus_reference_cm:+.2f} [{row.ci_low_cm:+.2f}, {row.ci_high_cm:+.2f}]"

    scores = ["| 新模型 | zero_action（cm） | zero_action_mj（cm） | 两组等权 MAE（cm） | 三种子平均最佳仿真验证 CRPS（cm） |",
              "|---|---:|---:|---:|---:|"]
    for name in MODELS:
        row = candidates.loc[name]
        scores.append(f"| {LABELS[name]} | {row.zero_action:.2f} | {row.zero_action_mj:.2f} | "
                      f"{row.macro_mae_cm:.3f} | {100*row.mean_validation_crps_m:.2f} |")
    comparisons = ["| 数据集 | 时段 | 原 GRU（cm） | 连续贝叶斯（cm） | 新模型（cm） | 新模型减原 GRU [95% CI]（cm） | 新模型减贝叶斯 [95% CI]（cm） |",
                   "|---|---|---:|---:|---:|---:|---:|"]
    for group in (*REAL_GROUPS, "macro"):
        for period, label in WINDOW_LABELS.items():
            row = window.loc[group, period]
            comparisons.append(f"| {group} | {label} | {row[GRU]:.2f} | {row[BAYES]:.2f} | {row[new]:.2f} | "
                               f"{contrast(group, period, GRU)} | {contrast(group, period, BAYES)} |")
    posterior = ["| 测试集 | 模型 | CRPS（cm） | MAE（cm） | RMSE（cm） | 50% 覆盖率 | 50% 宽度（cm） | 90% 覆盖率 | 90% 宽度（cm） |",
                 "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for domain, group in (("simulation", "macro"), *(("real", g) for g in REAL_GROUPS)):
        for name in MODELS:
            row = summary.loc[domain, group, "full", name]
            posterior.append(f"| {'仿真 12 组等权' if domain == 'simulation' else group} | {LABELS[name]} | "
                             f"{100*row.crps:.2f} | {100*row.mae:.2f} | {100*row.rmse:.2f} | "
                             f"{row.coverage50:.1%} | {100*row.width50:.2f} | "
                             f"{row.coverage90:.1%} | {100*row.width90:.2f} |")
    simulation = ["| 仿真组 | 测试轨迹 | GRU CRPS（cm） | Transformer CRPS（cm） | GRU MAE（cm） | Transformer MAE（cm） |",
                  "|---|---:|---:|---:|---:|---:|"]
    for group in data.groups:
        gru, transformer = [summary.loc["simulation", group, "full", m] for m in MODELS]
        simulation.append(f"| {group} | {int(gru.n_trials)} | {100*gru.crps:.2f} | {100*transformer.crps:.2f} | "
                          f"{100*gru.mae:.2f} | {100*transformer.mae:.2f} |")
    model_rows = ["| 训练种子 | 编码器 | 最佳轮 | 完成轮数 | 总更新数 | 最佳验证 CRPS（cm） | 训练含验证（分钟） |",
                  "|---:|---|---:|---:|---:|---:|---:|"]
    for row in training.itertuples():
        model_rows.append(f"| {row.seed} | {LABELS[row.model]} | {row.best_epoch} | {row.epochs} | "
                          f"{row.optimizer_updates:,} | {100*row.validation_crps_m:.2f} | "
                          f"{row.training_validation_seconds/60:.1f} |")
    cfg = Protocol()
    capped = training[(training.epochs == cfg.epochs) & (training.epochs - training.best_epoch < cfg.patience)]
    stopping = (f"{len(capped)} 个作业在连续 {cfg.patience} 轮无改善前先达到 {cfg.epochs} 轮上限。"
                "表中列出截至该上限观测到的最佳轮次。" if len(capped) else
                f"六个作业均满足连续 {cfg.patience} 轮仿真验证 CRPS 无改善的停止条件。")
    decisions = []
    for group in REAL_GROUPS:
        for method, label in ((GRU, "原 GRU"), (BAYES, "连续贝叶斯")):
            d = delta.loc[group, "full", method]
            direction = "低" if d.new_minus_reference_cm < 0 else "高"
            interval = "区间包含零" if d.ci_low_cm <= 0 <= d.ci_high_cm else "区间完全低于零" if d.ci_high_cm < 0 else "区间完全高于零"
            decisions.append(f"- `{group}` 全程 MAE 比{label}{direction} {abs(d.new_minus_reference_cm):.2f} cm，"
                             f"配对 95% {interval}。")
    part = data.audit["partitions"]
    res = max(c["validation_resolution"]["mean_absolute_difference"]["median"] for c in resolutions)
    early = window.loc["macro", "first_5s"]
    late = window.loc["macro", "20_to_30s"]
    overall = window.loc["macro", "full"]
    real_posteriors = [summary.loc["real", group, "full", winner] for group in REAL_GROUPS]
    lines = [
        "# feedback_startup 仿真训练的目标后验估计结果",
        f"按两组实物试验等权的全程后验中位数 MAE，选中 **{LABELS[winner]}**，"
        f"两组平均 **{candidates.loc[winner, 'macro_mae_cm']:.2f} cm**。两个候选架构各自的三个训练种子均计入结果。",
        "## 实物选优与历史参照",
        "\n".join(scores),
        "以每条试验同一物理时刻的目标为参照，对每个种子的后验中位数先取绝对误差，再平均三个种子。"
        "在每组内等权平均试验和 149 个规则时刻，最后等权平均两个操作者。"
        "六份权重都由仿真验证 CRPS 冻结后，才读取实物轨迹。",
        f"固定 GRU 架构时，原仿真与 feedback_startup 仿真训练的两组等权实物 MAE 分别为 "
        f"{overall[GRU]:.2f} 和 {candidates.loc[GRU, 'macro_mae_cm']:.2f} cm。"
        f"获选模型与连续贝叶斯的全程差值为 {contrast('macro', 'full', BAYES)} cm。"
        "差值和区间先用未舍入数值计算。",
        "![两组实物试验的三方法比较](real_comparison/median_mae_over_time.png)",
        "每个时刻有 12 或 9 条试验，阴影是试验间均值加减一个样本标准差，下界截于零。"
        "原 GRU 和连续贝叶斯曲线取自既有 CSV。新点使用完全匹配的试验、目标、帧和时间戳。"
        "两组实物均在 0.2–29.8 s 每 0.2 s 读出。详细预测另存实际末帧。",
        "\n".join(comparisons),
        f"按两组等权，前 5 s 原 GRU 的 MAE 为 {early[GRU]:.2f} cm，新模型为 {early[new]:.2f} cm。"
        f"20 s 后分别为 {late[GRU]:.2f} 和 {late[new]:.2f} cm。"
        f"两个时窗中新模型减原 GRU 的配对差值分别为 {contrast('macro', 'first_5s', GRU)} 和 "
        f"{contrast('macro', '20_to_30s', GRU)} cm。",
        "差值为新模型减对应参照。95% 区间按每组整条实物试验配对重采样 2,000 次，"
        "组内共享各方法和种子，跨组独立抽样，macro 对两组等权。区间以当前操作者、已选架构和三个种子为条件。",
        "\n".join(decisions),
        "## 仿真测试与实物后验质量",
        "\n".join(posterior),
        f"在 zero_action、zero_action_mj 上，获选模型的中心 90% 区间实际覆盖率分别为 "
        f"{real_posteriors[0].coverage90:.1%}、{real_posteriors[1].coverage90:.1%}，"
        f"平均宽度分别为 {100*real_posteriors[0].width90:.2f}、{100*real_posteriors[1].width90:.2f} cm。"
        + ("两组覆盖率均高于名义值，实物试验上的后验区间偏保守。"
           if all(row.coverage90 > .90 for row in real_posteriors) else ""),
        "全程指标先对每条轨迹的规则网格求平均，再对轨迹和种子等权汇总。RMSE 先在单条轨迹内开方。"
        "CRPS 越低越好。覆盖率为真目标落在中心区间内的频率，须结合区间宽度解读。"
        "仿真在 2,048 条测试轨迹上评估，汇总按 12 组等权。"
        f"在每组 4 条验证轨迹上把积分步数和粒子数加倍，六份权重中最大的平均中位数绝对变化为 {100*res:.4f} cm。",
        "\n".join(simulation),
        "## 数据与训练",
        f"采集时预先分配 24,000 条首段轨迹。按原分区过滤后，训练、验证、测试各使用 "
        f"{part['train']['included']:,}、{part['validation']['included']:,}、{part['test']['included']:,} 条，"
        f"各剔除 {part['train']['excluded']:,}、{part['validation']['excluded']:,}、{part['test']['excluded']:,} 条。"
        f"五通道输入的均值和标准差仅使用 {data.audit['normalizer']['training_frames']:,} 个训练帧。",
        "\n".join(model_rows),
        stopping,
        "## 结论的适用范围",
        "仿真测试覆盖完整运行 30 s 的轨迹。物理早停主要出现在扩展参数组，因此指标描述成功运行到时限的子分布。"
        "采集的人模型参数范围以及 G01、G02 的参数库参考了这两名操作者的实物数据。两组实物数据还用于最终架构选择。"
        "这些结果衡量本批试验的回顾性迁移效果。对新操作者的泛化需要独立数据。"
        "新旧 FMPE 实验同时改变了人模型、参数分布和训练样本量，改变量不能仅归因于某一项。"
        "连续贝叶斯使用另外 14 条实物轨迹校准后预测相应外折的 7 条试验。",
        "[分组划分与剔除](prepared/group_splits.csv) · [各种子指标](analysis/summary_by_seed.csv) · "
        "[各组与时窗的后验指标及种子间标准差](analysis/summary.csv) · [实物分目标指标](analysis/real_goals.csv) · "
        "[选优得分](analysis/architecture_selection.csv) · [三条曲线的逐时刻数据](real_comparison/pointwise_mae.csv) · "
        "[配对差值与区间](real_comparison/paired_deltas_cm.csv) · [矢量图](real_comparison/median_mae_over_time.pdf)",
    ]
    return "\n\n".join(lines) + "\n"
