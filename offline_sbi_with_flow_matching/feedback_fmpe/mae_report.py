"""Publish the three-domain comparison and the contribution of each training change."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from refine_offline_human_intent_estimation.data.core import sha256
from ..median_mae import BAYES, GRU, plot_curves
from ..protocol import MODELS, REAL_GROUPS, TRAIN_SEEDS, Protocol, dump_json, publish_directory, run_directory, write_text
from ..suite import stage_lock
from .compare_simulation import FEEDBACK_TITLES, TITLES
from .data import RUN_ID, FeedbackPrepared
from .mae_analysis import DATASETS, dataset_scores, paired_contrasts, summaries, training_table, verify_references
from .mae_replay import weights
from .report import LABELS, WINDOW_LABELS, _seal, _verify, select_architecture


NAMES = {"feedback_startup": "新反馈仿真", "simulation_03": "原 _03 仿真", "real": "实物"}
SHORT = {MODELS[0]: "GRU", MODELS[1]: "Transformer", BAYES: "连续贝叶斯"}


def training_plot(run: Path, out: Path, training: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, sharey=True)
    for ax, (model, seed) in zip(axes.flat, ((m, s) for m in MODELS for s in TRAIN_SEEDS)):
        hist = pd.read_csv(run / "seeds" / str(seed) / "models" / model / "history.csv")
        ax.plot(hist.epoch, hist.validation_macro_median_mae_m * 100, label="Validation median MAE", color="#116553")
        ax.plot(hist.epoch, hist.validation_macro_crps_m * 100, label="Validation CRPS", color="#456da5")
        subset = training[training.model.eq(model) & training.seed.eq(seed)].set_index("protocol")
        for p, marker in (("B", "o"), ("C", "x")):
            row = subset.loc[p]
            ax.scatter(row.best_epoch, row.validation_mae_cm, c="black", marker=marker,
                       facecolors="none" if p == "B" else None, label=f"{p} selected")
        ax.set_title(f"{SHORT[model]} · {seed}")
        ax.grid(alpha=.2)
    fig.supxlabel("Epoch")
    fig.supylabel("Validation score (cm)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=4, loc="upper center", frameon=False)
    fig.tight_layout(rect=[.02, .02, 1, .93])
    for ext in ("png", "pdf"):
        fig.savefig(out / f"training_curves.{ext}", dpi=160)
    plt.close(fig)


def figures(dataset: str, out: Path, curves: pd.DataFrame, winner: str) -> None:
    folder = out / dataset
    folder.mkdir()
    curves.to_csv(folder / "all_protocols_pointwise_mae.csv", index=False)
    styles = {f"C/{MODELS[0]}": ("GRU + FMPE（MAE/150）", "#1c6595", "-"),
              f"C/{MODELS[1]}": ("Transformer + FMPE（MAE/150）", "#007a57", "-."),
              BAYES: ("连续贝叶斯（response）", "#b35319", "--")}
    if dataset == "real":
        old = run_directory(RUN_ID)
        historical = pd.read_csv(old / "real_comparison/pointwise_mae.csv", float_precision="round_trip")
        prior = json.loads((old / "analysis/selection.json").read_text())["winner"]
        for src, current in ((BAYES, BAYES), (f"feedback_startup/{prior}", f"A/{prior}")):
            fields = ["score_time_s", "mean_abs_error_cm", "sample_sd_cm", "sample_variance_cm2", "n_trials"]
            a = historical[historical.method.eq(src)].sort_values(["group", "score_time_s"])
            b = curves[curves.method.eq(current)].sort_values(["group", "score_time_s"])
            np.testing.assert_array_equal(a.group, b.group)
            np.testing.assert_allclose(a[fields], b[fields], rtol=1e-9, atol=1e-8)
        key = f"C/{winner}"
        plotted = pd.concat([historical, curves[curves.method.eq(key)]], ignore_index=True)
        styles = {GRU: ("原 GRU（_03）", "#577ca4", ":"), BAYES: styles[BAYES],
                  f"feedback_startup/{prior}": (f"{SHORT[prior]}（CRPS/100）", "#8456a2", "-."),
                  key: (f"{SHORT[winner]}（MAE/150）", "#007a57", "-")}
        groups = {g: g for g in REAL_GROUPS}
    else:
        groups = FEEDBACK_TITLES if dataset == "feedback_startup" else TITLES
        plotted = curves[curves.method.isin(styles)]
    plotted.to_csv(folder / "pointwise_mae.csv", index=False)
    plot_curves(plotted, groups, folder, styles)


def render(run: Path, training: pd.DataFrame, summary: pd.DataFrame, by_seed: pd.DataFrame,
           contrasts: pd.DataFrame, winner: str) -> str:
    tab = summary.set_index(["domain", "group", "window", "protocol", "model"])
    diffs = contrasts.set_index(["domain", "group", "window", "model", "contrast", "metric"])
    def delta(domain, group, model, contrast, window="full"):
        v = diffs.loc[domain, group, window, model, contrast, "mae"]
        return f"{v.delta_cm:+.2f} [{v.ci_low_cm:+.2f}, {v.ci_high_cm:+.2f}]"
    def score(domain, group, protocol, model, window="full"):
        return tab.loc[domain, group, window, protocol, model]
    lines = ["# 中位数 MAE 早停与 150 轮上限的实物迁移实验", "",
             "A 为原仿真验证 CRPS/100，B 为同架构的 MAE/100，C 为 MAE/150。"
             "每个架构使用相同的三个种子从头复训一次，每次保留 B、C 两份选择。", ""]
    c = score("real", "macro", "C", winner)
    bayes = score("real", "macro", "Bayes", BAYES)
    lines.extend([f"按两名既有操作者等权，C 中 {LABELS[winner]} 的全程中位数 MAE 最低，为 "
                  f"**{100*c.mae:.2f} cm**。连续贝叶斯为 **{100*bayes.mae:.2f} cm**。"
                  f"该架构 C − 贝叶斯为 {delta('real', 'macro', winner, 'C-Bayes')} cm。", "",
                  "## 两项设置在实物上的效果", "",
                  "每项差值均用列名左侧协议减去右侧参照，单位 cm。方括号为按试验配对的 95% 区间。负值表示误差降低。", "",
                  "| 操作者 | 架构 | A | B | C | B − A | C − B | C − A | C − 贝叶斯 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    for group in (*REAL_GROUPS, "macro"):
        for model in MODELS:
            values = [f"{100*score('real',group,p,model).mae:.2f}" for p in "ABC"]
            values += [delta("real", group, model, d) for d in ("B-A", "C-B", "C-A", "C-Bayes")]
            lines.append(f"| {group} | {SHORT[model]} | " + " | ".join(values) + " |")
    changed = training[training.protocol.eq("C") & training.best_epoch.gt(100)]
    lines.extend(["", f"六次训练有 **{len(changed)} 次**在第 100 轮后选中新权重。"])
    for m in MODELS:
        d = diffs.loc["real", "macro", "full", m, "C-A", "mae"]
        conclusion = ("本批试验的配对区间支持改善" if d.ci_high_cm < 0 else
                      "本批试验的配对区间支持误差增大" if d.ci_low_cm > 0 else "本批试验尚不能判定改善")
        lines.append(f"{SHORT[m]} 的两项修改合计使平均实物 MAE 变化 {d.delta_cm:+.2f} cm，{conclusion}。")
    if changed.empty:
        lines.append("所有 B 与 C 均指向相同权重。两套仿真与实物上的 C − B 均为零，C − A 与 B − A 完全相同。")
    else:
        for row in changed.itertuples():
            scores = by_seed.query("domain == 'real' and group == 'macro' and window == 'full'")
            scores = scores[scores.model.eq(row.model) & scores.seed.eq(row.seed)].set_index("protocol")
            lines.append(f"{SHORT[row.model]} 种子 {row.seed} 在第 {row.best_epoch} 轮刷新最佳 MAE，"
                         f"实物 C − B 为 {100*(scores.loc['C','mae']-scores.loc['B','mae']):+.2f} cm。")
    for seed in TRAIN_SEEDS:
        epochs = training[training.seed.eq(seed) & training.model.eq("gru_fmpe")].set_index("protocol")
        old, new = epochs.loc["A"], epochs.loc["C"]
        if old.best_epoch > new.epochs and old.validation_mae_cm < new.validation_mae_cm:
            lines += ["", f"GRU 种子 {seed} 在 MAE 协议第 {int(new.epochs)} 轮早停，最佳验证 MAE "
                      f"为 {new.validation_mae_cm:.3f} cm。原 CRPS 协议继续到第 {int(old.best_epoch)} 轮时的归档权重，"
                      f"在相同验证网格上得到了更低的 MAE（{old.validation_mae_cm:.3f} cm）。"
                      "连续 10 轮的平台足以使本次训练错过后续改善。"]
    lines += ["", "![实物逐时刻中位数 MAE](analysis/real/median_mae_over_time.png)", "",
              "## 三个测试域的全程表现", "",
              "| 数据 | 协议 | 模型 | 中位数 MAE（cm） | CRPS（cm） | RMSE（cm） | 50% 覆盖 / 宽度（cm） | 90% 覆盖 / 宽度（cm） |",
              "|---|---|---|---:|---:|---:|---:|---:|"]
    for domain in DATASETS:
        for p, m in [(p, m) for p in "ABC" for m in MODELS] + [("Bayes", BAYES)]:
            r = score(domain, "macro", p, m)
            lines.append(f"| {NAMES[domain]} | {p} | {SHORT[m]} | {r.mae*100:.2f} | {r.crps*100:.2f} | "
                         f"{r.rmse*100:.2f} | {r.coverage50:.1%} / {r.width50*100:.2f} | "
                         f"{r.coverage90:.1%} / {r.width90*100:.2f} |")
    for domain in DATASETS[:2]:
        lines += ["", f"{NAMES[domain]}按组等权的全程 C − 贝叶斯 MAE，GRU 为 "
                  f"{delta(domain, 'macro', MODELS[0], 'C-Bayes')} cm，Transformer 为 "
                  f"{delta(domain, 'macro', MODELS[1], 'C-Bayes')} cm。"]
    lines += ["", "## 人的响应强度与实物后验", "",
              "| 测试组 | 方法 | MAE（cm） | CRPS（cm） | 90% 覆盖 | 90% 宽度（cm） |",
              "|---|---|---:|---:|---:|---:|"]
    for domain, group in [("feedback_startup","G11"), ("feedback_startup","G12"), *(("real",g) for g in REAL_GROUPS)]:
        for p, m in [("C", m) for m in MODELS] + [("Bayes", BAYES)]:
            r = score(domain, group, p, m)
            lines.append(f"| {group} | {SHORT[m]} | {100*r.mae:.2f} | {100*r.crps:.2f} | "
                         f"{r.coverage90:.1%} | {100*r.width90:.2f} |")
    for g in REAL_GROUPS:
        before, after = (score("real", g, p, winner) for p in ("A", "C"))
        lines += ["", f"{g} 中，{SHORT[winner]} 的 C − A 中位数 MAE 为 {100*(after.mae-before.mae):+.2f} cm，"
                  f"CRPS 为 {100*(after.crps-before.crps):+.2f} cm，90% 区间宽度变化 "
                  f"{100*(after.width90-before.width90):+.2f} cm，覆盖率变化 {100*(after.coverage90-before.coverage90):+.1f} 个百分点。"]
    for ds in DATASETS[:2]:
        lines += ["", f"![{NAMES[ds]}逐时刻中位数 MAE](analysis/{ds}/median_mae_over_time.png)"]
    lines += ["", "## 时窗与种子", "", "| 数据 | 时窗 | C GRU MAE（cm） | C Transformer MAE（cm） | 贝叶斯 MAE（cm） |",
              "|---|---|---:|---:|---:|"]
    for ds in DATASETS:
        for window, label in WINDOW_LABELS.items():
            values = [score(ds,"macro",p,m,window).mae*100 for p,m in [("C",m) for m in MODELS]+[("Bayes",BAYES)]]
            lines.append(f"| {NAMES[ds]} | {label} | " + " | ".join(f"{v:.2f}" for v in values) + " |")
    lines += ["", "| 模型 | 种子 | B 最佳轮 | C 最佳轮 / 结束轮 | 实物 A MAE | 实物 B MAE | 实物 C MAE（cm） |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for m in MODELS:
        for seed in TRAIN_SEEDS:
            t = training[training.model.eq(m) & training.seed.eq(seed)].set_index("protocol")
            s = by_seed.query("domain == 'real' and group == 'macro' and window == 'full'")
            v = s[s.model.eq(m) & s.seed.eq(seed)].set_index("protocol").mae*100
            lines.append(f"| {SHORT[m]} | {seed} | {t.loc['B','best_epoch']} | {t.loc['C','best_epoch']} / "
                         f"{t.loc['C','epochs']} | {v.A:.2f} | {v.B:.2f} | {v.C:.2f} |")
    elapsed = training[training.protocol.eq("C")].training_validation_seconds.sum()/60
    drift = training[training.protocol.eq("C")].groupby("model").max_common_crps_difference_cm.max()
    timings = {ds: json.loads((run / "evaluation" / ds / "bayes/timing.json").read_text()) for ds in DATASETS[:2]}
    lines += ["", "![仿真验证学习曲线](analysis/training_curves.png)", "",
              f"六次训练与逐轮验证合计 {elapsed:.1f} 分钟。在新旧训练共有的轮次上，同种子 GRU 与 Transformer "
              f"的验证 CRPS 最大绝对差分别为 {drift[MODELS[0]]:.5f} 和 {drift[MODELS[1]]:.5f} cm。"
              "B − A 使用归档与重新训练的配对结果，包含复训数值波动。C − B 使用同一次训练。"
              f"两套仿真补算贝叶斯后验分别处理 {timings['feedback_startup']['readouts']:,} 和 "
              f"{timings['simulation_03']['readouts']:,} 个时刻，含写出与对齐合计 "
              f"{sum(v['seconds'] for v in timings.values())/60:.1f} 分钟。", "",
              "## 统计口径与适用范围", "",
              "每个时刻先求各个种子后验中位数的绝对误差。三个种子等权，先在轨迹内平均，再在组内和组间平均。"
              "阴影为同一时刻跨试验的一个样本标准差。置信区间基于 2,000 次配对重采样，新仿真抽基础参数组合，"
              "_03 在三个强度中同步抽环境 ID，两名操作者各自抽整条试验。区间条件于这三个训练种子。",
              "", "新仿真为 12 组共 2,048 条完整测试轨迹，原 _03 为三组各 200 条，仿真每条有 150 个规则评分时刻。"
              "实物两组分别有 12 和 9 条，各有 149 个共同评分时刻。仿真贝叶斯使用 simulation_02/formal_001 的冻结配置，"
              "实物贝叶斯使用 real/formal_001 的外折预测。FMPE 使用 128 个确定性分位点和 16 步 Heun，贝叶斯 CRPS 来自连续 CDF。",
              "", "两名操作者参与了仿真人模型开发和架构选优。对实物的比较属于回顾性评估。仿真结论适用于完成时限的轨迹。"
              "两项训练修改的归因顺序为 A → B → C，未训练 CRPS/150。",
              "", "[分组、全程与时窗指标](analysis/summary.csv) · [三个种子的独立结果](analysis/summary_by_seed.csv) · "
              "[配对效应与区间](analysis/paired_deltas_cm.csv) · [训练与权重](analysis/training.csv) · "
              "[设计与命令](../../docs/feedback_startup_fmpe_mae150.md)"]
    return "\n".join(lines)+"\n"


def report(run: Path, data: FeedbackPrepared) -> dict:
    with stage_lock(run, "mae-report"):
        roster = weights(run, data)
        locations = {ds: run / "evaluation" / ("feedback_real" if ds == "real" else ds) / "manifest.json"
                     for ds in DATASETS}
        manifests = {ds: json.loads(p.read_text()) for ds, p in locations.items()}
        old = run_directory(RUN_ID)
        inputs = {ds: sha256(p) for ds, p in locations.items()}
        inputs.update(experiment=sha256(run / "experiment.json"), historical=sha256(old / "real_comparison/pointwise_mae.csv"))
        training = training_table(run, roster, manifests["real"])
        analysis = run / "analysis"
        if not analysis.exists():
            with publish_directory(analysis) as out:
                training.to_csv(out / "training.csv", index=False)
                episodes, curves = [], {}
                for ds in DATASETS:
                    local, curves[ds], paired = dataset_scores(run, ds, data, roster, manifests[ds])
                    episodes.append(local)
                    if ds == "real":
                        candidates = paired.rename(columns={f"C/{m}": m for m in MODELS})
                        crps = training[training.protocol.eq("C")].groupby("model").validation_crps_cm.mean()/100
                        winner, selection = select_architecture(candidates, crps.to_dict())
                        selection.to_csv(out / "architecture_selection.csv", index=False)
                        dump_json(out / "selection.json", {"winner": winner, "protocol": "C"})
                trials = pd.concat(episodes, ignore_index=True)
                by_seed, summary = summaries(trials)
                verify_references(summary).to_csv(out / "reference_checks.csv", index=False)
                deltas = paired_contrasts(trials, data, Protocol().bootstrap_draws)
                trials.to_csv(out / "episode_metrics.csv.gz", index=False)
                by_seed.to_csv(out / "summary_by_seed.csv", index=False)
                summary.to_csv(out / "summary.csv", index=False)
                deltas.to_csv(out / "paired_deltas_cm.csv", index=False)
                for ds in DATASETS:
                    figures(ds, out, curves[ds], winner)
                training_plot(run, out, training)
                _seal(out, inputs)
        _verify(analysis, inputs)
        winner = json.loads((analysis / "selection.json").read_text())["winner"]
        tables = [pd.read_csv(analysis / f) for f in ("summary.csv", "summary_by_seed.csv", "paired_deltas_cm.csv")]
        write_text(run / "report.md", render(run, training, *tables, winner))
        return {"winner": winner, "report": str(run / "report.md")}
