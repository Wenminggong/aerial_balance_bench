"""Seed-wise statistics and reproducible standalone report."""
from __future__ import annotations
import csv
from collections import defaultdict
import numpy as np
from ..evaluate import write_csv
from .protocol import MODELS, SEEDS, VARIANTS, LABELS, ROOT, tasks, run_path, checked_summary, read, write

METRICS = ("position_rmse_m", "velocity_rmse_mps", "position_mae_m", "velocity_mae_mps")


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def collect(exp):
    if not (exp / "evaluation/complete.json").exists():
        raise ValueError("All 24 evaluations must finish before reporting")
    raw = []
    for m,v,s in tasks():
        path = exp / "evaluation" / m / v / f"seed_{s}"
        for r in rows(path / "metrics_long.csv"):
            raw.append({**r, "variant":v, "seed":s, "horizon":int(r["horizon"]),
                        **{k:float(r[k]) for k in METRICS}})
    return raw


def statistics(raw):
    groups, lookup = defaultdict(list), {}
    for r in raw:
        ident = (r["model"], r["variant"], r["horizon"], r["scope"], r["group"])
        groups[ident].append(r)
        lookup[(*ident, int(r["seed"]))] = r
    stats, pairs = [], []
    for (m,v,h,scope,group), rs in groups.items():
        if sorted(int(r["seed"]) for r in rs) != list(SEEDS):
            raise ValueError("Missing or duplicate seed")
        stat = dict(model=m, variant=v, horizon=h, scope=scope, group=group, seeds=3)
        for k in METRICS:
            values = np.array([r[k] for r in rs], dtype=float)
            if not np.isfinite(values).all():
                raise FloatingPointError("Nonfinite aggregate")
            stat[k+"_mean"] = float(values.mean())
            stat[k+"_std"] = float(values.std(ddof=1))
        stats.append(stat)
        if v != "full":
            for r in rs:
                full = lookup[(m,"full",h,scope,group,int(r["seed"]))]
                pairs.append(dict(model=m,variant=v,seed=r["seed"],horizon=h,scope=scope,group=group,
                    **{k+"_delta_vs_full":r[k]-full[k] for k in METRICS}))
    return stats, pairs


def report(exp):
    raw = collect(exp)
    stats, pairs = statistics(raw)
    out = exp / "evaluation"
    write_csv(out / "per_seed_metrics.csv", raw)
    write_csv(out / "seed_summary.csv", stats)
    write_csv(out / "paired_differences.csv", pairs)
    training = []
    for m,v,s in tasks():
        run=run_path(exp,m,v,s); summary=checked_summary(run)
        cfg=summary["metadata"]["configuration"]
        training.append(dict(model=m,variant=v,seed=s,
            origin="reused_existing_full" if (run/"import.json").exists() else "trained_from_scratch",
            stage1_epochs=summary["epochs"]["stage1"],stage2_epochs=summary["epochs"]["stage2"],
            updates=sum(summary["epochs"][st["name"]]*st["steps"] for st in cfg["stages"]),
            best_stage=summary["best_epoch"][0],best_epoch=summary["best_epoch"][1],
            validation_score=summary["best_validation_score"],elapsed_s=summary["elapsed_s"],
            early_stopped_stage1=summary["epochs"]["stage1"]<cfg["stages"][0]["epochs"],
            early_stopped_stage2=summary["epochs"]["stage2"]<cfg["stages"][1]["epochs"],
            checkpoint_sha256=summary["checkpoint_sha256"]))
    write_csv(out/"training_summary.csv",training)
    diagnostics=[]
    for m,v,s in tasks():
        md=read(out/m/v/f"seed_{s}"/"metadata.json")
        diagnostics.append(dict(model=m,variant=v,seed=s,**md["diagnostics"][m]))
    write_csv(out/"diagnostics.csv",diagnostics)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figures=exp/"figures"; figures.mkdir(exist_ok=True)
    for m in MODELS:
        fig,axes=plt.subplots(2,1,figsize=(6.6,6),sharex=True,layout="constrained")
        for v in VARIANTS:
            ss=sorted((r for r in stats if r["model"]==m and r["variant"]==v and r["scope"]=="all"),key=lambda r:r["horizon"])
            x=np.array([r["horizon"] for r in ss])
            for ax,k,label in zip(axes,METRICS[:2],("Pos RMSE (cm)","Vel RMSE (cm/s)")):
                y=np.array([r[k+"_mean"]*100 for r in ss]); sd=np.array([r[k+"_std"]*100 for r in ss])
                line,=ax.plot(x,y,label=LABELS[v],marker="o",ms=3)
                ax.fill_between(x,y-sd,y+sd,alpha=.14,color=line.get_color())
                ax.set_ylabel(label); ax.grid(alpha=.25)
        axes[0].legend(fontsize=8); axes[0].set_title(m.capitalize()+": training-objective ablation")
        axes[-1].set_xlabel("Prediction horizon (steps, approximately 60 Hz)")
        for ext in ("pdf","png"):
            fig.savefig(figures/f"{m}_training_objective_ablation.{ext}",dpi=200)
        plt.close(fig)
    text=["# Training-objective ablation 实验报告", "",
          "## 实验协议", "",
          "比较 Structured（论文中的 profile + dissipative，39 个可训练参数）和 MLP（5–16–16–1，385 个参数）。"
          "四种损失配置分别训练/汇总 seed 7、17、27；共 24 组结果，其中两个 Full seed 7 为已核验的历史训练，新增 22 次训练均从头初始化。", "",
          "损失为 0.25 L_point + I_integral L_integral + w_roll L_roll + R_model。"
          "Full 的 w_roll 在两阶段为 0/0.5；Without rollout 在两阶段为 0/0；Without integral 将 I_integral 设为 0；"
          "Without integral and rollout 同时关闭两项。Structured 平滑正则及投影、MLP 的 1e-5 L2 正则均保留。", "",
          "数据为固定的 79/6/6 个完整 trial；不使用 stress。MLP 归一化来自原训练集统计。CPU 单线程 float64，"
          "Adam，batch 256，梯度裁剪 1。两阶段分别最多 80×16、50×8 次更新，学习率 0.003/0.0003，"
          "patience 20，改善阈值 1e-6。第二阶段从第一阶段最优状态开始，重新建立 Adam，延续随机状态；最终选取跨两阶段全局最优 checkpoint。", "",
          "512 个共同验证窗口使用原有分数 S=0.15 R_pt+0.20 R_int+0.325 R_p,33+0.325 R_v,33。"
          "关闭损失仅指梯度训练，验证评分仍包含所有项。各配置可因早停而具有不同实际更新次数，未声称全过程采样 batch 相同。", "",
          "测试使用 2,028 个共同窗口，给定记录命令连续因果推进 60 步，不用未来测量状态重置预测；"
          "所有 RK4 stage 从预测状态重算残差。H=30/60 约为 0.5/1.0 s，实际积分保留记录 dt。", "",
          "每个 seed 单独计算 pooled-window RMSE，再对三个 RMSE 取算术均值和样本标准差（ddof=1）。"
          "阴影表示训练 seed 的标准差，不是置信区间；重叠窗口不作为独立重复。逐 trial/参考类型结果单独汇总。", "",
          f"实验标识：`{exp.name}`。完整设置及来源见 [protocol.json](protocol.json)、[来源清单](provenance/legacy_inventory.json) 和各 Full seed 7 的 import.json。", "",
          "## 主要预测结果", ""]
    for m in MODELS:
        text += [f"### {m.capitalize()}", "", "| 配置 | Pos H=30 (cm) | Vel H=30 (cm/s) | Pos H=60 (cm) | Vel H=60 (cm/s) |", "|---|---:|---:|---:|---:|"]
        for v in VARIANTS:
            cells=[]
            for h in (30,60):
                r=next(r for r in stats if (r["model"],r["variant"],r["horizon"],r["scope"])==(m,v,h,"all"))
                cells += [f'{r[k+"_mean"]*100:.2f}±{r[k+"_std"]*100:.2f}' for k in METRICS[:2]]
            text.append("| "+LABELS[v]+" | "+" | ".join(cells)+" |")
        text += ["",f"![{m}](figures/{m}_training_objective_ablation.png)",""]
    text += ["## 配对差值与结果解读", "", "以下差值为消融配置减 Full；正值表示移除损失后误差增大，负值表示消融配置误差更低。报告三个配对 seed 的方向，不进行显著性检验。", ""]
    for m in MODELS:
        for v in list(VARIANTS)[1:]:
            parts=[]
            for h in (30,60):
                rr=[r for r in pairs if (r["model"],r["variant"],r["horizon"],r["scope"])==(m,v,h,"all")]
                for k,label in zip(METRICS[:2],("位置","速度")):
                    d=np.array([r[k+"_delta_vs_full"] for r in rr])*100
                    parts.append(f'H={h} {label}平均差 {d.mean():+.2f}，{int((d>0).sum())}/3 个 seed 增大')
            text.append(f'- **{m.capitalize()} / {LABELS[v]}**：'+"；".join(parts)+"。")
    text += ["", "积分项与 rollout 项的作用应结合单项和同时移除的结果判断，不能预设 Full 最优。"
             "若不同 seed 方向不一致或差值与离散程度相近，应视为缺乏稳定收益的证据。"
             "本实验固定模型表示和验证准则，仅检验训练目标；不证明具体权重最优、域外泛化或实物闭环收益。", "",
             "## 逐 seed 训练记录", "", "| Model | Variant | Seed | 来源 | Epochs 1/2 | Best | Val score | Updates | Time (s) |", "|---|---|---:|---|---|---|---:|---:|---:|"]
    for r in training:
        text.append(f'| {r["model"]} | {LABELS[r["variant"]]} | {r["seed"]} | {r["origin"]} | {r["stage1_epochs"]}/{r["stage2_epochs"]} | {r["best_stage"]}/{r["best_epoch"]} | {r["validation_score"]:.6f} | {r["updates"]} | {r["elapsed_s"]:.1f} |')
    text += ["", "历史两次训练耗时沿用原记录，不计入本轮新训练耗时。", "", "## 逐 seed、逐 trial 与参考类型", "",
             "[逐 seed 完整指标](evaluation/per_seed_metrics.csv) 包含 all、trial、reference_type 三种口径；"
             "[跨 seed 汇总](evaluation/seed_summary.csv) 分别在每个口径下计算均值与样本标准差；"
             "[配对差值](evaluation/paired_differences.csv) 保留所有时域和分组。CSV 保留未舍入精度。", ""]
    for scope,title in (("reference_type","按参考类型"),("trial","按测试 trial")):
        text += [f"### {title}：H=60", "", "| Model | Variant | Group | Pos (cm) | Vel (cm/s) |", "|---|---|---|---:|---:|"]
        for r in stats:
            if r["scope"]==scope and r["horizon"]==60:
                values=[f'{r[k+"_mean"]*100:.2f}±{r[k+"_std"]*100:.2f}' for k in METRICS[:2]]
                text.append(f'| {r["model"]} | {LABELS[r["variant"]]} | {r["group"]} | '+" | ".join(values)+" |")
        text.append("")
    text += ["## 数值诊断与验收", "", "| Model | Variant | Seed | Acc RMSE (m/s²) | Stage saturation | Nonfinite predictions / residuals |", "|---|---|---:|---:|---:|---:|"]
    for r in diagnostics:
        text.append(f'| {r["model"]} | {LABELS[r["variant"]]} | {r["seed"]} | {r["point_acceleration_rmse_mps2"]:.6f} | {r["rollout_stage_saturation_fraction"]:.6f} | {r["nonfinite_prediction_values"]}/{r["nonfinite_stage_residuals"]} |')
    text += ["", "完整诊断见 [diagnostics.csv](evaluation/diagnostics.csv)，训练与早停见 [training_summary.csv](evaluation/training_summary.csv)。"
             "验收状态以 [acceptance.json](acceptance.json) 为准；报告生成本身不代表验收通过。", "",
             "本次复用的是已有测试划分，用于预先固定的追加消融比较；未基于本次测试结果重新选择种子、训练配置或 checkpoint。"
             "三个 seed 仅反映有限训练随机性，六个测试 trial 不代表所有运行条件。"]
    (exp/"report.md").write_text("\n".join(text)+"\n")
    write(exp/"report_artifacts.json", {"metrics_rows":len(raw),"summary_rows":len(stats),"paired_rows":len(pairs)})
    print(f"Report: {exp / 'report.md'}",flush=True)
