"""Held-out summaries and paired episode contrasts, rebuildable without inference."""
from __future__ import annotations

from pathlib import Path
from importlib.metadata import version
import platform
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .inference import shard_path
from .io import CELLS, GROUPS, PACKAGE, read, digest, save
from .scoring import collect, verify_selection

METHODS = ("original","window","changepoint")
PAIRS = (("window","original"),("changepoint","original"),("changepoint","window"))
COLORS = dict(original="#525b68",window="#008575",changepoint="#bd502b")
NAMES = dict(original="原估计器",window="短滑窗",changepoint="变点贝叶斯")


def episode_diagnostics(episodes):
    rows = []
    for (task,group,method), f in episodes.groupby(["task","group","method"]):
        row = dict(task=task,group=group,method=method,episodes=len(f))
        if task == "switch":
            row.update(recovered=int(f.recovered.sum()),recovery_rate=f.recovered.mean(),
                       recovery_median_s=f.recovery_s.median() if f.recovered.any() else np.nan,
                       unrecovered=int((f.recovered==0).sum()))
            for prefix in ("weight","target"):
                eligible = f[prefix+"_eligible"].astype(bool)
                confirmed = f[prefix+"_confirmed"].astype(bool)
                row.update({prefix+"_ineligible":int((~eligible).sum()),prefix+"_confirmed":int(confirmed.sum()),
                            prefix+"_never":int((~confirmed).sum()),prefix+"_eligible_missed":int((eligible&~confirmed).sum()),
                            prefix+"_median_s":f.loc[confirmed,prefix+"_delay_s"].median() if confirmed.any() else np.nan})
                for t in (1,3,5):
                    row[f"{prefix}_by{t}s_rate"] = f[f"{prefix}_by{t}s"].mean()
        else:
            for p in ("weight","target"):
                for phase in ("startup","steady"):
                    for stat in ("ever","per_minute"):
                        col = f"{p}_{phase}_{stat}"
                        row[col] = f[col].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def paired_contrasts(episodes, windows, cfg):
    """Use one draw of held-out environment IDs for both methods and all profiles."""
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    ids = np.sort(episodes.env_id.unique())
    draws = rng.integers(len(ids),size=(cfg["bootstrap_draws"],len(ids)))
    rows = []
    def compare(frame,task,window,metrics):
        for metric in metrics:
            # Each row represents the exact same trajectory for all three methods.
            for a,b in PAIRS:
                pivot = frame.pivot(index=["group","env_id"],columns="method",values=metric)
                diff = (pivot[a]-pivot[b]).unstack("group").loc[ids,list(GROUPS)]
                if diff.isna().any().any():
                    raise ValueError(f"Missing paired value: {metric}")
                counts = len(ids)
                for g in (*GROUPS,"equal_groups"):
                    x = diff.mean(axis=1).to_numpy() if g=="equal_groups" else diff[g].to_numpy()
                    lo,hi = np.quantile(x[draws].mean(axis=1),[.025,.975])
                    rows.append(dict(task=task,window=window,metric=metric,group=g,method=a,reference=b,
                        paired_ids=counts,paired_trajectories=counts*(3 if g=="equal_groups" else 1),
                        difference=x.mean(),ci_low=lo,ci_high=hi))
    for (task,window),f in windows.groupby(["task","window"]):
        compare(f,task,window,["mae_cm","crps_cm","posterior_sd_cm","width90_cm","coverage90","weight","target_weight"])
    for task,f in episodes.groupby("task"):
        compare(f,task,"events",["recovered","weight_confirmed","weight_eligible","target_confirmed",
                "weight_by1s","weight_by3s","weight_by5s","target_by1s","target_by3s","target_by5s"]
                if task=="switch" else ["weight_steady_ever","weight_steady_per_minute","weight_startup_ever",
                                         "target_steady_ever","target_startup_ever"])
    return pd.DataFrame(rows)


def figures(folder, curves, diagnostics, diffs):
    for task in ("fixed","switch"):
        frame = curves[curves.task==task]
        fig,axes = plt.subplots(5,3,figsize=(13,12),sharex=True,sharey="row",layout="constrained")
        metrics = [("decision_error_cm","Goal MAE (cm)"),("decision_sd_cm","Posterior SD (cm)"),
                   ("decision_coverage90","90% coverage"),("target_weight","Target weight"),("weight","Smoothed weight")]
        for c,g in enumerate(GROUPS):
            for r,(metric,label) in enumerate(metrics):
                ax = axes[r,c]
                for method in METHODS:
                    f = frame[(frame.group==g)&(frame.method==method)]
                    ax.plot(f.decision_s-(20 if task=="switch" else 0),f[metric],color=COLORS[method],label=method)
                if task=="switch": ax.axvline(0,color=".3",ls=":",lw=1)
                ax.grid(alpha=.18)
                if r==0: ax.set_title(g)
                if c==0: ax.set_ylabel(label)
                if r==4: ax.set_xlabel("Time from switch (s)" if task=="switch" else "Episode time (s)")
        axes[0,-1].legend(fontsize=8)
        for ext in ("png","pdf"): fig.savefig(folder/f"{task}_traces.{ext}",dpi=140)
        plt.close(fig)
    fig,axes = plt.subplots(3,1,figsize=(8,7),sharex=True,layout="constrained")
    changed = curves[(curves.task=="switch") & (curves.method=="changepoint")]
    for group, f in changed.groupby("group"):
        t = f.endpoint_s - 20
        axes[0].plot(t,f.log_predict_jump-f.log_predict_stay,label=group)
        axes[1].plot(t,100*f.jump_probability)
        axes[2].plot(t,1e4*f.between_variance_m2)
    for ax,label in zip(axes,["Log predictive ratio (jump/stay)","Current-step jump probability (%)",
                             "Between-branch goal variance (cm²)"]):
        ax.axvline(0,color=".3",ls=":",lw=1)
        ax.grid(alpha=.18)
        ax.set_ylabel(label)
    axes[0].legend()
    axes[2].set_xlabel("Observation time from switch (s)")
    for ext in ("png","pdf"): fig.savefig(folder/f"changepoint_evidence.{ext}",dpi=140)
    plt.close(fig)
    fig,axes = plt.subplots(1,3,figsize=(12,3.8),layout="constrained")
    for ax,(task,metric,label) in zip(axes,[("fixed","weight_steady_ever","Stable phase: episodes with a false drop"),
                        ("switch","weight_by3s_rate","Weight drop confirmed within 3 s"),
                        ("switch","recovery_rate","Estimate recovered for 1 s")]):
        d = diagnostics[diagnostics.task==task]
        for j,method in enumerate(METHODS):
            vals = d[d.method==method].set_index("group").loc[list(GROUPS),metric]
            bars = ax.bar(np.arange(3)+(j-1)*.23,100*vals,.23,color=COLORS[method],label=method)
            ax.bar_label(bars,labels=[f"{100*x:.0f}" for x in vals],padding=2,fontsize=7)
        ax.set_xticks(np.arange(3),GROUPS)
        ax.set_ylim(0,105)
        ax.set_ylabel("Episodes (%)")
        ax.set_title(label,fontsize=10)
    axes[1].legend(fontsize=8,loc="upper right")
    for ext in ("png","pdf"): fig.savefig(folder/f"events.{ext}",dpi=140)
    plt.close(fig)
    fig,ax = plt.subplots(figsize=(8,4.6),layout="constrained")
    d = diffs[(diffs.task=="switch")&(diffs.window=="post5")&(diffs.metric=="mae_cm")]
    labels = []
    for j,row in enumerate(d.itertuples()):
        ax.plot([row.ci_low,row.ci_high],[j,j],color=COLORS[row.method])
        ax.plot(row.difference,j,"o",color=COLORS[row.method],ms=4)
        labels.append(f"{row.group}: {row.method} − {row.reference}")
    ax.set_yticks(range(len(labels)),labels,fontsize=8)
    ax.axvline(0,color=".4",ls=":")
    ax.set_xlabel("First 5 s after switch: paired MAE difference (cm), 95% interval")
    for ext in ("png","pdf"): fig.savefig(folder/f"paired_mae.{ext}",dpi=140)
    plt.close(fig)


def write_markdown(folder, win, diag, diffs, selection, candidates):
    lines = ["# 人意图估计器的连续盲回放", "",
        "六组 raw 来源轨迹共有 600 个首回合，180 回合用于开发，420 回合用于留出评价。"
        "每个估计器从第一帧开始接收相同的球位置、球速度和实测人速度。真实目标只用于评分。", "",
        f"冻结窗长为 {selection['methods']['window']} s，变点平均保持时间为 {selection['methods']['changepoint']} s。"
        "权重由同一 raw 映射和平滑器重建，运动、测量和控制命令均来自历史轨迹。", "",
        "## 开发选参", "", "|方法|参数（s）|固定目标全程 MAE（cm）|稳定阶段误报回合|切换后前 5 s MAE（cm）|满足约束|",
        "|---|---:|---:|---:|---:|---|"]
    for r in candidates.itertuples():
        param = "—" if pd.isna(r.param) else str(int(r.param))
        lines.append(f"|{NAMES[r.method]}|{param}|{r.fixed_mae_cm:.2f}|{r.false_alarm_rate:.1%}|{r.post5_mae_cm:.2f}|{'是' if r.feasible else '否'}|")
    for method,ok in selection["constraints_met"].items():
        if not ok:
            lines += ["",f"{NAMES[method]}的候选均未同时满足固定场景的 MAE 和误报约束；留出评价使用归一化违约量最小的候选。"]
    lines += ["", "## 留出表现", "",
        "每行每档均有 70 个回合。切换误差与 CRPS 使用切换后前 5 s；固定误差用全程。CRPS 同时衡量预测位置和概率分布，越低越好。", "",
        "|人档|方法|固定 MAE（cm）|稳定期误报|切换 MAE / CRPS（cm）|90% 覆盖率 / 宽度（cm）|估计恢复率 / 恢复者中位秒数|",
        "|---|---|---:|---:|---:|---:|---:|"]
    w = win.set_index(["task","group","method","window"])
    d = diag.set_index(["task","group","method"])
    def num(v):
        return f"{v:.2f}" if np.isfinite(v) else "—"
    for g in GROUPS:
        for m in METHODS:
            fixed,sw = w.loc["fixed",g,m,"entire"],w.loc["switch",g,m,"post5"]
            f,s = d.loc["fixed",g,m],d.loc["switch",g,m]
            lines.append(f"|{g}|{NAMES[m]}|{fixed.mae_cm:.2f}|{f.weight_steady_ever:.1%}|{sw.mae_cm:.2f} / "
                         f"{sw.crps_cm:.2f}|{sw.coverage90:.1%} / {sw.width90_cm:.2f}|{s.recovery_rate:.1%} / {num(s.recovery_median_s)}|")
    lines += ["", "## 调权反应", "",
        "下表各比例以所有切换回合为分母。确认要求下降 0.10 并保持 0.10 s。起点过低也计入未确认，"
        "不能将持续低权重误判为快速响应。", "",
        "|人档|方法|目标权重 1 s 内确认|平滑权重 1 / 3 / 5 s 内确认|平滑权重起点过低 / 未确认（回合）|确认者中位延迟（s）|",
        "|---|---|---:|---:|---:|---:|"]
    for g in GROUPS:
        for m in METHODS:
            s = d.loc["switch",g,m]
            lines.append(f"|{g}|{NAMES[m]}|{s.target_by1s_rate:.1%}|{s.weight_by1s_rate:.1%} / {s.weight_by3s_rate:.1%} / "
                         f"{s.weight_by5s_rate:.1%}|{int(s.weight_ineligible)} / {int(s.weight_never)}|{num(s.weight_median_s)}|")
    lines += ["", "三档等权的切换响应如下，各格依次为发布后验标准差（cm）、决策目标权重、决策平滑权重。"
              "同一次转移的决策只能使用上一帧已经发布的后验。", "",
              "|方法|切换前 1 s|切换后首秒|切换后前 5 s|","|---|---:|---:|---:|"]
    for m in METHODS:
        cells = []
        for name in ("pre1","post1","post5"):
            block = win[(win.task=="switch")&(win.method==m)&(win.window==name)]
            cells.append(f"{block.posterior_sd_cm.mean():.2f} / {block.target_weight.mean():.3f} / {block.weight.mean():.3f}")
        lines.append("|"+"|".join([NAMES[m],*cells])+"|")
    lines += ["", "## 配对比较与判断", "",
              "区间为 2,000 次整回合配对 bootstrap，按环境编号整组重采样，三档等权。差值为左列方法减参考方法。", "",
              "|比较|切换后 5 s MAE 差值（cm）|固定全程 MAE 差值（cm）|稳定误报率差值（百分点）|",
              "|---|---:|---:|---:|"]
    all_d = diffs[diffs.group=="equal_groups"].set_index(["task","window","metric","method","reference"])
    def difference(task,window,metric,a,b,scale=1):
        r = all_d.loc[task,window,metric,a,b]
        return f"{r.difference*scale:+.2f} [{r.ci_low*scale:+.2f}, {r.ci_high*scale:+.2f}]"
    for a,b in PAIRS:
        lines.append("|"+"|".join([NAMES[a]+" − "+NAMES[b],difference("switch","post5","mae_cm",a,b),
            difference("fixed","entire","mae_cm",a,b),difference("fixed","events","weight_steady_ever",a,b,100)])+"|")
    lines += ["", "各方法相对原估计器的留出结果如下。"]
    qualified = []
    faster_weight = []
    for m in ("window","changepoint"):
        early = all_d.loc["switch","post5","mae_cm",m,"original"]
        fixed = all_d.loc["fixed","entire","mae_cm",m,"original"].difference
        alarm = all_d.loc["fixed","events","weight_steady_ever",m,"original"].difference
        confirmation = all_d.loc["switch","events","weight_by3s",m,"original"]
        confirmed = confirmation.difference
        recovery = all_d.loc["switch","events","recovered",m,"original"].difference
        if confirmation.ci_low>0:
            faster_weight.append(NAMES[m])
        if early.ci_high<0 and fixed<=.5 and alarm<=.05:
            qualified.append(NAMES[m])
        lines += ["",f"- {NAMES[m]}的切换早期 MAE 差值为 {early.difference:+.2f} cm，"
                     f"估计恢复率变化 {100*recovery:+.1f} 个百分点。3 s 内平滑权重回落确认率变化 {100*confirmed:+.1f} 个百分点"
                     f"（配对区间 [{100*confirmation.ci_low:+.1f}, {100*confirmation.ci_high:+.1f}]）。"
                     f"固定任务 MAE 差值为 {fixed:+.2f} cm，稳定期误报率差值为 {100*alarm:+.1f} 个百分点。"]
    lines += ["", ("在 3 s 内平滑权重回落确认率上，相对原估计器的配对区间高于零的方法为"+"、".join(faster_weight)+"。") if faster_weight
              else "三秒内平滑权重回落确认率的配对区间均未显示相对原估计器的一致增益。",
              ("以改善切换早期目标估计、控制固定目标退化为目标，建议优先进入新闭环仿真的方法为"+"、".join(qualified)+"。") if qualified else
              "按早期误差区间低于零且固定任务两项代价在预设容限内的筛选口径，本轮没有方法同时达标。",
              "这一判断针对单 seed、固定 20 s 跳变的 raw 采集轨迹。新权重不会改变回放中的球和人的动作，闭环跟踪效果仍需另行验证。", "",
              "[逐回合数据](episodes.csv) · [窗口指标](windows.csv) · [事件及分母](diagnostics.csv) · "
              "[配对差值与区间](contrasts.csv) · [切换响应图](switch_traces.png)"]
    (folder/"report_zh.md").write_text("\n".join(lines)+"\n")


def report(out):
    manifest = read(out/"protocol/sources.yaml")
    verify_selection(out,manifest)
    for cell in CELLS:
        folder = out/"inputs"/cell
        if any(digest(folder/name) != sha for name,sha in read(folder/"sha256.yaml").items()):
            raise ValueError(f"Changed input view: {cell}")
    for name,sha in manifest["runtime"].items():
        if digest(out/"protocol/source"/name) != sha:
            raise ValueError(f"Frozen runtime snapshot differs: {name}")
    selection = read(out/"protocol/selection.yaml")
    folder = out/"comparison"
    folder.mkdir(exist_ok=True)
    methods = list(selection["methods"].items())
    e,w,c = collect(out,manifest,"evaluate",methods,curves=True)
    expected = len(manifest["split"]["evaluate"])*len(CELLS)
    if (e.groupby("method").size()!=expected).any() or e.duplicated(["group","task","method","env_id"]).any():
        raise ValueError("Incomplete holdout cohort")
    diag = episode_diagnostics(e)
    grouping = ["task","group","method","window"]
    win = w.groupby(grouping).agg(episodes=("env_id","count"),samples=("samples","sum"),
        **{k:(k,"mean") for k in w.columns[w.columns.get_loc("samples")+1:]}).reset_index()
    diffs = paired_contrasts(e,w,manifest["protocol"])
    for frame,name in [(e,"episodes"),(w,"episode_windows"),(win,"windows"),(diag,"diagnostics"),
                       (c,"curves"),(diffs,"contrasts")]:
        frame.to_csv(folder/f"{name}.csv",index=False)
    figures(folder,c,diag,diffs)
    write_markdown(folder,win,diag,diffs,selection,pd.read_csv(out/"development/candidates.csv"))
    errors = []
    for stage,ids in manifest["split"].items():
        for cell in CELLS:
            for i in ids:
                p = shard_path(out,stage,cell,i,"original",None).with_suffix(".yaml")
                errors.append(read(p)["baseline_max_errors"])
    save(out/"protocol/completion.yaml",dict(status="complete",development_episodes=len(CELLS)*len(manifest["split"]["develop"]),
         holdout_episodes_per_method=expected,methods=len(methods),source_episodes_verified=len(errors),
         source_transitions=sum(len(manifest["split"]["develop"]+manifest["split"]["evaluate"]) *
             (1800 if cell.startswith("fixed") else 2400) for cell in CELLS),
         holdout_transitions_per_method=int(e[e.method=="original"].steps.sum()),
         archive_audit_columns=["median_m","variance_m2","target_weight","applied_weight"],
         archive_audit_maxima=np.max(errors,axis=0).tolist(),selected_grid=selection["grid"],
         selected_methods=selection["methods"],report_source_sha256=digest(Path(__file__))))
    shutil.copy2(__file__,folder/"report.py")
    save(out/"protocol/software.yaml",dict(python=platform.python_version(),
         packages={name:version(name) for name in ("numpy","scipy","numba","pandas","matplotlib","PyYAML")},
         orchestration_sha256=digest(PACKAGE/"__main__.py")))
    shutil.copy2(PACKAGE/"__main__.py",out/"protocol/source/cli.py")
    print(f"Held-out report: {folder/'report_zh.md'}",flush=True)
