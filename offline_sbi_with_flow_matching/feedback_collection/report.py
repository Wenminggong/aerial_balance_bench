"""Audit the archived raw transitions and report conditional behavior coverage."""
from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import pandas as pd
import yaml

from offline_sbi_with_flow_matching.protocol import dump_json, write_text
from refine_offline_human_intent_estimation.data.core import load_dataset, sha256
from .archive import check_schema, episode_index, verified
from .protocol import ARCHIVE, BANDS, DT, FIT, GROUPS, N, OBS, PARAMS, REPO, STEPS, read_csv, rng_for


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit_manifest(table):
    require(len(table) == N*12 and table.uid.is_unique and set(table.group) == set(GROUPS), "Invalid cohort")
    require(table.groupby("base_id").split.nunique().max() == 1, "Family leakage")
    bank = read_csv(FIT / "near_optimal_parameters.csv.gz")
    bank = bank[(bank.source == "logged") & (bank.model == "feedback_startup")]
    for i, name in enumerate(GROUPS, 1):
        r = table[table.group == name].reset_index(drop=True)
        require(r.split.value_counts().to_dict() == {"train":1600, "validation":200, "test":200},
                f"{name}: partition allocation")
        np.testing.assert_array_equal(r.env_id, np.arange(N))
        for col, stream, lo, hi in (("goal_m", 2, .10, .60), ("initial_pb_m", 3, .05, .65)):
            np.testing.assert_array_equal(r[col], rng_for(i, stream).uniform(lo, hi, N).astype("float32"))
            require(r[col].between(lo, hi).all(), f"{name}: {col} bounds")
        if i not in (3, 4):
            pairs = r.groupby("pair_id")
            require(len(pairs) == 1000 and (pairs.size() == 2).all(), f"{name}: incomplete pairs")
            require((pairs.bias.sum() == 0).all() and (r.bias != 0).all(), f"{name}: mirror")
            require((pairs[[p for p in PARAMS if p != "bias"]].nunique() == 1).all().all(),
                    f"{name}: mirror parameters differ")
        if i <= 2:
            fitted = bank[bank.group == ("zero_action" if i == 1 else "zero_action_mj")].drop_duplicates(PARAMS)
            original = r[r.direction == "original"]
            require(set(original.source_row) == set(fitted.index), f"{name}: archive coverage")
            np.testing.assert_array_equal(original[PARAMS].to_numpy(), fitted.loc[original.source_row, PARAMS].to_numpy())
            require(r.representative.any() and r[r.representative].split.eq("train").all(), f"{name}: representative")
            continue
        band = (i-3)//2
        lo, hi = BANDS[band]
        if band == 0:
            require((r.bias == 0).all() and r.base_id.is_unique, f"{name}: exact zeros")
        else:
            require(((r.bias.abs() > lo) & (r.bias.abs() <= hi)).all(), f"{name}: bias interval")
        if band == 1:
            require((r.bias.abs() <= .0001).sum() == 1000, f"{name}: near-zero sub-quota")
        if i % 2:
            require(r.kp.between(-.035, .06).all() and (r.kp < 0).sum() == 200 and (r.kp == 0).sum() == 200,
                    f"{name}: low feedback")
        else:
            require(((r.kp > .06) & (r.kp <= .35)).all() and (r.kp > .22).sum() == 1000, f"{name}: high feedback")
        require(r.kv.between(0,1).all() and r.ktheta.between(-2.4,0).all(), f"{name}: state gains")
        require(r.delay_frames.between(0,48).all() and (r.delay_frames % 1 == 0).all()
                and r.tau_s.between(0,1.2).all() and r.startup_s.between(0,4).all(), f"{name}: time bounds")
        modes = (r.delay_frames > 0).astype(int) + 2*(r.tau_s > 0).astype(int)
        for j, expected in enumerate((200,200,200,1400)):
            subset = r[modes == j]
            require(len(subset) == expected and (subset.startup_s == 0).sum() == 50, f"{name}: timing {j}")


def check_feedback(raw, rows, lengths):
    """Recompute three logged servo stages on representative and boundary slots."""
    ids = np.unique(np.r_[np.linspace(0, len(rows)-1, min(16,len(rows)), dtype=int),
                         rows.delay_frames.argmax(), rows.bias.argmax(), rows.bias.argmin(), rows.kp.argmax()])
    r = rows.iloc[ids]
    obs = raw["observations"][:, ids]
    nt, n = obs.shape[:2]
    t = np.arange(nt)[:, None]*DT
    ta = r.startup_s.to_numpy()
    ramp = np.ones((nt, n))
    pos = ta > 0
    ramp[:, pos] = -np.expm1(-t/ta[pos])
    u = ramp*(r.kp.to_numpy()*(obs[:,:,0]-obs[:,:,9]) + r.kv.to_numpy()*obs[:,:,1]
              + r.ktheta.to_numpy()*obs[:,:,3] + r.bias.to_numpy())
    d = u[np.maximum(np.arange(nt)[:,None]-r.delay_frames.to_numpy(), 0), np.arange(n)]
    alpha = np.ones(n)
    tau = r.tau_s.to_numpy()
    alpha[tau > 0] = -np.expm1(-DT/tau[tau > 0])
    f = np.empty_like(u)
    last = np.zeros(n)
    for k in range(nt):
        last = last + alpha*(d[k]-last)
        f[k] = last
    valid = np.arange(nt)[:,None] < lengths[ids]
    error = max(float(np.max(np.abs(raw[key][:,ids][valid]-ref[valid])))
                for key, ref in (("step_human_feedback_ramped_z",u), ("step_human_feedback_delayed_z",d),
                                 ("step_human_feedback_filtered_z",f), ("step_human_target_vel_z",f)))
    require(error < 1e-5, f"Feedback recurrence error {error} m/s")
    return error


def summarize_group(folder, m, rows):
    receipt = verified(folder, m)
    require(receipt["group"] == folder.name and receipt["formal_count"] == N, f"{folder}: group receipt")
    check_schema(folder/"rollout.npz", m["schema"], STEPS, N)
    for filename in ("summary.csv", "hover_episodes.csv"):
        expected = set(pd.read_csv(ARCHIVE/filename, nrows=0).columns)
        actual = set(pd.read_csv(folder/filename, nrows=0).columns)
        require(expected <= actual, f"{folder}/{filename}: missing legacy columns")
    for filename in ("resolved_run.yaml", "hover_summary.yaml"):
        expected = yaml.safe_load((ARCHIVE/filename).read_text())
        actual = yaml.safe_load((folder/filename).read_text())
        require(expected.keys() <= actual.keys(), f"{folder}/{filename}: missing legacy keys")
    with np.load(folder/"rollout.npz", allow_pickle=False) as archive:
        require(archive["observation_fields"].tolist() == OBS, "Observation order")
        check = episode_index(archive, rows, STEPS)
        replay = check_feedback(archive, rows, check.length_steps.to_numpy())
        field_count = len(archive.files)
    stored = read_csv(folder/"episodes.csv")
    # CSV serializes float32 measurements to their shortest round-trippable
    # decimal. Compare them at the sensor precision used by the raw rollout.
    for column in check.select_dtypes(include=[np.float32]):
        stored[column] = stored[column].astype("float32")
    pd.testing.assert_frame_equal(check, stored, check_dtype=False, check_exact=True)
    require(not ((~check.terminated & check.truncated) & (check.length_steps != STEPS)).any(),
            "Time limit before the 1,800th control step")
    episodes, legacy = load_dataset(folder)
    primary = [e for e in episodes if e.episode_id == 0]
    require(len(primary) == N and [len(e.values) for e in primary] == check.length_steps.tolist(),
            "Legacy reader does not reconstruct formal episode lengths")
    late = check.late_bias_m.dropna() * 100
    return check, dict(group=folder.name, episodes=N, timeout=int((~check.terminated & check.truncated).sum()),
        physical_terminal=int(check.terminated.sum()), early_end=int((check.length_steps < STEPS).sum()),
        theta_flag=int(check.termination_theta.sum()), ball_flag=int(check.termination_ball.sum()),
        task_flag=int(check.termination_task.sum()), raw_segments=legacy["episodes"],
        valid_late=len(late), late_bias_cm=late.mean(), late_mae_cm=check.late_mae_m.mean()*100,
        negative_beyond_1cm=int((late < -1).sum()), within_1cm=int(late.abs().le(1).sum()),
        positive_beyond_1cm=int((late > 1).sum()), early_rms_cm_s=check.early_hand_rms_m_s.mean()*100,
        reversals=check.early_reversals.mean(), onset_s=check.onset_s.mean(),
        onset_censored=int(check.onset_censored.sum()), valid_early=int(check.onset_s.count()),
        goal_min_m=check.goal_m.min(), goal_max_m=check.goal_m.max(),
        p0_min_m=check.actual_initial_pb_m.min(), p0_max_m=check.actual_initial_pb_m.max(),
        formal_frames=int(check.length_steps.sum()), fields=field_count,
        logged_attempts=sum(1 for _ in (folder.parent/"console").glob(f"{folder.name}-*.log")),
        replay_max_m_s=replay, elapsed_s=receipt["elapsed_s"], bytes=(folder/"rollout.npz").stat().st_size)


def plots(root, all_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12,8), constrained_layout=True)
    axes[0,0].hist(all_rows.goal_m, bins=25, range=(.1,.6), label="Assigned goal", alpha=.8)
    axes[0,0].hist(all_rows.actual_initial_pb_m, bins=30, range=(.05,.65), label="Initial position", alpha=.45)
    axes[0,0].set(xlabel="Position along beam (m)", ylabel="Episodes")
    axes[0,0].legend()
    grouped = [all_rows[all_rows.group == name] for name in GROUPS]
    for ax, key, unit in ((axes[0,1],"late_bias_m","Mean signed ball error, 20–30 s (cm)"),
                          (axes[1,0],"early_hand_rms_m_s","Early hand speed RMS (cm/s)"),
                          (axes[1,1],"early_reversals","Early hand direction changes")):
        scale = 1 if key=="early_reversals" else 100
        ax.boxplot([g[key].dropna().to_numpy()*scale for g in grouped], showfliers=False)
        ax.set_xticks(range(1,13), GROUPS, rotation=45)
        ax.set_ylabel(unit)
        if key=="late_bias_m":
            ax.axhline(0, color="0.4", lw=1)
    fig.savefig(root/"coverage.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
    histograms = []
    for ax, key, edges, label in (
        (axes[0], "goal_m", np.linspace(.1, .6, 11), "Assigned goal (m)"),
        (axes[1], "actual_initial_pb_m", np.linspace(.05, .65, 11), "Initial ball position (m)"),
    ):
        counts = [np.histogram(group[key], bins=edges)[0] for group in grouped]
        for group, values in zip(GROUPS, counts):
            for lo, hi, value in zip(edges[:-1], edges[1:], values):
                histograms.append(dict(group=group, variable=key, low_m=lo, high_m=hi, episodes=value))
        grid = ax.pcolormesh(edges, np.arange(13), counts, shading="flat", vmin=140, vmax=260)
        ax.set_yticks(np.arange(12)+.5, GROUPS)
        ax.invert_yaxis()
        ax.set_xlabel(label)
    fig.colorbar(grid, ax=axes, label="Episodes per bin", extend="both")
    fig.savefig(root/"scenario_coverage.png", dpi=150)
    plt.close(fig)
    pd.DataFrame(histograms).to_csv(root/"scenario_histograms.csv", index=False)


def conditional_coverage(rows):
    records = []
    for name, group in rows.groupby("group"):
        start_error = (group.actual_initial_pb_m - group.goal_m).abs()
        goal_bins = pd.cut(group.goal_m, np.linspace(.1, .6, 6), include_lowest=True, labels=False)
        error_bins = pd.cut(start_error, [0, .1, .25, np.inf], include_lowest=True, labels=False)
        for (goal_bin, error_bin), cases in group.groupby([goal_bins, error_bins]):
            d = 100*cases.late_bias_m.dropna()
            records.append(dict(group=name, goal_low_m=.1+goal_bin*.1, goal_high_m=.2+goal_bin*.1,
                                initial_absolute_error_bin=("0–0.10","0.10–0.25",">0.25")[error_bin],
                                episodes=len(cases), late_available=len(d), late_mean_signed_cm=d.mean(),
                                negative_beyond_1cm=(d < -1).sum(), within_1cm=d.abs().le(1).sum(),
                                positive_beyond_1cm=(d > 1).sum()))
    return pd.DataFrame(records)


def audit(root, manifest):
    from .protocol import read_prepared
    _, table = read_prepared(root)
    audit_manifest(table)
    verified(root/"smoke", manifest)
    results, episodes = [], []
    for group in GROUPS:
        rows = table[table.group == group].reset_index(drop=True)
        checked, result = summarize_group(root/group, manifest, rows)
        results.append(result)
        episodes.append(checked)
        print(f"Audited {group}: {result['formal_frames']} valid frames", flush=True)
    summary = pd.DataFrame(results)
    all_rows = pd.concat(episodes, ignore_index=True)
    sources = [json.loads((root/group/"complete.json").read_text())["sources"] for group in GROUPS]
    require(all(s == sources[0] for s in sources), "Physics or physical worker changed between groups")
    with TemporaryDirectory(dir=root, prefix=".audit-") as temporary:
        staging = Path(temporary)
        write_report(staging, summary, all_rows)
        files = {p.name: sha256(p) for p in sorted(staging.iterdir())}
        receipt = dict(signature=manifest["signature"], formal_count=len(all_rows), groups=list(GROUPS),
                       completed_unix=time.time(), physical_sources=sources[0], files=files,
                       group_receipts={g: sha256(root/g/"complete.json") for g in GROUPS},
                       audit_software=dict(python=sys.version, numpy=np.__version__, pandas=pd.__version__,
                                           scipy=version("scipy"), matplotlib=version("matplotlib")),
                       audit_sources={str(p.relative_to(REPO)): sha256(p) for p in
                                      sorted(Path(__file__).parent.glob("*.py"))})
        for name in files:
            (staging/name).replace(root/name)
        dump_json(root/"audit.json", receipt)
    print(root/"collection_report.md")


def write_report(root, summary, all_rows):
    """Write machine-readable tables and the Chinese data collection report."""
    summary.to_csv(root/"groups.csv", index=False)
    all_rows.to_csv(root/"episodes.csv", index=False)
    plots(root, all_rows)
    conditional_coverage(all_rows).to_csv(root/"conditional_coverage.csv", index=False)
    bias = all_rows.late_bias_m.dropna()*100
    center = all_rows[all_rows.goal_m.between(.15,.55)].late_bias_m.dropna()*100
    blocks = []
    for lo, hi in ((1,3),(3,8),(8,15),(15,np.inf)):
        blocks.append(dict(magnitude_low_cm=lo, magnitude_high_cm=hi,
                           negative=int(((-center>lo)&(-center<=hi)).sum()),
                           positive=int(((center>lo)&(center<=hi)).sum())))
    pd.DataFrame(blocks).to_csv(root/"central_signed_coverage.csv", index=False)
    lines = ["# feedback_startup 仿真数据采集结果", "",
        f"共归档 {len(summary)} 组、{len(all_rows):,} 个正式回合和 {int(summary.formal_frames.sum()):,} 个有效控制步。"
        f"{int(summary.timeout.sum()):,} 条正常到时，{int(summary.physical_terminal.sum())} 条触发物理或任务终止，"
        f"其中 {int(summary.early_end.sum())} 条短于 30 s。每组均由旧读取器复读，原始归档中共有 {int(summary.raw_segments.sum()):,} 个片段。",
        "", f"目标实际跨度 {all_rows.actual_goal_m.min():.6f}–{all_rows.actual_goal_m.max():.6f} m，"
        f"首帧球位跨度 {all_rows.actual_initial_pb_m.min():.6f}–{all_rows.actual_initial_pb_m.max():.6f} m。"
        f"精确零手速偏置 {int((all_rows.bias==0).sum()):,} 条，非零且幅度不超过 0.10 cm/s 的有 "
        f"{int(((all_rows.bias.abs()>0)&(all_rows.bias.abs()<=.001)).sum()):,} 条。"
        f"各组保留全部 149 个历史字段和新增字段，单包 {int(summary.fields.min())} 个字段。"
        f"独立重算抽查槽位的反馈指令，最大绝对差 {summary.replay_max_m_s.max():.3g} m/s。",
        "", f"正式首段中，球出梁、梁角越限和跟踪误差越限标志分别出现 "
        f"{int(summary.ball_flag.sum()):,}、{int(summary.theta_flag.sum()):,}、{int(summary.task_flag.sum()):,} 次。"
        f"同一步可触发多个原因。缺少完整末 10 s 的有 {int(all_rows.late_bias_m.isna().sum()):,} 条，"
        "这些回合的有效前缀保存在归档中。下表的末段均值以对应组的完整窗口为分母。",
        "", "## 分组观测", "",
        "| 组 | 正常到时 | 末段有效 | 末段有符号误差 (cm) | 末段 MAE (cm) | 早期手速 RMS (cm/s) | 早期换向 | 启动时刻 (s，含截尾) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in summary.itertuples():
        lines.append(f"| {r.group} | {r.timeout} | {r.valid_late} | {r.late_bias_cm:.2f} | {r.late_mae_cm:.2f} | "
                     f"{r.early_rms_cm_s:.2f} | {r.reversals:.2f} | {r.onset_s:.2f} |")
    lines += ["", "![各组闭环行为分布](coverage.png)", "",
        "![每组独立随机目标和初始球位的分箱数量](scenario_coverage.png)", "",
        f"末 10 s 完整的 {len(bias):,} 条中，平均有符号误差小于 −1 cm 的有 {int((bias< -1).sum()):,} 条，"
        f"位于 ±1 cm 的有 {int((bias.abs()<=1).sum()):,} 条，大于 +1 cm 的有 {int((bias>1).sum()):,} 条。"
        "中部目标 0.15–0.55 m 的正负偏移幅度计数见[覆盖明细](central_signed_coverage.csv)。"
        "各符号的实际出现频率同时受目标、初态、模型参数和扰动影响。"
        "[分目标及初始误差统计](conditional_coverage.csv) · [逐组目标和初态直方图](scenario_histograms.csv)", "",
        "## 手速偏置与实际末段球位", "",
        "第一列表示给人模型设置的手速偏置。后三列统计每条轨迹末 10 s 的平均球位减指定目标，单位为 cm。"
        "缺少完整窗口的回合单列计数，其终止前轨迹仍可读取。", "",
        "| 手速偏置组（cm/s） | 正式回合 | 缺少完整末段 | 低于 −1 cm | ±1 cm 以内 | 高于 +1 cm |",
        "|---|---:|---:|---:|---:|---:|"]
    for label, members in (("A 拟合与镜像（G01）", ["G01"]), ("B 拟合与镜像（G02）", ["G02"]),
                           ("精确 0（G03–04）", ["G03", "G04"]), ("(0, 0.10] 幅度（G05–06）", ["G05", "G06"]),
                           ("(0.10, 0.40] 幅度（G07–08）", ["G07", "G08"]), ("(0.40, 1.20] 幅度（G09–10）", ["G09", "G10"]),
                           ("(1.20, 2.00] 幅度（G11–12）", ["G11", "G12"])):
        group = summary[summary.group.isin(members)]
        missing = group.episodes.sum() - group.valid_late.sum()
        lines.append(f"| {label} | {group.episodes.sum():,} | {missing:,} | {group.negative_beyond_1cm.sum():,} | "
                     f"{group.within_1cm.sum():,} | {group.positive_beyond_1cm.sum():,} |")
    lines += ["", "每组等额采集，表中频数反映设计的采样权重。真人中各类行为的占比尚待独立观测。", "",
        "## 归档与运行", "",
        f"12 个压缩轨迹包共 {summary.bytes.sum()/2**30:.2f} GiB。各组建场后至归档的实测耗时合计 "
        f"{summary.elapsed_s.sum()/60:.1f} min，单组范围 {summary.elapsed_s.min()/60:.1f}–{summary.elapsed_s.max()/60:.1f} min。"
        "组级校验和、逐项终止原因、每组存储和耗时均已归档。"
        "采集结论限于此次仿真行为覆盖，跨操作者的意图估计性能属于后续实验。", "",
        "[采集协议与读取示例](../../docs/feedback_startup_collection.md) · [逐组数据](groups.csv) · [正式轨迹索引](episodes.csv)"]
    retries = summary.loc[summary.logged_attempts > 1, ["group", "logged_attempts"]]
    if not retries.empty:
        details = "、".join(f"{r.group} 共启动 {r.logged_attempts} 次" for r in retries.itertuples())
        lines += ["", f"采集日志显示{details}。每组仅计入通过校验的归档，耗时统计取对应的成功尝试。"]
    write_text(root/"collection_report.md", "\n".join(lines)+"\n")
