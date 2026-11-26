"""Independent archive replay, episode-level uncertainty, and Chinese reports."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..config import read_yaml, digest
from ..reporting import write_csv
from .belief import ContinuousBelief, DirectionModel
from .calibration import read_events, write_json
from .config import GROUPS, STRATEGIES
from .numerics import NumericalConfig
from .selection import VisitModel


def replay_run(directory: Path):
    resolved, model = read_yaml(directory / "resolved_config.yaml"), read_yaml(directory / "model.yaml")
    direction, visits = DirectionModel(**model["direction"]), VisitModel(**model["visit"])
    beliefs, accepted, checks, max_error = {}, set(), 0, 0.
    for event in read_events(directory / "query_events.jsonl"):
        i = event["env_id"]
        if i not in beliefs:
            beliefs[i] = ContinuousBelief(direction, NumericalConfig(**resolved["numerics"]),
                                          temperature=resolved["control"]["temperature"])
        b = beliefs[i]
        if event["kind"] == "query_start":
            for candidate in event["candidates"]:
                info = b.information(candidate["query"])
                a, c = visits.predict(candidate["distance"], candidate["reversal"])
                error = abs(a * info["information_nats"] / c - candidate["score"])
                max_error = max(max_error, error)
                if error > 1e-7:
                    raise ValueError("Archived information score failed independent replay")
                checks += 1
        elif event["kind"] == "query_end":
            if event.get("updated"):
                key = (i, event["episode_id"], event["query_id"])
                if key in accepted:
                    raise ValueError("Duplicate query evidence in archive")
                accepted.add(key)
                b.update(event["position"], event["answer"])
                if len(b.history) != event["update_id"]:
                    raise ValueError("Nonsequential posterior updates")
            if "posterior" in event:
                error = float(np.max(np.abs(np.array(b.summary["quantiles"]) - event["posterior"]["quantiles"])))
                max_error = max(max_error, error)
                if error > 1e-5:
                    raise ValueError("Posterior quantile replay failed")
        elif event["kind"] == "episode_end":
            archived = event["reconstruction"]
            if archived["history"] != b.archive()["history"]:
                raise ValueError("Terminal reconstruction lost accepted evidence")
    return {"passed": True, "accepted_updates": len(accepted), "candidate_scores_checked": checks,
            "maximum_replay_error": max_error, "events_sha256": digest(directory / "query_events.jsonl")}


def episode_metrics(directory: Path):
    cfg = read_yaml(directory / "resolved_config.yaml")
    n, dt = cfg["environment"]["env"]["num_envs"], cfg["step_dt"]
    horizon = cfg["environment"]["env"]["episode_length_s"]
    events = read_events(directory / "query_events.jsonl")
    keys = ("sample_valid", "episode_id", "terminated", "truncated", "estimate_time_s", "estimate", "step_pb", "step_pg",
            "active_lower", "active_upper", "active_localized", "active_update_id", "observations",
            "policy_act_wall_time", "estimator_wall_time", "decision_wall_time")
    with np.load(directory / "rollout.npz", allow_pickle=False) as data:
        arrays = {key: data[key] for key in keys}
    rows = []
    frame_count = max(1, int(round(1 / dt)))
    for i in range(n):
        valid = arrays["sample_valid"][:, i] & (arrays["episode_id"][:, i] == 0)
        ids = np.flatnonzero(valid)
        row = {"env_id": i, "strategy": cfg["strategy"], "group": cfg["human_group"], "observed_frames": len(ids)}
        if not len(ids):
            raise ValueError("Missing initial-cohort environment")
        t = arrays["estimate_time_s"][ids, i]
        p, g = arrays["step_pb"][ids, i], arrays["step_pg"][ids, i]
        error = np.abs(p - g)
        early = bool(arrays["terminated"][ids, i].any())
        full = bool(not early and arrays["truncated"][ids[-1], i] and t[-1] >= horizon - dt - 1e-6)
        row.update(early_termination=float(early), completed_full_horizon=float(full),
                   observed_seconds=float(t[-1]), true_goal=float(g[0]), initial_position=float(arrays["observations"][0, i, 0]))
        for second in (30, 60):
            match = np.flatnonzero(np.abs(t - second) < dt / 2)
            j = int(ids[match[-1]]) if len(match) else None
            values = {"estimate_error": abs(float(arrays["estimate"][j, i] - arrays["step_pg"][j, i])) if j is not None else np.nan,
                      "ball_error": abs(float(arrays["step_pb"][j, i] - arrays["step_pg"][j, i])) if j is not None else np.nan,
                      "coverage95": float(arrays["active_lower"][j, i] <= arrays["step_pg"][j, i] <= arrays["active_upper"][j, i]) if j is not None else np.nan,
                      "width95": float(arrays["active_upper"][j, i] - arrays["active_lower"][j, i]) if j is not None else np.nan}
            row.update({f"{key}_{second}s": value for key, value in values.items()})
        for radius, label in ((.01, "1cm"), (.02, "2cm")):
            hit = np.convolve((error <= radius).astype(int), np.ones(frame_count, dtype=int), mode="valid") if len(error) >= frame_count else np.array([])
            positions = np.flatnonzero(hit == frame_count)
            row[f"final_1s_success_{label}"] = float(full and len(hit) > 0 and hit[-1] == frame_count)
            row[f"first_sustained_{label}_seconds"] = float(t[positions[0] + frame_count - 1]) if len(positions) else np.nan
        row["last5s_ball_mae"] = float(error[t > horizon - 5 + 1e-9].mean()) if full else np.nan
        row["last5s_ball_max"] = float(error[t > horizon - 5 + 1e-9].max()) if full else np.nan
        selected = [e for e in events if e["env_id"] == i]
        attempts = [e for e in selected if e["kind"] == "query_end"]
        uncensored = [e for e in attempts if not e["censored"]]
        answers = [e for e in uncensored if e["reason"] == "answered"]
        holds = [e for e in selected if e["kind"] == "hold_enter"]
        declarations = [e for e in selected if e["kind"] == "model_convergence"]
        false_declarations = [e for e in declarations if abs(e["posterior"]["median"] - g[0]) > .01]
        row.update(query_count=float(sum(e["kind"] == "query_start" for e in selected)),
                   answer_rate=len(answers) / len(uncensored) if uncensored else np.nan,
                   timeout_rate=sum(e["reason"] == "timeout" for e in uncensored) / len(uncensored) if uncensored else np.nan,
                   mean_visit_seconds=float(np.mean([e["duration"] for e in uncensored])) if uncensored else np.nan,
                   model_convergence=float(bool(declarations)), hold_reached=float(bool(holds)),
                   false_model_convergence=float(bool(false_declarations)),
                   false_among_declared=float(bool(false_declarations)) if declarations else np.nan,
                   timeout_stop=float(any(e["kind"] == "timeout_stop" for e in selected)),
                   budget_end=float(any(e["kind"] == "query_budget_end" for e in selected)),
                   posterior_updates=float(arrays["active_update_id"][ids[-1], i]))
        rows.append(row)
    timing = {}
    for key in ("policy_act_wall_time", "estimator_wall_time", "decision_wall_time"):
        # Each row records one batched call, repeated over environment slots.
        value = arrays[key][:, 0]
        timing[key] = {"mean_seconds": float(np.mean(value)), "p95_seconds": float(np.quantile(value, .95)),
                       "max_seconds": float(value.max()), "batch_calls": len(value)}
    return rows, timing


def bootstrap(rows, replicates, seed):
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(rows), (replicates, len(rows)))
    metrics = {}
    for key in rows[0]:
        if key in ("env_id", "strategy", "group", "true_goal", "initial_position", "observed_frames"):
            continue
        value = np.array([r[key] for r in rows], dtype=float)
        finite = np.isfinite(value)
        if not finite.any():
            metrics[key] = {"mean": None, "lower95": None, "upper95": None, "valid_episodes": 0}
            continue
        numerator = np.where(finite, value, 0)[indices].sum(axis=1)
        count = finite[indices].sum(axis=1)
        boot = numerator[count > 0] / count[count > 0]
        metrics[key] = {"mean": float(value[finite].mean()), "lower95": float(np.quantile(boot, .025)),
                        "upper95": float(np.quantile(boot, .975)), "valid_episodes": int(finite.sum())}
    return metrics


def method_document(root, cfg, summary):
    stages = read_yaml(root / "manifest.yaml")["stages"]
    validation = root / "analysis/validation_tests.txt"
    verification = validation.read_text().strip().splitlines()[-1] if validation.exists() else "见 analysis/validation.json 与各 smoke/validation.json。"
    text = f"""# 连续后验主动概率方向反馈：方法与使用

本目录是独立实验；没有加入 comprehensive，也没有修改 docs/online_human_intent_control.md。
实验状态以 manifest.yaml 和各 run_status.yaml 为准；当前已生成正式结果条件数：{len(summary)}。

## 模型与连续数值实现

真实目标 g 的先验为 [0, 0.7] m 上的均匀密度。查询 q 的执行范围为 [0.05, 0.65] m。
反馈窗口实际球位置均值为 x，人端竖直速度均值为 h；h < -0.002 时 Y=+1，h > 0.002 时 Y=-1，其余无回答。
方向似然为 p+(g;x)=epsilon+(1-2 epsilon)*sigmoid((g-x-bias)/scale)。它以“稳定且明确回答”为条件；
无回答、失稳、超时和删失均不提供目标证据。工作后验正比于 uniform(g)*exp(0.5*sum(log L_j(g)))。
冻结模型在 calibration/frozen_model.yaml；smoke 使用 initial_model.yaml。

belief.py 保存有序 (x,Y) 历史，从原始先验重建 log 密度；不会反复乘入旧证据，不截断尾部。
numerics.py 使用 float64、16/32 阶 Gauss–Legendre、16 个初始面板、相对/绝对容差 1e-8/1e-10。
误差同时检查高低阶积分差和插值 L1 差；信息评分的所有积分通道也接受相同检查。
首轮预算 256 面板，失败仅以 1024 面板重试一次；仍失败则保存诊断并报错。
连续 CDF 由面板内 Legendre 多项式积分得到，分位数采用 Brent 连续求根（坐标容差 1e-7 m）。
数值节点不是目标假设；后验没有固定概率格点。数值容差不等于统计定位精度。

## 状态机、参考和反馈边界

SELECT → WAIT_STABLE → COLLECT → UPDATE → SELECT。SET_TARGET 合并在下一次 act 的 prepare 中执行：
直接替换机器人所有 pg/pg_*，vg/vg_* 全部置零。没有参考平滑、变化率限制或相邻查询最大位移限制。
环境真实目标不变。NMPC、人运动补偿、执行器响应和延迟预测沿用原配置，控制权重恒为 1。
查询切换只重置采样缓存，保留增量命令与延迟队列，并逐帧核查实际命令。

稳定 0.5 s 内必须同时满足：最大跟踪误差 5 mm、位置极差 5 mm、球速 0.02 m/s、梁角 2°、角速度 0.1 rad/s、
所有数据有限且对应动作没有 solver failure/fallback。随后下一帧才开始采集新的 0.5 s。
采集中失稳则整窗丢弃并重新等稳定；每次访问 10 s 总时限不重置；每次访问最多更新一次。
窗口按离散帧数 ceil(seconds/dt) 实现，区间为 (start,end]，两窗口无共享样本。
runner 的可选 observe_feedback 只传动作后 pb/vb/theta/omega/h、求解状态和有效掩码。
终止帧使用 infos[step] 的自动 reset 前快照，反馈消费及终止归档后才 reset policy；在线接口不接收真实目标或人的内部参数。

## 两种查询策略与停止规则

posterior_median 选择连续中位数；若离当前查询不足 5 mm，则交替探测中位数左右 2 cm 的可执行位置。
information_rate 候选为 10/25/50/75/90% 分位数和中位数 ±2 cm，限执行范围、去重并排除距当前查询不足 5 mm。
I(q)=H(P+)−E[H(p+)]，S(q)=a(q)I(q)/c(q)，信息单位 nats。
回答可用率为正则 logistic（非截距 L2=0.001），总访问耗时为非负最小二乘、预测限 1–10 s。
输入只有移动距离和是否相对上一非零移动反转；不使用真实目标距离或参考速度假设。
评分相同先选较短移动，再选较小坐标。该评分是条件工作模型下的启发式。

正式策略超时后查询当前位置与失败查询的中点；连续三次超时保持当前球位置并标为未定位。
完整窗口（包括无回答）清除连续超时计数。P(|g-median|≤0.01)≥0.95 且中位数可执行时，
控制到中位数并稳定 1 s，进入暂时 HOLD；HOLD 不更新同点后验。
四个连续不重叠 0.5 s 窗口同向明确回答则撤销定位，强制左右两个不同位置探测后再允许判断收敛。
第 50 s 取消未完成窗口，冻结中位数并控制至 60 s；仅执行目标裁剪，估计不裁剪。
连续超时停止保持原位置，优先于 50 s 的最终参考。预算结束不是收敛。

## 标定、种子与数据划分

历史六个归档重提取每回合首次完整新鲜窗口（即使无回答）；激活后 10 s 截止。未激活及未完成回合保留为删失。
相关来源同 env_id 固定分在同一侧，历史 350/150 训练/诊断；splits.json 保存具体 ID。
主动标定三个行为组各 30 首回合，每组预定 20/10 训练/留出。
预设序列为 [0.35,0.33,0.38,0.28,0.48,0.18,0.05,0.65,0.35]，每组前半原序列、后半关于 0.35 镜像；
完成后循环序列，剩余不足 10 s 不再启动。标定不使用后验、真实目标或反馈正确性选点，也不使用中点恢复。
方向模型训练中历史/主动来源各半权重，来源内部行为组等权、回合等权；每回合回答内部等权。
epsilon∈[0.01,0.49]，scale∈[0.002,0.35]，bias∈[-0.10,0.10]，单次有界 L-BFGS-B 拟合，不做超参数搜索。
可用率和耗时最终仅用主动训练访问；回合时限造成的删失不当作完整失败。
留出数据报告 log loss/Brier/回答率，以及距离、侧别、行为组可靠性，不参与参数选择。
阶段与组别种子由 SeedSequence([20261119,stage_id,group_id]) 派生；正式两策略同组共享初始种子，
analysis/initial_conditions.json 检查初始位置和目标，不声称全过程噪声配对。

## 运行与恢复

在仓库根目录、已配置 Isaac Lab / acados 的 Python 环境下：

```bash
python scripts/active_directional_intent_control.py all --validate-only
python scripts/active_directional_intent_control.py all --run-root {root.relative_to(root.parents[2]) if False else 'online_human_intent_control/results/' + root.name}
python scripts/active_directional_intent_control.py summarize --run-root online_human_intent_control/results/{root.name}
```

也可依次运行 prepare、smoke、calibrate、evaluate、summarize。prepare/validate-only/summarize 不启动 Isaac。
smoke 仅 middle + information_rate，2 环境、20 s、初始球 0.10 m、首次直接目标 0.35 m。
calibrate 为 90 首回合；evaluate 为 2 策略 × 3 组 × 500 首回合，所有条件在独立进程顺序运行。
若进程失败，原产物保留；加 --retry-failed 后移入 failed_attempts 再重跑同条件。
完成条件的模型、配置或源代码哈希改变时拒绝复用，正式运行必须匹配 freeze.yaml。
运行机器需要可访问的 NVIDIA GPU；沙箱环境可能需在允许 GPU 和 Isaac 缓存写入的环境运行。

## 输出、重建、指标与限制

rollout.npz 保存逐帧测量、真实目标（仅评价）、机器人查询、动作、状态、后验摘要、样本有效性和计算耗时。
policy_* 为动作前；step_* 和 active_* 为动作后。episode_id=0 且 sample_valid 才属于首回合。
query_events.jsonl 保存查询开始/结束、x、h、Y、窗口时间、候选评分、更新编号、失稳原因、数值误差与状态变化。
episode_end.reconstruction 保存原先验、冻结模型、lambda、数值配置、有序有效反馈历史。
summarize 从这些记录独立重建后验和候选评分；不需要保存或读取固定密度格点。
原始 NPZ 和事件保留重算所需数据；密度绘图采样仅用于显示。

30/60 s 指标仅使用该时刻有有效样本的回合并报告数量，不补零；最终 1 s 的 1/2 cm 成功率以全部 500 为分母，
提前终止为失败。完整回合末 5 s 指标排除未完成回合。首次持续达标时间指完整连续 1 s 达标窗口的结束时刻。
置信区间采用整回合 bootstrap（{cfg['experiment']['bootstrap_replicates']} 次），不把相关窗口当独立样本。
模型收敛、进入 HOLD、查询预算结束、连续超时停止分别报告。误宣布收敛指触发模型判据时中位数离真实目标超过 1 cm。
计算时间按一次批处理计算，不把重复写入各环境的批耗时相加。

验证记录：{verification}
温度似然和相关人反馈可能导致失准，95% 区间必须看实测覆盖率；行为模型仍可能失配。
当前模型条件于“稳定且回答”，信息评分用边际可用率近似，没有把状态依赖的沉默作为目标证据。
固定目标、单一仿真人模型和有限时间结果不构成真实人实验或普遍收敛保证。
"""
    (root / "method_and_usage_zh.md").write_text(text, encoding="utf-8")


def summarize(root, cfg):
    output = root / "analysis"
    output.mkdir(exist_ok=True)
    summaries, all_rows, validations, initial = [], [], {}, {}
    for strategy in STRATEGIES:
        for group in GROUPS:
            directory = root / "runs" / f"{strategy}__{group}"
            if not (directory / "run_status.yaml").exists() or read_yaml(directory / "run_status.yaml")["status"] != "complete":
                continue
            print(f"[summarize] replay {strategy}/{group}", flush=True)
            validations[directory.name] = replay_run(directory)
            rows, timing = episode_metrics(directory)
            all_rows.extend(rows)
            summary = {"strategy": strategy, "group": group, "episodes": len(rows), "timing": timing,
                       "metrics": bootstrap(rows, cfg["experiment"]["bootstrap_replicates"], cfg["seed"])}
            summaries.append(summary)
            initial[directory.name] = [(r["initial_position"], r["true_goal"]) for r in rows]
    write_csv(all_rows, output / "episode_metrics.csv")
    write_json(output / "metrics.json", summaries)
    write_json(output / "validation.json", validations)
    pairing = {g: {"both_present": all(f"{s}__{g}" in initial for s in STRATEGIES), "initial_conditions_identical":
                   bool(np.array_equal(initial.get(f"posterior_median__{g}"), initial.get(f"information_rate__{g}")))
                   if all(f"{s}__{g}" in initial for s in STRATEGIES) else None} for g in GROUPS}
    write_json(output / "initial_conditions.json", pairing)
    def value(row, key, scale=1):
        item = row["metrics"][key]
        return "无有效样本" if item["mean"] is None else f"{scale * item['mean']:.3f} [{scale * item['lower95']:.3f}, {scale * item['upper95']:.3f}] (n={item['valid_episodes']})"
    lines = ["# 连续后验主动方向反馈实验结果", "", f"正式结果：{len(summaries)}/6 条件。状态见 manifest.yaml。所有区间为整回合 bootstrap 95% 区间。", "",
             "|策略|行为组|60 s 估计 MAE (cm)|60 s 球 MAE (cm)|95% 覆盖率|末 1 s / 1 cm 成功率|末 1 s / 2 cm 成功率|", "|---|---|---|---|---|---|---|"]
    for row in summaries:
        lines.append(f"|{row['strategy']}|{row['group']}|{value(row,'estimate_error_60s',100)}|{value(row,'ball_error_60s',100)}|{value(row,'coverage95_60s')}|{value(row,'final_1s_success_1cm')}|{value(row,'final_1s_success_2cm')}|")
    lines += ["", "完整的 30/60 s 指标、区间宽度、误宣布收敛率、首次持续达标时间、末 5 s 误差、查询可用率/耗时/超时率、提前终止率及批计算耗时见 analysis/metrics.json；逐回合数值见 episode_metrics.csv。", "",
              "成功率分母包含全部首回合，提前终止计失败；时刻指标只统计实际存在的样本。查询预算耗尽不表示收敛。", "",
              "## 标定与验证", ""]
    for name in ("initial_model.yaml", "frozen_model.yaml"):
        path = root / "calibration" / name
        if path.exists():
            model = read_yaml(path)
            lines.append(f"- {name}: epsilon={model['direction']['epsilon']:.6g}, scale={model['direction']['scale']:.6g} m, bias={model['direction']['bias']:.6g} m；训练回答数 {model['fit']['training_answers']}。")
    lines += ["", "训练/留出可靠性见 calibration/*_diagnostics.json。留出数据不参与拟合；后验覆盖率是独立的校准检验。", "",
              "analysis/validation.json 检查每条有效反馈只计一次、终止历史完整以及候选信息评分可复算。数值单元验证记录见 analysis/validation_tests.txt。", "",
              "## 解释限制", "", "模型是带温度的工作后验；小数值积分误差不意味着高意图精度。强相关反馈、查询造成的行为变化和条件回答模型失配都可能影响覆盖率与收敛判断。", "",
              "本轮仅比较两种查询选择策略，没有比较 raw 速度权重，也没有接入 comprehensive。方法、接口和命令见 method_and_usage_zh.md。"]
    (root / "report_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    method_document(root, cfg, summaries)
    return summaries
