"""Compare the original _03 training partition with the two physical zero-action recordings."""

from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.signal import welch

from .behavior_replay import Motion, fit_replays, pid_command
from .datasets import Prepared, real_trials
from .protocol import DT, GROUPS, REAL_GROUPS, REPO, ROOT, SOURCE_RUN, dump_json


CALIBRATION = ROOT / "results/sbi_03_fmcpe_calibration_v1"
OUT = ROOT / "results/sim03_real_behavior_gap"
KEY = ["group", "trial"]
WINDOWS = {"early": (0, 5), "late": (20, 30.01), "full": (0, 30.01)}
RNG_SEED = 2026


def rms(x):
    return float(np.sqrt(np.mean(x * x)))


def height_velocity(z, t):
    """Identical backward 6-frame position difference in both domains."""
    out = np.full(len(t), np.nan)
    out[6:] = (z[6:] - z[:-6]) / (t[6:] - t[:-6])
    return out


def onset(condition, t, horizon=5.0):
    count = np.convolve(condition[t <= horizon].astype(int), np.ones(6, dtype=int), mode="valid")
    starts = np.flatnonzero(count == 6)
    return float(t[starts[0]]) if len(starts) else horizon


def plant_slope(values, step=12):
    """Local tilt/ball-acceleration association while moving in the interior, over 0.2 s."""
    p, v, angle = values[:, :3].T
    mean_angle = np.convolve(np.sin(angle), np.ones(step) / step, mode="valid")[:-1]
    interior = (p > 0.075) & (p < 0.625)
    keep = np.convolve(interior.astype(int), np.ones(step + 1, int), mode="valid") == step + 1
    keep &= (np.abs(v[:-step]) > 0.02) & (v[:-step] * v[step:] > 0)
    if keep.sum() < 60 or np.std(mean_angle[keep]) < 0.002:
        return np.nan
    x = np.column_stack((mean_angle[keep], np.sign(v[:-step][keep]), v[:-step][keep], np.ones(keep.sum())))
    y = ((v[step:] - v[:-step]) / (step * DT))[keep]
    return float(np.linalg.lstsq(x, y, rcond=None)[0][0])


def describe(group, trial, goal, values, t, height, drone):
    # t, height include the initial sample. All response metrics use post-step observations.
    post = t[1:]
    pre_p, v, angle, p, hand = values.T
    e0 = pre_p[0] - goal
    nontrivial = abs(e0) >= 0.05
    delta = np.r_[0.0, np.diff(height)]
    derived = height_velocity(height, t)[1:]
    err = np.abs(p - goal)
    start = dict(
        group=group,
        trial=trial,
        goal=goal,
        p0=pre_p[0],
        initial_abs_error=abs(e0),
        v0=v[0],
        theta0=angle[0],
        out_of_range=not 0.05 <= pre_p[0] <= 0.65,
        hand_onset_cap5_s=onset(np.abs(hand) > 0.02, post),
        hand_onset_1cms=onset(np.abs(hand) > 0.01, post),
        hand_onset_3cms=onset(np.abs(hand) > 0.03, post),
        progress_2cm_cap5_s=onset(abs(e0) - err >= 0.02, post) if nontrivial else np.nan,
        directed_first_s_m=np.sign(e0) * delta[1:][post <= 1.000001].sum() if nontrivial else np.nan,
        plant_tilt_coefficient=plant_slope(values),
        plant_tilt_100ms=plant_slope(values, 6),
        plant_tilt_300ms=plant_slope(values, 18),
    )
    summary = []
    for window, (lo, hi) in WINDOWS.items():
        keep = (post > lo + 1e-8) & (post <= hi + 1e-8)
        y = hand[keep]
        measured = derived[keep & np.isfinite(derived)]
        freq, power = welch(y, fs=1 / DT, nperseg=min(240, len(y)))
        high = power[(freq >= 1.0) & (freq <= 8.0)].sum()
        fq, pos_power = welch(measured, fs=1 / DT, nperseg=min(240, len(measured)))
        high_from_position = pos_power[(fq >= 1.0) & (fq <= 8.0)].sum() / max(
            pos_power[(fq > 0) & (fq <= 8.0)].sum(), 1e-16
        )
        quiet = np.abs(y) < 0.01
        edges = np.diff(np.r_[False, quiet, False].astype(int))
        quiet_lengths = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
        selected = np.sign(y[np.abs(y) >= 0.02])
        subz = height[1:][keep]
        summary.append(
            dict(
                group=group,
                trial=trial,
                window=window,
                hand_rms=rms(y),
                hand_p95=np.quantile(np.abs(y), 0.95),
                hand_from_position_rms=rms(measured),
                quiet=quiet.mean(),
                sustained_quiet=quiet_lengths[quiet_lengths >= 15].sum() / len(y),
                reversals_per_s=np.count_nonzero(np.diff(selected)) / (keep.sum() * DT),
                hand_power_1_to_8_fraction=high / max(power[(freq > 0) & (freq <= 8.0)].sum(), 1e-16),
                position_power_1_to_8_fraction=high_from_position,
                hand_height_range=np.quantile(subz, 0.95) - np.quantile(subz, 0.05),
                drone_rms=rms(drone[keep]),
                ball_speed_rms=rms(v[keep]),
                angle_rms=rms(angle[keep]),
                ball_mae=err[keep].mean(),
                near_goal=(err[keep] < 0.03).mean(),
                at_rail=((p[keep] < 0.05) | (p[keep] > 0.65)).mean(),
                far_and_still=((np.abs(v[keep]) < 0.01) & (err[keep] > 0.1)).mean(),
            )
        )
    # Half-second bins use nominal frame indices with a common physical grid tolerance (<5 ms).
    bins = np.minimum(((np.arange(len(post))) // 30), 59)
    curve = np.stack(
        [
            np.bincount(bins, weights=a, minlength=60) / np.bincount(bins, minlength=60)
            for a in (np.abs(hand), err)
        ]
    )
    return start, summary, curve


def collect():
    data = Prepared.open(ROOT / "results" / SOURCE_RUN)
    real, audit = real_trials()
    ids = np.array(data.ids["train"])
    starts, summary, checks, sensors = [], [], [], []
    curves = {}
    versions = {"logged": [], "position_difference": []}
    sim_time = np.arange(data.features.shape[2] + 1) * DT
    for j, g in enumerate(GROUPS):
        path = REPO / "logs/human_behavior" / f"{g}_cooperative_human_random_target_03/rollout.npz"
        with np.load(path) as z:
            height, drone, command, measured = [
                z[k][:, ids].T
                for k in ("step_human_pos_z", "step_vrz", "step_human_target_vel_z", "step_human_vel_z")
            ]
            samples = ids[:: max(1, len(ids) // 8)][:8]
            drift = z["step_human_ou_drift_vel_z"][:, samples].T
            gains = {
                k: z["step_human_" + k][0, samples] for k in ("angle_kp", "vel_kp", "angle_ti", "angle_td")
            }
        for pos, eid in enumerate(ids):
            values = np.asarray(data.features[j, eid], dtype=float)
            h = np.r_[0.0, height[pos]]
            a, b, curve = describe(g, int(eid), float(data.goals[eid]), values, sim_time, h, drone[pos])
            starts.append(a)
            summary.extend(b)
            curves[g, int(eid)] = curve
            if eid in samples:
                i = int(np.flatnonzero(samples == eid)[0])
                replay = pid_command(
                    values,
                    float(data.goals[eid]),
                    h[:-1],
                    angle_kp=gains["angle_kp"][i],
                    velocity_kp=gains["vel_kp"][i],
                    ti=gains["angle_ti"][i],
                    td=gains["angle_td"][i],
                    drift=drift[i],
                )
                checks.append(
                    dict(
                        group=g,
                        trial=int(eid),
                        replay_rmse=rms(replay - command[pos]),
                        replay_max=np.abs(replay - command[pos]).max(),
                    )
                )
        command_error = np.sqrt(np.mean((measured - command) ** 2, axis=1))
        sensors.append(
            dict(
                group=g,
                trials=len(ids),
                command_joint_rmse_median=float(np.median(command_error)),
                command_joint_rmse_p95=float(np.quantile(command_error, 0.95)),
            )
        )
    for r in real:
        g, i = r.group, r.trial_id
        directory = Path(audit[g]["directory"])
        rec = audit[g]["trials"][i]
        path = directory / rec["trial_path"] / "samples.npz"
        with np.load(path) as z:
            t = np.r_[0.0, r.times]
            h, vz, raw, age, drone = [
                z[k]
                for k in (
                    "human_pos_z",
                    "human_vel_z",
                    "human_vel_z_raw",
                    "human_measurement_age_s",
                    "obs_vrz",
                )
            ]
            if not np.allclose(vz[1:], r.values[:, 4], rtol=1e-6, atol=1e-8):
                raise ValueError(f"Human channel alignment mismatch in {path}")
            if not all(np.isfinite(a).all() for a in (h, vz, raw, age, drone)):
                raise ValueError(f"Nonfinite physical channel in {path}")
            meta = json.loads(path.with_name("metadata.json").read_text())
            if (meta["control_mode"], meta["controller_type"]) != ("position_hold", "zero_action"):
                raise ValueError("Physical robot policy differs from position hold")
            age_summary = dict(
                age_median=float(np.median(age)),
                age_p95=float(np.quantile(age, 0.95)),
                age_max=float(age.max()),
                dt_median=float(np.median(np.diff(t))),
                age_over_50ms=int((age > 0.05).sum()),
                age_over_100ms=int((age > 0.10).sum()),
                repeated_time_resets=int(np.ptp(z["human_time_reset_count"])),
                rejected_during_trial=int(np.ptp(z["human_rejected_count"])),
            )
        diff = height_velocity(h, t)
        lag_corr = [np.corrcoef(vz[k:], raw[: len(raw) - k])[0, 1] for k in range(9)]
        start, tab, curve = describe(g, i, r.goal, r.values.astype(float), t, h, drone[1:])
        start["initial_hand_mps"] = vz[0]
        starts.append(start)
        summary.extend(tab)
        curves[g, i] = curve
        sensors.append(
            dict(
                group=g,
                trial=i,
                **age_summary,
                raw_speed_rms=rms(raw),
                logged_speed_rms=rms(vz),
                diff_speed_rms=rms(diff[6:]),
                log_diff_corr=np.corrcoef(diff[6:], vz[6:])[0, 1],
                raw_to_logged_peak_frames=int(np.argmax(lag_corr)),
            )
        )
        for name, y in (("logged", vz), ("position_difference", diff)):
            versions[name].append(
                Motion(
                    g,
                    i,
                    r.goal,
                    r.values[6:, :3].astype(float),
                    h[6:-1] - h[6],
                    r.times[6:],
                    float(y[6]),
                    y[7:].astype(float),
                )
            )
    checks = pd.DataFrame(checks)
    if not np.isfinite(checks.replay_rmse).all() or checks.replay_rmse.max() > 5e-5:
        raise ValueError(f"CPID command replay validation failed: {checks.replay_rmse.max()} m/s")
    return (
        data,
        audit,
        pd.DataFrame(starts),
        pd.DataFrame(summary),
        curves,
        pd.DataFrame(sensors),
        checks,
        versions,
    )


def match_pairs(starts, summary, curves):
    sim = starts[starts.group == GROUPS[0]]
    real = starts[starts.group.isin(REAL_GROUPS)]
    by_key = summary.set_index(["group", "window", "trial"]).sort_index()
    metrics = list(by_key.columns)
    selected, pairs, traces = [], [], []
    for r in real.itertuples():
        dg, dp = (sim.goal - r.goal).abs(), (sim.p0 - r.p0).abs()
        goals = dg <= 0.01
        for radius in (0.03, 0.05):
            idx = goals & (dp <= radius)
            subset = sim[idx]
            use = len(subset) > 0 and not r.out_of_range
            selected.append(
                dict(
                    group=r.group,
                    trial=r.trial,
                    goal=r.goal,
                    p0=r.p0,
                    outside=r.out_of_range,
                    radius=radius,
                    n_ids=len(subset),
                    used=use,
                    closest_p0=dp[goals].min(),
                    mean_abs_p0_gap=dp[idx].mean(),
                    mean_abs_goal_gap=dg[idx].mean(),
                    ids=" ".join(map(str, subset.trial)),
                )
            )
            if not use:
                continue
            for strength in GROUPS:
                for window in WINDOWS:
                    st = by_key.loc[(strength, window)].loc[subset.trial].mean()
                    obs = by_key.loc[(r.group, window, r.trial)]
                    for col in metrics:
                        pairs.append(
                            dict(
                                group=r.group,
                                trial=r.trial,
                                radius=radius,
                                strength=strength,
                                window=window,
                                metric=col,
                                real=obs[col],
                                simulation=st[col],
                            )
                        )
                s0 = starts[starts.group.eq(strength) & starts.trial.isin(subset.trial)]
                for k in (
                    "hand_onset_cap5_s",
                    "hand_onset_1cms",
                    "hand_onset_3cms",
                    "progress_2cm_cap5_s",
                    "directed_first_s_m",
                    "plant_tilt_coefficient",
                    "plant_tilt_100ms",
                    "plant_tilt_300ms",
                ):
                    pairs.append(
                        dict(
                            group=r.group,
                            trial=r.trial,
                            radius=radius,
                            strength=strength,
                            window="full" if k.startswith("plant_") else "start",
                            metric=k,
                            real=getattr(r, k),
                            simulation=s0[k].mean(),
                        )
                    )
            if radius == 0.03:
                sim_curve = np.mean([curves[s, i] for s in GROUPS for i in subset.trial], axis=0)
                for label, curve in (("real", curves[r.group, r.trial]), ("simulation", sim_curve)):
                    for k, (hand, err) in enumerate(curve.T):
                        traces.append(
                            dict(
                                group=r.group,
                                trial=r.trial,
                                domain=label,
                                time_s=(k + 0.5) * 0.5,
                                abs_hand_mps=hand,
                                absolute_error_m=err,
                            )
                        )
    pairs = pd.DataFrame(pairs)
    return pd.DataFrame(selected), pairs, pd.DataFrame(traces)


def bootstrap_gaps(pairs):
    keys = ["radius", "window", "metric"]
    sample = pairs.groupby([*keys, *KEY], as_index=False)[["real", "simulation"]].mean()
    rng = np.random.default_rng(RNG_SEED)
    draws = {}
    rows = []
    for values, block in sample.groupby(keys):
        group_rows, boots = [], []
        for name in REAL_GROUPS:
            b = block[block.group.eq(name)].sort_values("trial").dropna(subset=["real", "simulation"])
            if not len(b):
                continue
            n = len(b)
            key = (name, tuple(b.trial))
            if key not in draws:
                draws[key] = rng.integers(n, size=(5000, n))
            delta = (b.real - b.simulation).to_numpy()
            raw = np.array([b.real.mean(), b.simulation.mean(), delta.mean()])
            boot = delta[draws[key]].mean(axis=1)
            group_rows.append((n, raw))
            boots.append(boot)
            lo, hi = np.quantile(boot, [0.025, 0.975])
            rows.append([*values, name, n, *raw, lo, hi])
        if len(group_rows) == 2:
            lo, hi = np.quantile(np.mean(boots, axis=0), [0.025, 0.975])
            rows.append(
                [
                    *values,
                    "macro",
                    sum(x[0] for x in group_rows),
                    *np.mean([x[1] for x in group_rows], axis=0),
                    lo,
                    hi,
                ]
            )
    return pd.DataFrame(
        rows, columns=[*keys, "group", "n_real", "real", "simulation", "delta", "ci_low", "ci_high"]
    )


def replay_comparisons(scores):
    references = (
        ("pid_tau03", "pid"),
        ("pid_lag", "pid"),
        ("pid_delay", "pid"),
        ("pid_both", "pid"),
        ("pid_warm_both", "pid_both"),
        ("pid_scaled_both", "pid_both"),
        ("feedback", "pid"),
        ("feedback_lag", "feedback"),
        ("feedback_delay", "feedback"),
        ("feedback_both", "feedback"),
        ("feedback_both", "pid_scaled_both"),
        ("feedback_both", "without_goal"),
        ("feedback_both", "zero"),
        ("feedback_both", "without_angle"),
        ("feedback_both", "feedback_delay"),
        ("feedback_startup", "feedback_both"),
        ("feedback_memory", "feedback_both"),
        ("feedback_memory", "memory_without_goal"),
        ("pid_bounded", "pid"),
        ("pid_bounded_both", "pid_bounded"),
        ("pid_bounded_both", "feedback_both"),
    )
    rows = []
    for source, block in scores.groupby("velocity_source"):
        scorecols = ["early_rmse", "late_rmse", "full_rmse", "half_s_rmse"]
        lookup = {m: b.set_index(KEY)[scorecols].sort_index() for m, b in block.groupby("method")}
        for a, b in references:
            delta = lookup[a] - lookup[b]
            if len(delta) != 21 or delta.isna().any().any() or not delta.index.is_unique:
                raise ValueError("Missing paired replay score")
            boots = []
            means = []
            for j, g in enumerate(REAL_GROUPS):
                v = delta.loc[g].to_numpy()
                indices = np.random.default_rng([RNG_SEED, j]).integers(len(v), size=(5000, len(v)))
                boot = v[indices].mean(axis=1)
                boots.append(boot)
                means.append(v.mean(axis=0))
                for k, col in enumerate(scorecols):
                    lo, hi = np.quantile(boot[:, k], [0.025, 0.975])
                    rows.append([source, a, b, g, col, v[:, k].mean(), lo, hi])
            for k, col in enumerate(scorecols):
                lo, hi = np.quantile(np.mean(boots, axis=0)[:, k], [0.025, 0.975])
                rows.append([source, a, b, "macro", col, np.mean(means, axis=0)[k], lo, hi])
    return pd.DataFrame(
        rows,
        columns=["velocity_source", "method", "reference", "group", "metric", "delta", "ci_low", "ci_high"],
    )


def goal_signal(data, matches, real, splits):
    """Incremental label information in the same nested linear velocity predictor in both domains."""
    selected = matches[matches.used & (matches.radius == 0.03)]
    ids = sorted({int(i) for s in selected.ids for i in s.split()})
    sim_folds = {}
    for g in (0.25, 0.35, 0.45):
        subset = sorted(
            (i for i in ids if abs(data.goals[i] - g) <= 0.01), key=lambda i: data.features[0, i, 0, 0]
        )
        rng = np.random.default_rng(RNG_SEED)
        for j in range(0, len(subset), 3):
            for fold, i in zip(rng.permutation(3), subset[j : j + 3]):
                sim_folds[i] = int(fold)
    physical_folds = {(g, i): s["fold"] for s in splits for g in REAL_GROUPS for i in s["groups"][g]["test"]}
    sim_t = (np.arange(data.features.shape[2]) + 1) * DT
    physical = [
        (r.group, r.trial, r.goal, r.states, r.velocity, r.time, physical_folds[r.group, r.trial])
        for r in real
    ]
    sim = [
        (
            g,
            i,
            data.goals[i],
            data.features[j, i, 6:, :3],
            data.features[j, i, 6:, 4],
            sim_t[6:],
            sim_folds[i],
        )
        for j, g in enumerate(GROUPS)
        for i in ids
    ]
    rows = []
    for domain, records in (("simulation", sim), ("real", physical)):
        for delay in (0, 18):
            for window, (lo, hi) in WINDOWS.items():
                designs = []
                for group, i, goal, state, y, t, fold in records:
                    keep = (t > lo + 1e-8) & (t <= hi + 1e-8)
                    s = state[np.maximum(np.arange(len(t)) - delay, 0)][keep]
                    x = np.column_stack(
                        (
                            (s[:, 0] - 0.35) / 0.2,
                            s[:, 1] / 0.1,
                            s[:, 2] / 0.04,
                            np.ones(len(s)),
                            np.full(len(s), (goal - 0.35) / 0.1),
                        )
                    )
                    designs.append((group, i, fold, x, y[keep]))
                for fold in range(3):
                    train = [r for r in designs if r[2] != fold]
                    n_by_group = pd.Series([r[0] for r in train]).value_counts()
                    scale = [(len(x) * n_by_group[group]) ** -0.5 for group, _, _, x, _ in train]
                    X = np.concatenate([r[3] * w for w, r in zip(scale, train)])
                    Y = np.concatenate([r[4] * w for w, r in zip(scale, train)])
                    with_goal = np.linalg.lstsq(X, Y, rcond=None)[0]
                    blind = np.linalg.lstsq(X[:, :-1], Y, rcond=None)[0]
                    for group, i, f, x, y in designs:
                        if f == fold:
                            known, unknown = rms(x @ with_goal - y), rms(x[:, :-1] @ blind - y)
                            rows.append(
                                dict(
                                    domain=domain,
                                    group=group,
                                    trial=i,
                                    fold=fold,
                                    window=window,
                                    delay_s=delay * DT,
                                    with_goal=known,
                                    without_goal=unknown,
                                    delta=known - unknown,
                                )
                            )
    return pd.DataFrame(rows)


def figures(out, traces, scores):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import ScalarFormatter

    fig = Figure(figsize=(10, 6), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2, sharex=True, sharey="row")
    for j, g in enumerate(REAL_GROUPS):
        subset = traces[traces.group.eq(g)]
        axes[0, j].set_title(f"{g}  (n={subset.trial.nunique()})")
        for i, (col, label) in enumerate(
            (("abs_hand_mps", "Absolute hand speed (cm/s)"), ("absolute_error_m", "Absolute ball error (cm)"))
        ):
            ax = axes[i, j]
            for name, color in (("real", "#b14b23"), ("simulation", "#176491")):
                block = subset[subset.domain.eq(name)].groupby("time_s")[col]
                t = block.mean().index
                avg, sd = 100 * block.mean().to_numpy(), 100 * block.std().to_numpy()
                ax.plot(t, avg, color=color, label=name)
                ax.fill_between(t, np.maximum(0, avg - sd), avg + sd, color=color, alpha=0.15)
            if j == 0:
                ax.set_ylabel(label)
            if i == 1:
                ax.set_xlabel("Time from recording start (s)")
            ax.grid(axis="y", alpha=0.2)
        axes[0, j].legend()
    for ax in axes[:, 0]:
        ax.set_ylim(bottom=0)
    fig.savefig(out / "matched_trajectories.png", dpi=155)

    fig = Figure(figsize=(10, 5), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2, sharey=True, sharex=True)
    names = [
        "zero",
        "pid",
        "pid_tau03",
        "pid_both",
        "pid_scaled_both",
        "pid_bounded_both",
        "feedback",
        "feedback_both",
        "feedback_startup",
        "without_goal",
    ]
    labels = [
        "Zero",
        "CPID",
        "CPID + 0.30 s lag",
        "CPID + D,T",
        "Scaled CPID + D,T",
        "Angle-limited CPID + D,T",
        "State feedback",
        "State feedback + D,T",
        "Feedback + D,T + startup",
        "Goal-blind + D,T",
    ]
    for j, g in enumerate(REAL_GROUPS):
        ax = axes[j]
        subset = scores[(scores.group == g) & (scores.velocity_source == "logged")]
        for k, m in enumerate(names):
            y = subset[subset.method == m].full_rmse.to_numpy() * 100
            ax.scatter(y, np.full(len(y), k), s=13, alpha=0.38, color="#197769")
            ax.plot(y.mean(), k, "D", color="#162132", ms=5)
        ax.set_yticks(range(len(names)), labels)
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 3, 5, 10, 20, 50])
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.set_xlabel("Held-out velocity RMSE (cm/s, log scale)")
        ax.set_title(g)
        ax.grid(axis="x", alpha=0.25)
    axes[0].invert_yaxis()
    fig.savefig(out / "heldout_velocity.png", dpi=155)


def analyze(out):
    data, audit, starts, summary, curves, sensors, checks, versions = collect()
    matching, pairs, traces = match_pairs(starts, summary, curves)
    gaps = bootstrap_gaps(pairs)
    manifest = json.loads((CALIBRATION / "manifest.json").read_text())
    real_archive = REPO / "refine_offline_human_intent_estimation/results/real/formal_001/data_audit.json"
    if data.audit["fingerprint"] != manifest["fingerprint"] or json.loads(real_archive.read_text()) != audit:
        raise ValueError("The simulation or real sources differ from the archived posterior experiment")
    results = [[], [], []]
    for source, records in versions.items():
        for dest, tab in zip(results, fit_replays(records, manifest["splits"])):
            dest.append(tab.assign(velocity_source=source))
    scores, settings, profiles = [pd.concat(x, ignore_index=True) for x in results]
    comparisons = replay_comparisons(scores)
    signal = goal_signal(data, matching, versions["logged"], manifest["splits"])
    overall = summary.drop(columns="trial").groupby(["group", "window"]).mean().reset_index()
    score_cols = [
        "early_rmse",
        "full_rmse",
        "late_rmse",
        "half_s_rmse",
        "half_s_hold_rmse",
        "predicted_rms",
        "observed_rms",
    ]
    by_group = scores.groupby(["velocity_source", "method", "group"])[score_cols].mean().reset_index()
    macro_scores = (
        by_group.groupby(["velocity_source", "method"])[score_cols].mean().reset_index().assign(group="macro")
    )
    signal_group = (
        signal.groupby(["domain", "delay_s", "window", "group"])[["with_goal", "without_goal", "delta"]]
        .mean()
        .reset_index()
    )
    signal_macro = (
        signal_group.groupby(["domain", "delay_s", "window"])[["with_goal", "without_goal", "delta"]]
        .mean()
        .reset_index()
        .assign(group="macro")
    )
    for name, tab in (
        ("trial_starts", starts),
        ("trial_windows", summary),
        ("matches", matching),
        ("matched_trials", pairs),
        ("matched_differences", gaps),
        ("curves", traces),
        ("sensor_checks", sensors),
        ("sim_replay_checks", checks),
        ("heldout_velocity", scores),
        ("fit_settings", settings),
        ("inner_scores", profiles),
        ("replay_differences", comparisons),
        ("goal_signal", signal),
        ("all_groups", overall),
        ("action_model_summary", pd.concat([by_group, macro_scores])),
        ("goal_signal_summary", pd.concat([signal_group, signal_macro])),
    ):
        tab.to_csv(out / (name + ".csv"), index=False, float_format="%.9g")
    historical = pd.read_csv(CALIBRATION / "analysis_replicate/trials.csv")
    early = historical[(historical.domain == "real") & (historical.window == "first_5s")].merge(
        starts[starts.group.isin(REAL_GROUPS)][["group", "trial", "goal", "p0", "out_of_range"]].rename(
            columns={"trial": "id"}
        ),
        on=["group", "id"],
        validate="many_to_one",
    )
    if (
        early.groupby("model").size().ne(21).any()
        or not np.allclose(early.goal_m, early.goal, rtol=0, atol=1e-7)
        or not np.allclose(early.initial_pb, early.p0, rtol=0, atol=1e-7)
    ):
        raise ValueError("Posterior trial keys, goals or initial states differ")
    ref = early.groupby(["model", "out_of_range", "group"], as_index=False).agg(
        crps_m=("crps", "mean"), n=("id", "nunique")
    )
    macro = (
        ref.groupby(["model", "out_of_range"], as_index=False)
        .agg(crps_m=("crps_m", "mean"), n=("n", "sum"))
        .assign(group="macro")
    )
    pd.concat([ref, macro], ignore_index=True).to_csv(out / "posterior_by_start.csv", index=False)
    figures(out, traces, scores)
    dump_json(
        out / "sources.json",
        {
            "training_snapshot": data.audit["fingerprint"],
            "simulation_ids": data.ids["train"],
            "real_audit": audit,
            "real_folds": manifest["splits"],
            "bootstrap_draws": 5000,
            "bootstrap_seed": RNG_SEED,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".analysis.lock").open("a") as lock, TemporaryDirectory(
        dir=out.parent, prefix=".behavior-gap-"
    ) as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX)
        work = Path(tmp)
        analyze(work)
        for path in sorted(work.iterdir(), key=lambda p: p.name == "sources.json"):
            path.replace(out / path.name)
    print(f"Completed the _03 training and real-trial comparison in {out}")


if __name__ == "__main__":
    main()
