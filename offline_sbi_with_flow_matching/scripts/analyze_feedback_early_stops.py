"""Diagnose first-episode early terminations in the frozen 24k feedback collection."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from offline_sbi_with_flow_matching.feedback_collection.archive import first_lengths
from offline_sbi_with_flow_matching.feedback_collection.protocol import DT, ROOT, STEPS, read_csv
from refine_offline_human_intent_estimation.data.core import sha256


def window_metrics(signals, slots, end):
    """Summarize three seconds of post-step measurements, excluding the terminal step."""
    frames = end[:, None] + np.arange(-180, 0)
    if frames.min() < 0:
        raise ValueError("A case has less than three seconds of pre-terminal history")
    window = {name: field[frames, slots[:, None]] for name, field in signals.items()}
    metrics = {}
    for name in ("angle_deg", "ball_speed_m_s", "hand_speed_m_s", "drone_command_m_s"):
        for label, part in (("prior", slice(0, 60)), ("last", slice(-60, None))):
            metrics[f"{name}_rms_{label}"] = np.sqrt(np.mean(window[name][:, part]**2, axis=1))
    angle = window["angle_deg"]
    metrics["angle_both_sides_3deg"] = (angle.min(axis=1) < -3) & (angle.max(axis=1) > 3)
    metrics["hand_peak_m_s_last"] = np.abs(window["hand_speed_m_s"][:, -60:]).max(axis=1)
    latest, command = (window[k][:, -60:] for k in ("instant_request", "executed_request"))
    moving = (np.abs(latest) >= .01) & (np.abs(command) >= .01)
    metrics["sign_eligible_steps"] = moving.sum(axis=1)
    metrics["opposite_request_steps"] = (moving & (latest * command < 0)).sum(axis=1)
    return pd.DataFrame(metrics)


def inspect_group(root, group, receipt_digest):
    name = group.group.iat[0]
    folder = root / name
    marker = folder / "complete.json"
    if sha256(marker) != receipt_digest or sha256(folder / "rollout.npz") != json.loads(
        marker.read_text()
    )["files"]["rollout.npz"]:
        raise ValueError(f"Archived file digest mismatch in {name}")
    slots = group.env_id.to_numpy()
    np.testing.assert_array_equal(slots, np.arange(len(group)))
    lengths = group.length_steps.to_numpy()
    stop = lengths - 1
    early = lengths < STEPS
    np.testing.assert_array_equal(early, group.terminated)
    with np.load(folder / "rollout.npz", allow_pickle=False) as raw:
        term, trunc = raw["terminated"], raw["truncated"]
        np.testing.assert_array_equal(first_lengths(raw["episode_id"], term, trunc), lengths)
        np.testing.assert_array_equal(trunc[stop, slots], ~early)
        pb, pg, theta = (raw[k] for k in ("step_pb", "step_pg", "step_theta"))
        valid = np.arange(STEPS)[:, None] < lengths
        physical = np.zeros_like(valid)
        for key, crossing in (
            ("ball", (pb < 0) | (pb > .70)),
            ("theta", np.abs(theta) > np.deg2rad(50)),
            ("task", np.abs(pb - pg) > .60),
        ):
            flag = raw["step_termination_" + key]
            np.testing.assert_array_equal(crossing[valid], flag[valid])
            np.testing.assert_array_equal(flag[stop, slots], group["termination_" + key])
            physical |= crossing
        np.testing.assert_array_equal(physical[valid], term[valid])
        ou = raw["policy_ou_std"][0]
        if not early.any():
            return pd.DataFrame(), ou
        cases = group.loc[early].reset_index(drop=True)
        completed = group.loc[~early]
        # Compare at the same physical time, with a nearby goal and initial position in this group.
        coordinates = ["actual_goal_m", "actual_initial_pb_m"]
        distance, nearest = cKDTree(completed[coordinates].to_numpy()).query(cases[coordinates].to_numpy())
        controls = completed.iloc[nearest]
        case_slots = cases.env_id.to_numpy()
        end = stop[case_slots]
        ball_end = pb[end, case_slots]
        signals = {
            "angle_deg": np.rad2deg(theta),
            "ball_speed_m_s": raw["step_vb"],
            "hand_speed_m_s": raw["step_human_vel_z"],
            "drone_command_m_s": raw["policy_command_velocity"],
            "instant_request": raw["step_human_feedback_ramped_z"],
            "executed_request": raw["step_human_target_vel_z"],
        }
        records = cases[["uid", "group", "env_id", "duration_s", "termination_ball", "termination_theta",
                         "termination_task", "actual_goal_m", "actual_initial_pb_m"]].copy()
        records["matched_complete_uid"] = controls.uid.to_numpy()
        records["match_distance_m"] = distance
        records["p_terminal_m"] = ball_end
        records["theta_terminal_deg"] = signals["angle_deg"][end, case_slots]
        records["v_terminal_m_s"] = signals["ball_speed_m_s"][end, case_slots]
        records["side"] = np.select([ball_end < 0, ball_end > .70], ["below_0", "above_0.70"], default="inside")
        for prefix, ids in (("case_", case_slots), ("control_", controls.env_id.to_numpy())):
            records = pd.concat([records, window_metrics(signals, ids, end).add_prefix(prefix)], axis=1)
    return records, ou


def rate_table(data, groupers):
    return data.groupby(groupers, observed=True).terminated.agg(episodes="size", early="sum", rate="mean").reset_index()


def risk_tables(expanded):
    bins = {
        "delay_frames": ([-1, 0, 12, 24, 36, 48], ["0", "1–12", "13–24", "25–36", "37–48"]),
        "abs_ktheta": ([0, .6, 1.2, 1.8, 2.4], ["0–0.6", "0.6–1.2", "1.2–1.8", "1.8–2.4"]),
        "kv": ([0, .25, .5, .75, 1], ["0–0.25", "0.25–0.50", "0.50–0.75", "0.75–1"]),
        "kp": ([-.035, 0, .06, .22, .35], ["≤0", "0–0.06", "0.06–0.22", "0.22–0.35"]),
        "tau_s": ([-1, 0, .3, .6, .9, 1.2], ["0", "0–0.3", "0.3–0.6", "0.6–0.9", "0.9–1.2"]),
        "startup_s": ([-1, 0, 1, 2, 3, 4], ["0", "0–1", "1–2", "2–3", "3–4"]),
        "abs_bias_cm_s": ([-1, 0, .1, .4, 1.2, 2], ["0", "0–0.1", "0.1–0.4", "0.4–1.2", "1.2–2"]),
        "abs_initial_error_m": ([0, .1, .25, .56], ["0–0.10", "0.10–0.25", ">0.25"]),
        "initial_edge_distance_m": ([0, .1, .2, .3, .35], ["≤0.10", "0.10–0.20", "0.20–0.30", "0.30–0.35"]),
        "goal_edge_distance_m": ([0, .15, .25, .35], ["≤0.15", "0.15–0.25", "0.25–0.35"]),
        "drone_ou_std_m_s": ([.01999, .0225, .025, .0275, .03001],
                             ["0.0200–0.0225", "0.0225–0.0250", "0.0250–0.0275", "0.0275–0.0300"]),
    }
    levels = {key: pd.cut(expanded[key], edges, labels=labels, include_lowest=True).rename("bin")
              for key, (edges, labels) in bins.items()}
    if any(series.isna().any() for series in levels.values()):
        raise ValueError("An expanded parameter falls outside its specified bins")
    strata = [rate_table(expanded, level).assign(variable=key) for key, level in levels.items()]
    modes = np.select([expanded.delay_frames.eq(0) & expanded.tau_s.eq(0), expanded.delay_frames.eq(0),
                       expanded.tau_s.eq(0)], ["instant", "filter_only", "delay_only"], default="delay_and_filter")
    strata.append(rate_table(expanded, pd.Series(modes, index=expanded.index, name="bin")).assign(variable="timing_mode"))
    delay = levels["delay_frames"].rename("delay_frames")
    crosses = [rate_table(expanded, [delay, levels[key]]).assign(variable=key) for key in ("abs_ktheta", "kv", "tau_s")]
    corner = np.select([(expanded.abs_ktheta <= .6) & (expanded.kv <= .25),
                        (expanded.abs_ktheta > 1.8) & (expanded.kv > .75)], ["both_low", "both_high"], default="other")
    crosses.append(rate_table(expanded, [delay, pd.Series(corner, index=expanded.index, name="bin")]).assign(variable="gain_pair"))
    return pd.concat(strata, ignore_index=True), pd.concat(crosses, ignore_index=True)


def plot_risk(table, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    delays = ["0", "1–12", "13–24", "25–36", "37–48"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), constrained_layout=True, sharey=True)
    for ax, variable, label in zip(axes, ("abs_ktheta", "kv"),
                                   (r"Beam-angle gain magnitude $|k_\theta|$", r"Ball-velocity gain $k_v$")):
        sub = table.loc[table.variable == variable]
        grid = sub.pivot(index="delay_frames", columns="bin", values="rate").loc[delays, sub.bin.unique()] * 100
        heat = ax.imshow(grid, vmin=0, vmax=100, cmap="viridis", aspect="auto")
        ax.set_xticks(np.arange(len(grid.columns)), grid.columns)
        ax.set_yticks(np.arange(len(delays)), delays)
        ax.set_xlabel(label)
        for (row, col), value in np.ndenumerate(grid.to_numpy()):
            ax.text(col, row, f"{value:.1f}", ha="center", va="center", color="white" if value < 48 else "black")
    axes[0].set_ylabel("Pure delay (frames at 60 Hz)")
    fig.colorbar(heat, ax=axes, label="Episodes ending before 30 s (%)")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_case(root, episodes, events, output):
    """Show a ball-only crossing nearest the median duration and final angle RMS."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    subset = events[events.termination_ball & ~events.termination_theta & ~events.termination_task]
    features = subset[["duration_s", "case_angle_deg_rms_last"]]
    scale = features.quantile(.75) - features.quantile(.25)
    typical = subset.loc[((features - features.median()) / scale).pow(2).sum(axis=1).idxmin()]
    pair = episodes.set_index("uid").loc[[typical.uid, typical.matched_complete_uid]]
    case, control = pair.env_id.to_numpy()
    end = int(pair.length_steps.iloc[0])
    time = DT * np.arange(1, end + 1)
    fig, axes = plt.subplots(3, 1, figsize=(9, 6.8), sharex=True, constrained_layout=True)
    with np.load(root / typical.group / "rollout.npz", allow_pickle=False) as raw:
        for ax, key, unit in ((axes[0], "step_pb", "Ball position (m)"),
                              (axes[1], "step_theta", "Beam angle (°)")):
            values = raw[key][:end, [case, control]]
            if key == "step_theta":
                values = np.rad2deg(values)
            ax.plot(time, values[:, 1], color="0.5", lw=1.2, label=f"Completed {pair.index[1]}")
            ax.plot(time, values[:, 0], color="#13749c", lw=1.7, label=f"Early stop {typical.uid}")
            ax.set_ylabel(unit)
        axes[0].axhline(pair.actual_goal_m.iloc[0], color="#247956", ls="--", lw=1, label="Early-stop goal")
        for boundary in (0, .70):
            axes[0].axhline(boundary, color="0.35", ls=":", lw=1)
        axes[0].plot(time[-1], typical.p_terminal_m, "o", color="#13749c", ms=4)
        axes[0].legend(loc="best", ncol=3, fontsize=8)
        for key, color, label in (("step_human_feedback_ramped_z", "#b04c22", "Current-state request"),
                                  ("step_human_target_vel_z", "#13749c", "Applied target after delay and filter")):
            axes[2].plot(time, raw[key][:end, case], color=color, lw=1.5, label=label)
    axes[2].axhline(0, color="0.6", lw=.7)
    axes[2].set(ylabel="Hand command (m/s)", xlabel="Physical time (s)")
    axes[2].legend(loc="best", fontsize=8)
    axes[2].set_xlim(0, time[-1] + 0.10)
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return typical.uid


def main():
    root = ROOT
    audit = json.loads((root / "audit.json").read_text())
    if sha256(root / "episodes.csv") != audit["files"]["episodes.csv"]:
        raise ValueError("Formal episode index failed verification")
    episodes = read_csv(root / "episodes.csv")
    records = []
    for name, group in episodes.groupby("group", sort=True):
        cases, ou = inspect_group(root, group, audit["group_receipts"][name])
        episodes.loc[group.index, "drone_ou_std_m_s"] = ou
        if not cases.empty:
            records.append(cases)
    events = pd.concat(records, ignore_index=True)
    np.testing.assert_array_equal(events.uid, episodes.loc[episodes.terminated, "uid"])
    expanded = episodes.loc[episodes.group >= "G03"].copy()
    expanded["abs_ktheta"] = expanded.ktheta.abs()
    expanded["abs_bias_cm_s"] = expanded.bias.abs() * 100
    expanded["abs_initial_error_m"] = (expanded.actual_initial_pb_m - expanded.actual_goal_m).abs()
    for destination, source in (("initial_edge_distance_m", "actual_initial_pb_m"), ("goal_edge_distance_m", "actual_goal_m")):
        expanded[destination] = np.minimum(expanded[source], .70 - expanded[source])
    strata, interactions = risk_tables(expanded)
    out = root / "early_termination_analysis"
    out.mkdir(exist_ok=True)
    events.to_csv(out / "terminal_events.csv", index=False)
    strata.to_csv(out / "risk_strata.csv", index=False)
    interactions.to_csv(out / "delay_interactions.csv", index=False)
    plot_risk(interactions, out / "delay_gain_risk.png")
    example = plot_case(root, episodes, events, out / "trajectory_example.png")
    print(f"Verified {len(episodes):,} formal episodes; characterized {len(events):,} early stops in {out}")
    print(f"Illustrated formal episode {example}")


if __name__ == "__main__":
    main()
