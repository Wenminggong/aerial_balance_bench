#!/usr/bin/env python3
"""Plot real collaboration errors by participant, target, and method.

Normally require exactly two tracking_duration trials per group. Explicitly
include all three Bayesian-follow trials for participant 1 with:

python3 scripts/plot_real_intent_collaboration.py \
    --include-all-trials intent_collaboration/bayes_follow_045 \
    --include-all-trials intent_collaboration/bayes_follow_025

No simulation runtime is needed. Source logs are read only. Curves are means
of absolute errors across trials at each time, not cumulative temporal MAEs.

Reformat the saved combined-target curves into a compact two-subject figure:
python3 scripts/plot_real_intent_collaboration.py --combined-subjects
This mode defaults to saving in the real-world human_intent_estimation_and_control
log directory and does not recompute or replace the existing per-subject results.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "logs/real_world/acados_nmpc_cpp/human_intent_estimation_and_control"
OUTPUT_ROOT = ROOT / "online_human_intent_control/results/real_collaboration_20261122"
PARTICIPANTS = ("intent_collaboration", "intent_collaboration_mj")
METHODS = ("average_wait", "bayes_follow", "bayes_follow_raw")
TARGETS = (("045", 0.45), ("025", 0.25))
COLORS = dict(zip(METHODS, ("#2276b9", "#ef7d23", "#258d4d")))
FIELDS = ("t_trial", "obs_pb", "intent_published", "intent_valid")


@dataclass
class Trial:
    """Validated logged signals, with the supplied true human goal."""

    path: Path
    participant: str
    method: str
    target: str
    goal: float
    metadata: dict
    data: dict[str, np.ndarray]

    def signal(self, metric: str) -> tuple[np.ndarray, np.ndarray]:
        time = self.data["t_trial"]
        if metric == "ball":
            return time, self.data["obs_pb"]
        valid = self.data["intent_valid"] == 1
        return time[valid], self.data["intent_published"][valid]


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_trial(path: Path, participant: str, method: str, target: str, goal: float,
               metadata: dict) -> Trial:
    with np.load(path / "samples.npz", allow_pickle=False) as archive:
        data = {key: np.asarray(archive[key], dtype=np.float64) for key in FIELDS}
        logged_methods = set(archive["intent_method"].astype(str))
    time = data["t_trial"]
    if time.ndim != 1 or len(time) < 2 or not np.isfinite(time).all():
        raise ValueError(f"Invalid timestamps: {path}")
    if np.any(np.diff(time) <= 0) or np.max(np.diff(time)) > 0.05:
        raise ValueError(f"Non-increasing timestamps or a >50 ms log gap: {path}")
    if any(values.shape != time.shape for values in data.values()):
        raise ValueError(f"Misaligned arrays: {path}")
    if not np.isfinite(data["obs_pb"]).all() or not np.isfinite(data["intent_valid"]).all():
        raise ValueError(f"Nonfinite measurements or validity flags: {path}")
    valid = data["intent_valid"] == 1
    if not valid.any() or not valid[np.flatnonzero(valid)[0]:].all():
        raise ValueError(f"Missing estimates after initialization: {path}")
    if not np.isfinite(data["intent_published"][valid]).all():
        raise ValueError(f"Nonfinite valid estimates: {path}")
    if logged_methods != {method} or metadata["intent"]["method"] != method:
        raise ValueError(f"Method disagrees with the group directory: {path}")
    if metadata["end_reason"] == "tracking_duration":
        duration = float(metadata["parameters"]["intent.trial_duration_s"])
        if time[0] > 0.05 or time[-1] < duration - 0.05:
            raise ValueError(f"Incomplete log for a completed trial: {path}")
    return Trial(path, participant, method, target, goal, metadata, data)


def select_trials(root: Path, overrides: set[str]) -> tuple[list[Trial], list[dict]]:
    """Never choose a trial based on its tracking error."""
    trials, audit = [], []
    valid_groups = {f"{p}/{m}_{s}" for p in PARTICIPANTS for m in METHODS for s, _ in TARGETS}
    if overrides - valid_groups:
        raise ValueError(f"Unknown --include-all-trials groups: {overrides - valid_groups}")
    for participant in PARTICIPANTS:
        for method in METHODS:
            for target, goal in TARGETS:
                group = f"{participant}/{method}_{target}"
                chosen = []
                for path in sorted((root / group).glob("*_trial_*")):
                    metadata = json.loads((path / "metadata.json").read_text())
                    reason = metadata["end_reason"]
                    include = group in overrides or reason == "tracking_duration"
                    row = {
                        "participant": participant, "group": f"{method}_{target}",
                        "trial": path.name, "trial_index": metadata["trial_index"],
                        "target_m": goal, "end_reason": reason,
                        "elapsed_s": metadata["trial_elapsed_s"], "included": include,
                        "selection_reason": "explicit_user_all_trials" if group in overrides else
                            "completed_trial" if include else "not_completed",
                        "samples_sha256": "", "metadata_sha256": "",
                    }
                    if include:
                        chosen.append(read_trial(path, participant, method, target, goal, metadata))
                        for filename, key in (("samples.npz", "samples_sha256"),
                                              ("metadata.json", "metadata_sha256")):
                            row[key] = hashlib.sha256((path / filename).read_bytes()).hexdigest()
                    audit.append(row)
                if (group not in overrides and len(chosen) != 2) or not chosen:
                    raise ValueError(f"{group}: expected two completed trials, found {len(chosen)}; "
                                     "an explicit --include-all-trials exception is required")
                trials.extend(chosen)
    # Do not load any data from the explicitly ignored test directory.
    for path in sorted((root / PARTICIPANTS[0] / "average_wait_045_test").glob("*_trial_*")):
        audit.append(dict.fromkeys(audit[0], "") | {
            "participant": PARTICIPANTS[0], "group": "average_wait_045_test", "trial": path.name,
            "included": False, "selection_reason": "explicit_user_ignore_test_directory",
        })
    return trials, audit


def align_error(trial: Trial, metric: str, grid: np.ndarray) -> np.ndarray:
    """Interpolate ball position; causally hold the latest published intent."""
    time, values = trial.signal(metric)
    inside = (grid >= time[0]) & (grid <= time[-1])
    aligned = np.full(grid.shape, np.nan)
    if metric == "ball":
        aligned[inside] = np.interp(grid[inside], time, values)
    else:
        index = np.searchsorted(time, grid[inside], side="right") - 1
        aligned[inside] = values[index]
    return np.abs(aligned - trial.goal) * 100.0


def summarize(errors: np.ndarray) -> dict[str, np.ndarray]:
    count = np.sum(np.isfinite(errors), axis=0)
    observed = count > 0
    mean, lower, upper = (np.full(count.shape, np.nan) for _ in range(3))
    mean[observed] = np.nansum(errors[:, observed], axis=0) / count[observed]
    lower[observed] = np.nanmin(errors[:, observed], axis=0)
    upper[observed] = np.nanmax(errors[:, observed], axis=0)
    return {"mean": mean, "min": lower, "max": upper, "n": count}


def build_curves(trials: list[Trial], dt: float) -> tuple[dict, dict, dict]:
    curves, grids, aligned = {}, {}, {}
    # Use common coverage for all completed trials. Incomplete trials are masked
    # individually at their actual last timestamp, without endpoint extension.
    completed_end = min(t.data["t_trial"][-1] for t in trials
                        if t.metadata["end_reason"] == "tracking_duration")
    for metric in ("ball", "intent"):
        start = max(t.signal(metric)[0][0] for t in trials)
        grid = np.arange(int(np.ceil(start / dt)), int(np.floor(completed_end / dt)) + 1) * dt
        grids[metric] = grid
        for method in METHODS:
            groups = []
            for target, _ in TARGETS:
                selected = [t for t in trials if (t.method, t.target) == (method, target)]
                errors = np.stack([align_error(t, metric, grid) for t in selected])
                for trial, error in zip(selected, errors):
                    aligned[f"{metric}/{method}_{target}/{trial.path.name}"] = error
                summary = summarize(errors)
                curves[metric, target, method] = summary
                groups.append(summary)
            first, second = groups
            both = (first["n"] > 0) & (second["n"] > 0)
            # Target balancing is essential after one of the three 0.25 m
            # Bayesian trials stops: pooling all remaining trials would bias 0.45 m.
            combined = {
                "mean": np.where(both, (first["mean"] + second["mean"]) / 2, np.nan),
                "min": np.where(both, np.minimum(first["min"], second["min"]), np.nan),
                "max": np.where(both, np.maximum(first["max"], second["max"]), np.nan),
                "n": np.where(both, first["n"] + second["n"], 0),
            }
            curves[metric, "combined", method] = combined
    return curves, grids, aligned


def export_curves(output: Path, curves: dict, grids: dict, aligned: dict) -> None:
    rows = []
    for metric in ("ball", "intent"):
        for target in ("045", "025", "combined"):
            for method in METHODS:
                summary = curves[metric, target, method]
                for index, time in enumerate(grids[metric]):
                    row = {"metric": metric, "target": target, "method": method,
                           "time_s": f"{time:.9f}", "n_contributing": int(summary["n"][index]),
                           "n_045": int(curves[metric, "045", method]["n"][index]) if target != "025" else 0,
                           "n_025": int(curves[metric, "025", method]["n"][index]) if target != "045" else 0}
                    for key in ("mean", "min", "max"):
                        value = summary[key][index]
                        row[f"{key}_cm"] = f"{value:.9f}" if np.isfinite(value) else ""
                    rows.append(row)
    write_csv(output / "error_trajectories.csv", rows)
    np.savez_compressed(output / "aligned_trial_errors.npz", **aligned,
                        time_ball_s=grids["ball"], time_intent_s=grids["intent"])


def plot_curves(output: Path, participant: str, trials: list[Trial], curves: dict, grids: dict,
                panels: tuple[str, ...], name: str) -> None:
    wait_values = {t.metadata["parameters"]["intent.wait_seconds"]
                   for t in trials if t.method == "average_wait"}
    if len(wait_values) != 1:
        raise ValueError("Average-method wait durations differ across selected trials")
    wait = float(next(iter(wait_values)))
    labels = {"average_wait": f"Average position / wait {wait:g} s",
              "bayes_follow": "Bayesian / follow",
              "bayes_follow_raw": "Bayesian / weighted follow"}
    titles = {"045": "Target = 0.45 m", "025": "Target = 0.25 m",
              "combined": "Both targets (equal weight)"}
    partial = [t for t in trials if t.metadata["end_reason"] != "tracking_duration"]
    columns = len(panels)
    fig = plt.figure(figsize=(16.8, 9.6) if columns == 3 else (8.2, 10.4))
    legend_height = 0.19 if columns == 3 else 0.28
    layout = fig.add_gridspec(4, columns, height_ratios=[legend_height, 1, legend_height, 1],
                             hspace=0.30 if columns == 3 else 0.42, wspace=0.20)
    fig.subplots_adjust(left=0.065 if columns == 3 else 0.11, right=0.985,
                        top=0.93, bottom=0.15 if partial else 0.12)
    handles = [Line2D([0], [0], color=COLORS[m], lw=2, label=labels[m]) for m in METHODS]
    for row, metric in enumerate(("ball", "intent")):
        label = "Ball MAE" if metric == "ball" else "Intent MAE"
        legend = fig.add_subplot(layout[2 * row, :])
        legend.axis("off")
        legend.legend(handles=handles, ncol=3 if columns == 3 else 2, loc="center",
                      frameon=False, title=f"{label} — methods", columnspacing=2.8)
        maximum = max(np.nanmax(curves[metric, p, m]["max"]) for p in ("045", "025", "combined")
                      for m in METHODS)
        for col, panel in enumerate(panels):
            ax = fig.add_subplot(layout[2 * row + 1, col])
            for method in METHODS:
                summary = curves[metric, panel, method]
                ax.fill_between(grids[metric], summary["min"], summary["max"],
                                color=COLORS[method], alpha=0.12, linewidth=0)
                ax.plot(grids[metric], summary["mean"], color=COLORS[method], lw=1.8)
            ax.axvline(wait, color="#777777", ls=":", lw=1.1)
            ax.set(title=titles[panel], xlabel="Trial time (s)", xlim=(0, 30),
                   ylim=(0, maximum * 1.08), xticks=np.arange(0, 31, 5))
            if col == 0:
                ax.set_ylabel(f"{label} (cm)")
            ax.grid(alpha=0.18)
            if partial and panel in ("025", "combined"):
                series = curves[metric, panel, "bayes_follow"]
                counts = list(dict.fromkeys(int(n) for n in series["n"] if n))
                final_time = grids[metric][np.isfinite(series["mean"])][-1]
                note = "Bayesian follow: n = " + " → ".join(map(str, counts))
                note += f"\nEnds at {final_time:.2f} s"
                ax.text(0.98, 0.97, note, transform=ax.transAxes, ha="right", va="top",
                        fontsize=9, color="#a74b0c",
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.86, pad=2))
    number = PARTICIPANTS.index(participant) + 1
    fig.suptitle(f"Participant {number} — {participant}", fontsize=15, y=0.985)
    footnotes = ["Lines: pointwise mean absolute error; shading: observed trial min–max (not a confidence interval).",
                 f"Dotted line: end of the {wait:g} s waiting period. Combined: mean of the two target-specific MAEs."]
    if partial:
        footnotes += ["Trials/target: average 2, weighted follow 2, Bayesian follow 3 (explicitly requested).",
                      "Bayesian / 0.25 m: intent_stale at 3.97, 19.74, 24.04 s; no extrapolation beyond recorded data."]
    else:
        footnotes += ["Completed trials only: 2 per method and target; 4 per method in the combined panels."]
    fig.text(0.5, 0.025, "\n".join(footnotes), ha="center", va="bottom",
             fontsize=9 if columns == 3 else 7.7, linespacing=1.55)
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{name}.{extension}", dpi=240, facecolor="white")
    plt.close(fig)


def plot_combined_subjects(source: Path, output: Path) -> None:
    """Arrange saved target-averaged curves as subjects by error metrics."""
    labels = {"average_wait": "Fixed + Average", "bayes_follow": "Follow + Bayesian",
              "bayes_follow_raw": "Uncertainty + Bayesian"}
    series, sources = {}, []
    for participant in PARTICIPANTS:
        path = source / participant / "error_trajectories.csv"
        with path.open(newline="", encoding="utf-8") as stream:
            rows = [row for row in csv.DictReader(stream) if row["target"] == "combined"]
        sources.append({"participant": participant, "csv": str(path.resolve()),
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        for metric in ("ball", "intent"):
            for method in METHODS:
                selected = [r for r in rows if (r["metric"], r["method"]) == (metric, method)]
                values = {key: np.asarray([float(r[key]) if r[key] else np.nan for r in selected])
                          for key in ("time_s", "mean_cm", "min_cm", "max_cm")}
                time = values["time_s"]
                if not len(time) or not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
                    raise ValueError(f"Invalid saved time series: {path}, {metric}, {method}")
                if not np.isfinite(values["mean_cm"]).any():
                    raise ValueError(f"Missing saved errors: {path}, {metric}, {method}")
                series[participant, metric, method] = values
    output.mkdir(parents=True, exist_ok=True)
    style = {"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
             "axes.spines.top": True, "axes.spines.right": True,
             "axes.spines.bottom": True, "axes.spines.left": True,
             "pdf.fonttype": 42, "savefig.bbox": None}
    with plt.rc_context(style):
        # Preserve the exact requested height:width = 1.5:4, including margins.
        fig, axes = plt.subplots(2, 2, figsize=(16, 6))
        fig.subplots_adjust(left=0.055, right=0.99, bottom=0.105, top=0.93,
                            hspace=0.56, wspace=0.20)
        for row, participant in enumerate(PARTICIPANTS):
            for col, metric in enumerate(("ball", "intent")):
                ax = axes[row, col]
                for method in METHODS:
                    values = series[participant, metric, method]
                    ax.fill_between(values["time_s"], values["min_cm"], values["max_cm"],
                                    color=COLORS[method], alpha=0.12, linewidth=0)
                    ax.plot(values["time_s"], values["mean_cm"], color=COLORS[method],
                            lw=1.65, label=labels[method])
                maximum = max(np.nanmax(series[p, metric, m]["max_cm"])
                              for p in PARTICIPANTS for m in METHODS)
                upper = np.ceil(maximum * 1.05 / 5.0) * 5.0
                ax.axvline(10.0, color="#777777", linestyle=":", linewidth=0.9)
                ax.set(title=f"Cooperative with Subject {row + 1}", xlabel="Time (s)",
                       ylabel="Ball MAE (cm)" if metric == "ball" else "Intent estimation MAE (cm)",
                       xlim=(0, 30), ylim=(0, upper), xticks=np.arange(0, 31, 5))
                ax.grid(alpha=0.18)
                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_linewidth(0.9)
                    spine.set_color("#444444")
        axes[0, 0].legend(loc="upper right", fontsize=10, framealpha=0.94,
                          edgecolor="#cccccc", fancybox=False)
        files = []
        for extension in ("png", "pdf"):
            path = output / f"error_trajectories_combined_subjects.{extension}"
            fig.savefig(path, dpi=300, facecolor="white", bbox_inches=None)
            files.append(str(path.resolve()))
        plt.close(fig)
    write_json(output / "error_trajectories_combined_subjects.json", {
        "sources": sources, "figures": files, "layout": {"rows": list(PARTICIPANTS),
        "columns": ["Ball MAE", "Intent estimation MAE"], "size_inches": [16, 6],
        "png_size_pixels": [4800, 1800], "legend": "first subplot", "full_borders": True},
        "method_labels": labels, "data_transform": "none; saved combined-target curves in cm",
        "shading": "original trial min/max range", "wait_marker_s": 10.0,
        "missing_values": "preserved; no extrapolation of interrupted trials",
        "text_annotations": "only subplot titles, axis labels, ticks, and the first-subplot legend",
    })
    print(f"Saved combined-subject PNG/PDF to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output-dir", type=Path,
                        help="Default: results directory, or real-world log directory for --combined-subjects.")
    parser.add_argument("--combined-subjects", action="store_true",
                        help="Reformat saved combined-target CSV curves as a two-subject figure.")
    parser.add_argument("--curves-dir", type=Path, default=OUTPUT_ROOT,
                        help="Directory containing per-subject error_trajectories.csv files.")
    parser.add_argument("--include-all-trials", action="append", default=[], metavar="PARTICIPANT/GROUP",
                        help="Explicit exception: include all trials, including interrupted trials, in this group.")
    args = parser.parse_args()
    if args.combined_subjects:
        plot_combined_subjects(args.curves_dir, args.output_dir or DATA_ROOT)
        return
    trials, audit = select_trials(args.data_root, set(args.include_all_trials))
    output = args.output_dir or OUTPUT_ROOT
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "trial_selection.csv", audit)
    protocol = {
        "data_root": str(args.data_root.resolve()), "selected_trials": len(trials),
        "explicit_include_all_groups": args.include_all_trials,
        "ignored_directory": "intent_collaboration/average_wait_045_test",
        "true_goals_m": {suffix: goal for suffix, goal in TARGETS},
        "time_field": "t_trial", "ball_field": "obs_pb", "intent_field": "intent_published",
        "intent_validity": "intent_valid == 1; exclude initialization placeholders",
        "ball_alignment": "linear interpolation of position before absolute error",
        "intent_alignment": "causal previous-sample hold of the published estimate",
        "dt_s": 1 / 60, "smoothing": "none", "extrapolation": "none",
        "metric": "pointwise mean absolute error across currently observed trials, in cm",
        "combined": "equal mean of target-specific MAEs; only defined when both targets have observations",
        "band": "min/max absolute error of contributing trials, not a confidence interval",
        "censoring": "unfinished trials retain their observed durations; n(t) is exported and annotated",
        "intent_semantics": "ongoing published estimator output, including after average-method target freezing",
        "participants": {},
    }
    with plt.rc_context({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "savefig.facecolor": "white"}):
        for participant in PARTICIPANTS:
            selected = [t for t in trials if t.participant == participant]
            folder = output / participant
            folder.mkdir(parents=True, exist_ok=True)
            curves, grids, aligned = build_curves(selected, 1 / 60)
            export_curves(folder, curves, grids, aligned)
            plot_curves(folder, participant, selected, curves, grids,
                        ("045", "025", "combined"), "error_trajectories")
            for panel in ("045", "025", "combined"):
                plot_curves(folder, participant, selected, curves, grids,
                            (panel,), f"error_trajectories_{panel}")
            protocol["participants"][participant] = {
                "selected_trials": len(selected),
                "groups": {f"{m}_{s}": sum(t.method == m and t.target == s for t in selected)
                           for m in METHODS for s, _ in TARGETS},
                "time_ranges_s": {metric: [float(grid[0]), float(grid[-1])] for metric, grid in grids.items()},
                "interrupted_trials": [{"trial": t.path.name, "group": f"{t.method}_{t.target}",
                                        "end_reason": t.metadata["end_reason"],
                                        "last_sample_s": float(t.data["t_trial"][-1]),
                                        "elapsed_s": t.metadata["trial_elapsed_s"]}
                                       for t in selected if t.metadata["end_reason"] != "tracking_duration"],
            }
            print(f"{participant}: {len(selected)} selected trials; 4 PNG/PDF figure pairs -> {folder}")
    write_json(output / "analysis_protocol.json", protocol)


if __name__ == "__main__":
    main()
