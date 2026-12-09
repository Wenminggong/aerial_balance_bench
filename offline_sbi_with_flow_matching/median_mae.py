"""Pointwise posterior-median MAE on paired trials from the frozen three-seed suite."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from refine_offline_human_intent_estimation.data.core import sha256
from .protocol import ROOT, SUITE_ID

SUITE = ROOT / "results" / SUITE_ID
GRU = "gru_fmpe"
BAYES = "bayes_continuous/response"


def read_gru_errors(domain: str, manifest: dict) -> tuple[pd.DataFrame, list[int]]:
    evaluation = json.loads((SUITE / "evaluation/manifest.json").read_text())
    seeds = sorted(manifest["train_seeds"])
    cells = sorted((c for c in evaluation["cells"] if c["model"] == GRU), key=lambda c: c["seed"])
    if [c["seed"] for c in cells] != seeds:
        raise ValueError("Missing or duplicate GRU prediction archive")
    keys = ["group", "id", "score_time_s", "frame", "source_time_s", "goal_m"]
    seed_errors = []
    for cell in cells:
        path = SUITE / cell["path"]
        if sha256(path) != cell["predictions_sha256"]:
            raise ValueError(f"Prediction archive checksum mismatch: {path}")
        data = pd.read_csv(path, usecols=[*keys, "domain", "on_grid", "median"], float_precision="round_trip")
        data = data.loc[data["domain"].eq(domain) & data["on_grid"].eq(1)]
        if data.empty or data.duplicated(["group", "id", "score_time_s"]).any():
            raise ValueError(f"Missing or duplicate {domain} readouts in {path}")
        errors = data.assign(error_cm=(data["median"] - data["goal_m"]).abs() * 100)
        errors = errors.set_index(keys, verify_integrity=True)["error_cm"].sort_index()
        if seed_errors and not errors.index.equals(seed_errors[0].index):
            raise ValueError(f"Different trial frames or goals for seed {cell['seed']}")
        seed_errors.append(errors)
    paired = pd.concat(seed_errors, axis=1).mean(axis=1, skipna=False).rename(GRU).reset_index()
    if not np.isfinite(paired[GRU]).all():
        raise ValueError("Nonfinite GRU absolute error")
    return paired, seeds


def aggregate(paired: pd.DataFrame, methods: tuple[str, ...] = (GRU, BAYES)) -> pd.DataFrame:
    long = paired.melt(id_vars=["group", "id", "score_time_s"], value_vars=list(methods),
                       var_name="method", value_name="error_cm")
    return (long.groupby(["group", "method", "score_time_s"])["error_cm"]
            .agg(n_trials="size", mean_abs_error_cm="mean", sample_variance_cm2="var", sample_sd_cm="std")
            .reset_index())


def window_table(curves: pd.DataFrame, groups: tuple[str, ...]) -> str:
    rows = []
    for group in groups:
        subset = curves.loc[curves["group"] == group]
        for window, start, end in [("前 5 s", 0, 5), ("20 s 后", 20, np.inf), ("全时段", 0, np.inf)]:
            selected = subset.loc[(subset["score_time_s"] > start) & (subset["score_time_s"] <= end)]
            means = selected.groupby("method")["mean_abs_error_cm"].mean()
            diff = means[GRU] - means[BAYES]
            rows.append(f"| {group} | {window} | {means[GRU]:.2f} | {means[BAYES]:.2f} | {diff:+.2f} |")
    return "\n".join(rows)


def plot_curves(curves: pd.DataFrame, groups: dict[str, str], output: Path,
                styles: dict[str, tuple[str, str, str]] | None = None) -> None:
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    if styles is None:
        styles = {GRU: ("GRU + FMPE", "#1c6595", "-"), BAYES: ("连续贝叶斯（response）", "#b35319", "--")}
    settings = {"font.family": "sans-serif", "font.sans-serif": ["WenQuanYi Micro Hei", "Noto Sans CJK SC",
                "Noto Sans CJK JP", "DejaVu Sans"], "pdf.fonttype": 42, "axes.unicode_minus": False,
                "axes.spines.top": False, "axes.spines.right": False, "font.size": 11}
    with plt.rc_context(settings):
        columns = min(len(groups), 4)
        rows = (len(groups) + columns - 1) // columns
        width = {1: 5.6, 2: 11.2, 3: 14.4, 4: 16.8}[columns]
        height = 4.7 if rows == 1 else 3.0 * rows + 1.0
        fig, axes = plt.subplots(rows, columns, sharex=True, sharey=True, squeeze=False, figsize=(width, height))
        for i, (group, title) in enumerate(groups.items()):
            ax = axes.flat[i]
            subset = curves.loc[curves["group"] == group]
            for method, (label, color, line) in styles.items():
                data = subset.loc[subset["method"] == method]
                t, mean, sd = data[["score_time_s", "mean_abs_error_cm", "sample_sd_cm"]].to_numpy().T
                ax.fill_between(t, np.maximum(0, mean - sd), mean + sd, color=color, alpha=0.16, linewidth=0)
                ax.plot(t, mean, color=color, linestyle=line, linewidth=2.2, label=label)
            ax.set_title(f'{title}   (n = {int(subset["n_trials"].iloc[0])})', fontsize=14 if rows == 1 else 11)
            if i + columns >= len(groups):
                ax.set_xlabel("试验时间（s）")
            ax.grid(axis="y", alpha=0.23)
            ax.set_axisbelow(True)
            ax.margins(x=0)
        for ax in list(axes.flat)[len(groups):]:
            ax.set_visible(False)
        first = axes[0, 0]
        ylabel = "后验中位数的平均绝对误差（cm）"
        if rows == 1:
            first.set_ylabel(ylabel)
            fig.subplots_adjust(left=0.082, right=0.98, bottom=0.205, top=0.81, wspace=0.12)
        else:
            fig.supylabel(ylabel, x=0.018, fontsize=12)
            fig.subplots_adjust(left=0.065, right=0.985, bottom=0.105, top=0.915, wspace=0.12, hspace=0.28)
        first.set_xlim(0, np.ceil(curves["score_time_s"].max()))
        first.set_ylim(0, 1.05 * (curves["mean_abs_error_cm"] + curves["sample_sd_cm"]).max())
        fig.legend(*first.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 1.0),
                   ncol=len(styles), frameon=False)
        fig.text(0.5, 0.035, "阴影为各时刻试验间的 ±1 个样本标准差，下界截于 0 cm。", ha="center", fontsize=10)
        for suffix in ("png", "pdf"):
            fig.savefig(output / f"median_mae_over_time.{suffix}", dpi=220, facecolor="white")
        plt.close(fig)
