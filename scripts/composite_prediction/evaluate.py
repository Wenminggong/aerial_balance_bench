"""Identical first-episode forecast windows and paired episode bootstrap for all methods."""

from __future__ import annotations

import csv
from pathlib import Path
import numpy as np
import torch

from baselines.human_motion_estimator import AugmentRandomJerkCfg, AugmentRandomJerkEstimator
from human_prediction_impact.storage import write_json
from .fit import LEADS, episode_errors, hold
from .models import DT
from .protocol import BOOTSTRAPS, BOOTSTRAP_SEED, TEST, TRANSFER, load_sample

ALL_LEADS = np.arange(61)


def calibrated_arj(sample, spec):
    log = sample.log
    ukf = AugmentRandomJerkEstimator(
        AugmentRandomJerkCfg(**spec), log.model, len(sample.ids), "cpu", DT
    )
    offsets = torch.tensor(ALL_LEADS, dtype=torch.float32) * DT
    pred = np.empty((*sample.v.shape, len(ALL_LEADS)), np.float32)
    fallbacks = repairs = 0
    for k, (obs, v) in enumerate(zip(log.observations, log.velocity[:-1])):
        ukf.update(torch.from_numpy(obs), torch.from_numpy(v))
        pred[k] = ukf.preview_velocity(offsets).numpy()
        active = k < log.lengths
        repairs += int(ukf.covariance_repaired.numpy()[active].sum())
        fallbacks += int(ukf.fallback.numpy()[active].sum())
    return pred, dict(fallbacks=fallbacks, covariance_repairs=repairs)


def bootstrap_weights(n):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    return rng.multinomial(n, np.full(n, 1 / n), size=BOOTSTRAPS).astype(float)


def episode_mean(errors, weights):
    valid = np.isfinite(errors)
    total = weights @ np.where(valid, errors, 0.0)
    count = weights @ valid.astype(float)
    return np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)


def gain(rmse, base_rmse):
    if np.any(base_rmse[..., LEADS] <= 0) or not np.isfinite(base_rmse[..., LEADS]).all():
        raise ValueError(
            "Composite gain requires a nonzero reference and eligible episodes at all five leads"
        )
    return 100 * (1 - np.mean(rmse[..., LEADS] / base_rmse[..., LEADS], axis=-1))


def write_csv(path: Path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def evaluate_sample(s, profile, mode, role, out):
    current = hold(s, ALL_LEADS)
    count, base_mse, base_mae = episode_errors(s, current, ALL_LEADS)
    # Row zero is the observed statistic; following rows are bootstrap replicates.
    weights = np.vstack((np.ones(len(s.ids)), bootstrap_weights(len(s.ids))))
    base_rmse = np.sqrt(episode_mean(base_mse, weights))
    base_abs = episode_mean(base_mae, weights)
    artifact = dict(env_ids=s.ids, lengths=s.log.lengths, leads=ALL_LEADS, pair_counts=count)
    curves, bands, scores = [], [], {}
    tag = dict(behavior=mode, source=s.name, split=role)
    selected = profile["selected"]

    def record(method, pred):
        _, mse, mae = episode_errors(s, pred, ALL_LEADS)
        rmse = np.sqrt(episode_mean(mse, weights))
        abs_error = episode_mean(mae, weights)
        g = gain(rmse, base_rmse)
        low, high = np.quantile(g[1:], [0.025, 0.975])
        scores[method] = dict(G=float(g[0]), ci_low=float(low), ci_high=float(high))
        artifact[method + "_mse"] = mse
        artifact[method + "_mae"] = mae
        delta = rmse - base_rmse
        ci = np.nanquantile(delta[1:], [0.025, 0.975], axis=0)
        abs_ci = np.nanquantile((abs_error - base_abs)[1:], [0.025, 0.975], axis=0)
        for j in ALL_LEADS:
            curves.append(
                dict(
                    **tag,
                    method=method,
                    lead=int(j),
                    seconds=j * DT,
                    episodes=int((count[:, j] > 0).sum()),
                    pairs=int(count[:, j].sum()),
                    rmse=rmse[0, j],
                    mae=abs_error[0, j],
                    delta_rmse=delta[0, j],
                    delta_rmse_lo=ci[0, j],
                    delta_rmse_hi=ci[1, j],
                    delta_mae=abs_error[0, j] - base_abs[0, j],
                    delta_mae_lo=abs_ci[0, j],
                    delta_mae_hi=abs_ci[1, j],
                )
            )
        if mode == "random-walk" and method in ("measured", "ou", "recenter"):
            pos = np.abs(s.q)
            for label, mask in (
                ("below_0.03", pos < 0.03),
                ("0.03_to_0.08", (pos >= 0.03) & (pos < 0.08)),
                ("above_or_equal_0.08", pos >= 0.08),
            ):
                num, e, a = episode_errors(s, pred[:, :, LEADS], LEADS, mask)
                for i, lead in enumerate(LEADS):
                    eligible = num[:, i] > 0
                    bands.append(
                        dict(
                            **tag,
                            method=method,
                            displacement_m=label,
                            lead=int(lead),
                            pairs=int(num[:, i].sum()),
                            episodes=int(eligible.sum()),
                            rmse=np.sqrt(e[eligible, i].mean()) if eligible.any() else None,
                            mae=a[eligible, i].mean() if eligible.any() else None,
                        )
                    )

    record("measured", current)
    for name, spec in profile["candidates"].items():
        pred = s.predict(spec, ALL_LEADS)
        np.testing.assert_array_equal(pred[:, :, 0], s.v)
        record(name, pred)
        if name == selected:
            record("half_preview", current + 0.5 * (pred - current))
    pred, numerical = calibrated_arj(s, profile["arj"])
    record("calibrated_arj", pred)
    # Paired, same-trajectory errors are sufficient to reproduce every main CI.
    np.savez_compressed(out / f"{s.name}_{role}_episodes.npz", **artifact)
    return (
        curves,
        bands,
        dict(**tag, episodes=len(s.ids), selected=selected, scores=scores, arj_diagnostics=numerical),
    )


def score(frozen, manifest, out):
    curves, bands, summaries = [], [], []
    for mode, profile in frozen["modes"].items():
        for role, names in (("primary", [TEST[mode]]), ("transfer", TRANSFER[mode])):
            for name in names:
                sample = load_sample(name, role, manifest)
                points, strata, summary = evaluate_sample(sample, profile, mode, role, out)
                curves.extend(points)
                bands.extend(strata)
                summaries.append(summary)
                print(mode, role, name, "G", summary["scores"][profile["selected"]], flush=True)
    write_csv(out / "leads.csv", curves)
    write_csv(out / "displacement.csv", bands)
    write_json(out / "scores.json", summaries)
    return curves, bands, summaries
