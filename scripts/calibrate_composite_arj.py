"""Offline 60 Hz ARJ parameter search and paired evaluation on recorded first episodes."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import h5py
import numpy as np
from numba import njit
from scipy.stats import qmc
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baselines.human_motion_estimator import AugmentRandomJerkCfg, AugmentRandomJerkEstimator

RESULTS = ROOT / "human_prediction_impact/results"
RW = RESULTS / "random-walk_300_5fcf7d1704037010/runs"
LEGACY = ROOT / "logs/human_drone_collaboration"
SOURCES = {
    "rw_d18": RW / "d18_tau000_n30/measured_velocity/attempt_001/rollout.h5",
    "rw_d0": RW / "d00_tau000_n30/measured_velocity/attempt_001/rollout.h5",
    "rw_legacy": LEGACY / "reactive_control/random_human_vel_0.1/rollout.npz",
    "coop_measured": LEGACY / "constant_human_measurement/cooperative_human/rollout.npz",
    "coop_reactive": LEGACY / "reactive_control/cooperative_human/rollout.npz",
}
CALIBRATION = RESULTS / "arj_composite_calibration"
for mode, key in (("cooperative", "coop_seed1907"), ("random-walk", "rw_seed1907")):
    SOURCES[key] = CALIBRATION / "seed1907" / mode / "rollout.h5"
SOURCES["coop_seed2909"] = CALIBRATION / "seed2909/cooperative/rollout.h5"
TRAIN = {"random-walk": "rw_d18", "cooperative": "coop_measured"}
SCORE_LEADS = np.array([6, 18, 30, 48, 60])
DT = 1 / 60
BASE = AugmentRandomJerkCfg()


@dataclass
class Recording:
    observations: np.ndarray
    velocity: np.ndarray  # Includes final physical boundary.
    model: SimpleNamespace
    lengths: np.ndarray


def recording(name, ids, *, path=None):
    path = SOURCES[name] if path is None else path
    if path.suffix == ".h5":
        with h5py.File(path) as f:
            meta = json.loads(f.attrs["metadata"])
            lengths = f["lengths"][:][ids]
            assert f.attrs["complete"] and np.all((lengths > 0) & (lengths <= len(f["data/observations"])))
            assert np.isclose(meta["dt"], DT)
            model = meta["resolved_policy"]["resolved_policy_config"]["model"]
            data = f["data"]
            obs = data["observations"][:][:, ids, :11]
            pre = data["actual_human_velocity_pre"][:][:, ids]
            if meta["method"] != "reactive":
                active = np.arange(len(pre))[:, None] < lengths
                np.testing.assert_array_equal(pre[active], data["human_measurement"][:][:, ids][active])
            post = data["human_vel_z"][:][:, ids]
    else:
        meta = yaml.safe_load(path.with_name("resolved_run.yaml").read_text())
        assert np.isclose(meta["control_step_dt"], DT)
        model = meta["resolved_policy_config"]["model"]
        with np.load(path) as f:
            done = (f["terminated"] | f["truncated"])[:, ids]
            assert done.any(axis=0).all()
            lengths = done.argmax(axis=0) + 1
            assert (
                list(f["observation_fields"][:11])
                == "pb vb ab theta omega alpha drz vrz arz pg a_prev".split()
            )
            obs = f["observations"][:, ids, :11]
            valid_next = np.arange(1, len(done))[:, None] < lengths
            np.testing.assert_array_equal(obs[1:, :, 0][valid_next], f["step_pb"][:-1, ids][valid_next])
            post = f["step_human_vel_z"][:, ids]
            # Legacy reactive logs omit pre-action hand speed. The reset sets it to zero.
            pre = np.vstack((np.zeros_like(post[:1]), post[:-1]))
            if "acados_nmpc_human_velocity_z_used" in f:
                active = np.arange(len(done))[:, None] < lengths
                np.testing.assert_array_equal(
                    f["acados_nmpc_human_velocity_z_used"].reshape(len(done), -1)[:, ids][active], pre[active]
                )
    valid = np.arange(len(pre) - 1)[:, None] + 1 < lengths
    np.testing.assert_array_equal(pre[1:][valid], post[:-1][valid])
    active = np.arange(len(pre))[:, None] < lengths
    assert obs.shape == (len(pre), len(ids), 11)
    assert np.isfinite(obs[active]).all() and np.isfinite(post[active]).all() and np.isfinite(pre[:1]).all()
    obs[~active] = post[~active] = 0.0
    return Recording(
        np.ascontiguousarray(obs),
        np.ascontiguousarray(np.vstack((pre[:1], post))),
        SimpleNamespace(**model),
        lengths,
    )


def config(params):
    decay, qv, qa, qj, pv, pa, pj = params[:7]
    rv, qtheta, rw = (
        params[7:]
        if len(params) > 7
        else (
            BASE.measurement_covariance_diag[-1],
            BASE.process_covariance_diag[2],
            BASE.measurement_covariance_diag[3],
        )
    )
    return replace(
        BASE,
        lambda_j=float(decay),
        process_covariance_diag=(*BASE.process_covariance_diag[:2], qtheta, qv, qa, qj),
        measurement_covariance_diag=(*BASE.measurement_covariance_diag[:3], rw, rv),
        initial_covariance_diag=(*BASE.initial_covariance_diag[:3], pv, pa, pj),
    )


@njit
def screen_mse(speed, leads, decay, q, p):
    """Search surrogate: velocity-only, exact time-varying KF for the linear human block."""
    dt = 1 / 60
    b = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -decay]]) * dt
    f = np.eye(3) + b + b @ b / 2 + b @ b @ b / 6 + b @ b @ b @ b / 24
    s = leads * dt
    c = (s * decay + np.expm1(-s * decay)) / decay**2
    x = np.zeros((3, speed.shape[1]))
    x[0] = speed[0]
    err = np.zeros(len(leads))
    for k in range(speed.shape[0] - 1):
        if k:
            p = f @ p @ f.T + q
            gain = p[:, 0].copy() / (p[0, 0] + 1e-6)
            p -= np.outer(gain, p[0, :])
            p = (p + p.T) * 0.5
            x = f @ x
            x += np.outer(gain, speed[k] - x[0])
        for i in range(len(leads)):
            if k + leads[i] < len(speed):
                for e in range(speed.shape[1]):
                    delta = x[0, e] + s[i] * x[1, e] + c[i] * x[2, e] - speed[k + leads[i], e]
                    err[i] += delta * delta
    return err / ((len(speed) - leads) * speed.shape[1])


def candidates():
    # Variances are in physical units per update. Include near-persistence filters.
    lo = [-0.3, -15, -15, -15, -15, -15, -15]
    hi = [1.8, -3, -3, 0, -3, -0.5, -0.5]
    points = qmc.Sobol(7, scramble=True, seed=617).random_base2(10)
    return 10 ** qmc.scale(points, lo, hi)


def split_ids(size, train):
    # Archived cooperative reactive/measured trajectories share episode IDs.
    return np.arange(0 if train else 1, size, 2)


def screen(out):
    for mode, source in TRAIN.items():
        ids = split_ids(300 if mode == "random-walk" else 100, True)
        log = recording(source, ids)
        v = log.velocity.astype(np.float64)
        hold = np.array([((v[l:] - v[:-l]) ** 2).mean() for l in SCORE_LEADS])
        rows = []
        for par in candidates():
            errors = screen_mse(v, SCORE_LEADS, par[0], np.diag(par[1:4]), np.diag(par[4:]))
            ratios = np.sqrt(errors / hold)
            rows.append(
                dict(
                    params=list(par),
                    ratios=ratios.tolist(),
                    score=float(ratios.mean()),
                    worst=float(ratios.max()),
                )
            )
        rows.sort(key=lambda x: x["score"])
        (out / f"{mode}_screen.json").write_text(json.dumps(rows, indent=1) + "\n")
        print(
            mode, "surrogate top", rows[0], "best worst", min(rows, key=lambda x: x["worst"]), flush=True
        )


@njit
def coupled_mse(x0, inputs, targets, leads, f, q, p, r, c):
    """Linearized six-state screen with independent scalar measurement updates."""
    x = x0.copy()
    cols = (0, 1, 2, 3)
    err = np.zeros(len(leads))
    s = leads / 60.0
    for k in range(inputs.shape[0]):
        if k:
            x = f @ x + inputs[k, :6]
            p = f @ p @ f.T + q
            for m in range(4):
                j = cols[m]
                gain = p[:, j].copy() / (p[j, j] + r[m])
                x += np.outer(gain, inputs[k, 6 + m] - x[j])
                p -= np.outer(gain, p[j, :])
                p = (p + p.T) * 0.5
        for i in range(len(leads)):
            if k + leads[i] < targets.shape[0]:
                for e in range(targets.shape[1]):
                    delta = x[3, e] + s[i] * x[4, e] + c[i] * x[5, e] - targets[k + leads[i], e]
                    err[i] += delta * delta
    return err / ((len(targets) - leads) * targets.shape[1])


def coupled_screen(out, *, target_domain=False):
    # The extra channels are scored here on tuning IDs, before opening holdouts.
    # The complete nonlinear geometry is restored in the finalist replay.
    points = qmc.Sobol(10, scramble=True, seed=618).random_base2(10)
    pars = 10 ** qmc.scale(
        points,
        [-0.3, -13, -15, -15, -14, -12, -12, -10, -12, -10],
        [1.8, -3, -3, 0, -3, -0.5, -0.5, -3, -4, -2],
    )
    cases = (
        [("coop_target", "coop_seed1907", np.arange(0, 48, 2))]
        if target_domain
        else [
            (mode, source, split_ids(300 if mode == "random-walk" else 100, True)[::2])
            for mode, source in TRAIN.items()
        ]
    )
    for mode, source, ids in cases:
        log = recording(source, ids)
        o = log.observations.astype(float)
        v = log.velocity.astype(float)
        L = log.model.plank_length
        beta = np.arcsin(np.clip(L / log.model.rope_length * (1 - np.cos(o[:, :, 3])), -1, 1))
        indirect = o[:, :, 7] + o[:, :, 4] * L * np.cos(beta - o[:, :, 3]) / np.cos(beta)
        # RK4 with interpolated drone input: the drone enters only theta and
        # downstream vb/pb in this linearization; these forcing terms are fixed.
        inputs = np.zeros((len(o), 10, o.shape[1]))
        vr = o[:, :, 7]
        g = log.model.gravity / (1 + log.model.ball_inertia_ratio)
        inputs[1:, 2] = -DT * (vr[1:] + vr[:-1]) / (2 * L)
        inputs[1:, 1] = g * DT**2 / L * (vr[:-1] / 3 + vr[1:] / 6)
        inputs[1:, 0] = g * DT**3 / L * (vr[:-1] / 8 + vr[1:] / 24)
        inputs[:, 6:9] = o[:, :, [0, 1, 3]].transpose(0, 2, 1)
        x0 = np.zeros((6, o.shape[1]))
        x0[:3] = inputs[0, 6:9]
        x0[3] = v[0]
        hold = hold_errors(v, SCORE_LEADS).mean(axis=1)
        rows = []
        for par in pars:
            decay, qv, qa, qj, pv, pa, pj, rv, qtheta, rw = par
            b = np.zeros((6, 6))
            b[0, 1], b[1, 2], b[2, 3], b[3, 4], b[4, 5], b[5, 5] = 1, -g, 1 / L, 1, 1, -decay
            b *= DT
            f = np.eye(6) + b + b @ b / 2 + b @ b @ b / 6 + b @ b @ b @ b / 24
            ri = L**2 * rw
            inputs[:, 9] = (rv * indirect + ri * v[:-1]) / (rv + ri)
            r = np.array([*BASE.measurement_covariance_diag[:3], rv * ri / (rv + ri)])
            q = np.diag([*BASE.process_covariance_diag[:2], qtheta, qv, qa, qj])
            p = np.diag([*BASE.initial_covariance_diag[:3], pv, pa, pj])
            z = SCORE_LEADS * DT * decay
            errors = coupled_mse(x0, inputs, v, SCORE_LEADS, f, q, p, r, (z + np.expm1(-z)) / decay**2)
            ratios = np.sqrt(errors / hold)
            rows.append(
                dict(
                    params=list(par),
                    ratios=ratios.tolist(),
                    score=float(ratios.mean()),
                    worst=float(ratios.max()),
                )
            )
        rows.sort(key=lambda x: x["score"])
        (out / f"{mode}_coupled.json").write_text(json.dumps(rows, indent=1) + "\n")
        print(mode, "coupled top", rows[0], "best worst", min(rows, key=lambda x: x["worst"]), flush=True)


def replay(log, cfg, leads, *, posterior_speed=None):
    obs = torch.from_numpy(log.observations)
    v = torch.from_numpy(log.velocity)
    ukf = AugmentRandomJerkEstimator(cfg, log.model, obs.shape[1], "cpu", DT)
    offsets = torch.tensor(leads, dtype=torch.float32) * DT
    squared = np.zeros((len(leads), obs.shape[1]))
    repairs = fallbacks = 0
    for k in range(len(obs)):
        ukf.update(obs[k], v[k])
        pred = ukf.preview_velocity(offsets).T.numpy().astype(np.float64)
        if posterior_speed is not None:
            posterior_speed[k] = ukf.state[:, 3].to(torch.float32).numpy()
        mask = k + leads < len(v)
        active = k < log.lengths
        valid = active & (k + leads[mask, None] <= log.lengths)
        squared[mask] += np.where(valid, (pred[mask] - log.velocity[k + leads[mask]]) ** 2, 0.0)
        repairs += int(ukf.covariance_repaired.numpy()[active].sum())
        fallbacks += int(ukf.fallback.numpy()[active].sum())
    return squared / np.minimum(log.lengths, log.lengths + 1 - leads[:, None]), fallbacks, repairs


def hold_errors(v, leads, lengths=None, *, current=None):
    v = v.astype(np.float64)
    current = v[:-1] if current is None else current.astype(np.float64)
    lengths = np.full(v.shape[1], len(v) - 1) if lengths is None else lengths
    result = []
    for lead in leads:
        counts = np.minimum(lengths, lengths + 1 - lead)
        samples = min(len(current), len(v) - lead)
        error = (current[:samples] - v[lead : lead + samples]) ** 2
        result.append(np.where(np.arange(samples)[:, None] < counts, error, 0.0).sum(axis=0) / counts)
    return np.stack(result)


def finalists(out):
    for mode, source in TRAIN.items():
        rows = json.loads((out / f"{mode}_screen.json").read_text())
        # Consider both the mean and the least favorable lead. Deduplicate profiles.
        coupled = json.loads((out / f"{mode}_coupled.json").read_text())
        shortlist = (
            rows[:2]
            + sorted(rows, key=lambda x: x["worst"])[:1]
            + coupled[:4]
            + sorted(coupled, key=lambda x: x["worst"])[:4]
        )
        pars = list(dict.fromkeys(tuple(row["params"]) for row in shortlist))
        # Round search points before verification; prefer reproducible, simple variances.
        pars = list(dict.fromkeys(tuple(float(f"{x:.0e}") for x in par) for par in pars))
        pars += [
            (5.0, 2e-5, 1e-11, 1e-10, 1e-6, 1e-8, 1e-8),
            (5.0, 1e-4, 1e-11, 1e-10, 1e-6, 1e-8, 1e-8, 1e-6, 1e-5, 1e-6),
        ]
        v = recording(source, split_ids(300 if mode == "random-walk" else 100, True))
        hold = hold_errors(v.velocity, SCORE_LEADS).mean(axis=1)
        scored = []
        for par in pars:
            cfg = config(par)
            err, fallback, repair = replay(v, cfg, SCORE_LEADS)
            ratios = np.sqrt(err.mean(axis=1) / hold)
            scored.append(
                dict(
                    params=par,
                    ratios=ratios.tolist(),
                    score=ratios.mean(),
                    worst=ratios.max(),
                    fallbacks=fallback,
                    repairs=repair,
                )
            )
        # Prefer a uniform improvement across the target leads whenever achievable.
        feasible = [row for row in scored if row["fallbacks"] == 0]
        uniform = [row for row in feasible if row["worst"] < 1]
        best = min(uniform or feasible, key=lambda row: row["score"])
        print(mode, "selected", best, flush=True)
        (out / f"{mode}_selection.json").write_text(
            json.dumps(dict(selected=asdict(config(best["params"])), trials=scored), indent=2) + "\n"
        )


def refine_cooperative(out):
    """Recalibrate on historical D4 and target D18 with equal weight per condition."""
    coupled_screen(out, target_domain=True)
    old = json.loads((out / "cooperative_coupled.json").read_text())
    target = {
        tuple(row["params"]): row for row in json.loads((out / "coop_target_coupled.json").read_text())
    }
    rows = []
    for row in old:
        training = target[tuple(row["params"])]
        ratios = np.array([row["ratios"], training["ratios"]])
        rows.append((ratios.mean(), ratios.max(), tuple(float(f"{p:.0e}") for p in row["params"])))
    shortlist = sorted(rows)[:4] + sorted(rows, key=lambda x: x[1])[:5]
    initial = json.loads((out / "cooperative_selection.json").read_text())
    selected = initial["selected"]
    old_best = (
        selected["lambda_j"],
        *selected["process_covariance_diag"][3:],
        *selected["initial_covariance_diag"][3:],
        selected["measurement_covariance_diag"][4],
        selected["process_covariance_diag"][2],
        selected["measurement_covariance_diag"][3],
    )
    profiles = list(dict.fromkeys([tuple(old_best)] + [row[-1] for row in shortlist]))
    logs = [recording("coop_measured", split_ids(100, True)), recording("coop_seed1907", np.arange(48))]
    results = []
    for par in profiles:
        ratios = []
        fallbacks = repairs = 0
        for log in logs:
            err, f, r = replay(log, config(par), SCORE_LEADS)
            hold = hold_errors(log.velocity, SCORE_LEADS, log.lengths)
            ratios.append(np.sqrt(err.mean(axis=1) / hold.mean(axis=1)))
            fallbacks += f
            repairs += r
        ratios = np.array(ratios)
        results.append(
            dict(
                params=par,
                score=ratios.mean(),
                worst=ratios.max(),
                ratios=ratios.tolist(),
                fallbacks=fallbacks,
                repairs=repairs,
            )
        )
    feasible = [row for row in results if row["fallbacks"] == 0]
    uniform = [row for row in feasible if row["worst"] < 1]
    # If all have tradeoffs, minimize worst-lead degradation across the two domains.
    best = (
        min(uniform, key=lambda row: row["score"])
        if uniform
        else min(feasible, key=lambda row: row["worst"])
    )
    (out / "cooperative_target_selection.json").write_text(
        json.dumps(dict(selected=asdict(config(best["params"])), trials=results), indent=2) + "\n"
    )
    print("cooperative D4+D18 frozen", best, flush=True)


def validate(out, *, new_seed=False):
    leads = np.arange(61)
    for mode, sources in (
        ("random-walk", ["rw_d18", "rw_d0", "rw_legacy"]),
        ("cooperative", ["coop_measured", "coop_reactive"]),
    ):
        selection = "cooperative_target_selection" if mode == "cooperative" else "random-walk_selection"
        best = AugmentRandomJerkCfg(**json.loads((out / f"{selection}.json").read_text())["selected"])
        if new_seed:
            sources = ["rw_seed1907" if mode == "random-walk" else "coop_seed2909"]
        for source in sources:
            n = 48 if new_seed else (300 if source.startswith("rw_d") else 100)
            ids = np.arange(n) if new_seed or source == "rw_legacy" else split_ids(n, False)
            log = recording(source, ids)
            hold = hold_errors(log.velocity, leads, log.lengths)
            index = np.random.default_rng(801).integers(len(ids), size=(5000, len(ids)))
            rows = []
            posterior_speed = np.empty_like(log.velocity[:-1])
            tuned = replay(log, best, leads, posterior_speed=posterior_speed)
            posterior_hold = hold_errors(log.velocity, leads, log.lengths, current=posterior_speed)
            for label, (error, fallback, repair) in [
                ("measured", (hold, 0, 0)),
                ("sine_default", replay(log, BASE, leads)),
                ("tuned", tuned),
                ("tuned_current_held", (posterior_hold, *tuned[1:])),
            ]:
                for lead, mse in enumerate(error):
                    diff = np.sqrt(mse[index].mean(axis=1)) - np.sqrt(hold[lead, index].mean(axis=1))
                    lo, hi = np.quantile(diff, [0.025, 0.975])
                    rows.append(
                        dict(
                            source=source,
                            method=label,
                            lead=lead,
                            episodes=len(ids),
                            pairs=int(np.minimum(log.lengths, log.lengths + 1 - lead).sum()),
                            rmse=np.sqrt(mse.mean()),
                            hold_rmse=np.sqrt(hold[lead].mean()),
                            delta_ci_low=lo,
                            delta_ci_high=hi,
                            fallbacks=fallback,
                            repairs=repair,
                        )
                    )
            path = out / f"{source}_holdout.csv"
            with path.open("w") as stream:
                wr = csv.DictWriter(stream, fieldnames=list(rows[0]))
                wr.writeheader()
                wr.writerows(rows)
            print(
                source,
                [
                    (r["lead"], round(r["rmse"], 6), round(r["hold_rmse"], 6))
                    for r in rows
                    if r["method"] == "tuned" and r["lead"] in SCORE_LEADS
                ],
                flush=True,
            )


def validate_seed(out):
    validate(out, new_seed=True)
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9, 3.6), layout="constrained")
    panels = [("rw_seed1907", "Random-walk", 1e6, "µm/s"), ("coop_seed2909", "Cooperative", 1e3, "mm/s")]
    for ax, (name, title, scale, unit) in zip(fig.subplots(1, 2), panels):
        with (out / f"{name}_holdout.csv").open() as stream:
            rows = [
                row for row in csv.DictReader(stream) if row["method"] == "tuned" and int(row["lead"]) > 0
            ]
        time = [int(row["lead"]) * DT for row in rows]
        difference = [(float(row["rmse"]) - float(row["hold_rmse"])) * scale for row in rows]
        ax.axhline(0, color="0.35", linewidth=0.8)
        ax.fill_between(
            time,
            [float(r["delta_ci_low"]) * scale for r in rows],
            [float(r["delta_ci_high"]) * scale for r in rows],
            color="#d3e5f1",
        )
        ax.plot(time, difference, color="#176190")
        ax.set(title=title, xlabel="Lead time (s)", ylabel=f"RMSE difference ({unit})")
        ax.set_xlim(0, 1)
    fig.savefig(out / "heldout_rmse_difference.png", dpi=180)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=[
            "screen",
            "coupled_screen",
            "finalists",
            "refine_cooperative",
            "validate",
            "validate_seed",
            "all",
        ],
    )
    parser.add_argument("--out", type=Path, default=RESULTS / "arj_composite_calibration")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    for fn in (screen, coupled_screen, finalists, refine_cooperative, validate, validate_seed):
        if args.stage in (fn.__name__, "all"):
            fn(args.out)
