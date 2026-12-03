"""Fit using whole first episodes. Development losses have equal weight per recording."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.optimize import minimize_scalar

from .models import CausalHistory, FEATURES, KNOTS, feedback, forecast

LEADS = np.array([6, 18, 30, 48, 60])
REGULARIZATION = (0.001, 0.01, 0.1, 1.0, 10.0)


@dataclass
class Sample:
    name: str
    ids: np.ndarray
    log: object
    features: np.ndarray

    @classmethod
    def prepare(cls, name, ids, log):
        state = CausalHistory(len(ids))
        features = np.empty((*log.observations.shape[:2], len(FEATURES["history"])))
        for t, obs in enumerate(log.observations):
            state.update(obs, log.velocity[t])
            features[t] = state.features("history")
        return cls(name, ids, log, features)

    @property
    def v(self):
        return self.log.velocity[:-1].astype(np.float64, copy=False)

    @property
    def q(self):
        return self.features[:, :, 6]

    def predict(self, spec, leads):
        drift = features = None
        if spec["kind"] == "recenter":
            raw = self.v + feedback(self.q, spec["gain"], spec["deadzone"])
            drift = np.empty_like(raw)
            drift[0] = raw[0]
            for t in range(1, len(raw)):
                drift[t] = drift[t - 1] + spec["alpha"] * (raw[t] - drift[t - 1])
        elif spec["kind"] == "feedback":
            features = self.features[:, :, : len(FEATURES[spec["variant"]])]
        return forecast(spec, self.v, self.q, drift, features, leads)


def episode_errors(sample, pred, leads, origin_mask=None):
    """Episode x lead arrays. Zero eligible pairs produce NaN, never a synthetic zero error."""
    n = len(sample.ids)
    shape = (n, len(leads))
    count = np.zeros(shape, dtype=np.int64)
    mse, mae = np.full(shape, np.nan), np.full(shape, np.nan)
    lengths = sample.log.lengths
    for i, lead in enumerate(leads):
        end = min(len(pred), len(sample.log.velocity) - lead)
        if end <= 0:
            continue
        times = np.arange(end)[:, None]
        valid = (times < lengths) & (times + lead <= lengths)
        if origin_mask is not None:
            valid &= origin_mask[:end]
        diff = np.where(valid, pred[:end, :, i] - sample.log.velocity[lead : lead + end], 0.0)
        count[:, i] = valid.sum(axis=0)
        for metric, values in ((mse, diff**2), (mae, np.abs(diff))):
            np.divide(values.sum(axis=0), count[:, i], out=metric[:, i], where=count[:, i] > 0)
    return count, mse, mae


def hold(sample, leads):
    return np.broadcast_to(sample.v[:, :, None], (*sample.v.shape, len(leads)))


def baseline_rmse(samples):
    return [np.sqrt(np.nanmean(episode_errors(s, hold(s, LEADS), LEADS)[1], axis=0)) for s in samples]


def relative_loss(samples, baselines, spec):
    ratios = []
    for s, baseline in zip(samples, baselines):
        pred = s.predict(spec, LEADS)
        mse = episode_errors(s, pred, LEADS)[1]
        ratios.append(np.sqrt(np.nanmean(mse, axis=0)) / baseline)
    if not np.isfinite(ratios).all():
        raise ValueError(
            "Training/development gain requires valid pairs and nonzero baseline at every target lead"
        )
    return float(np.mean(ratios))


def fit_random_walk(train, dev):
    train_hold, dev_hold = baseline_rmse(train), baseline_rmse(dev)

    def loss(rate):
        return relative_loss(train, train_hold, {"kind": "ou", "rate": rate})

    fitted = minimize_scalar(loss, bounds=(0, 6), method="bounded")
    rate = min((0.0, float(fitted.x), 6.0), key=loss)
    ou = {"kind": "ou", "rate": rate}
    trials = []
    for gain, deadzone, rate, alpha in product(
        (2.0, 3.0, 4.0), (0.03, 0.055, 0.08), (0.1, 0.2, 0.3), (0.25, 0.5, 1.0)
    ):
        spec = dict(kind="recenter", gain=gain, deadzone=deadzone, rate=rate, alpha=alpha)
        trials.append({"spec": spec, "train_loss": relative_loss(train, train_hold, spec)})
    recenter = min(trials, key=lambda t: t["train_loss"])["spec"]
    candidates = {"ou": ou, "recenter": recenter}
    losses = {k: relative_loss(dev, dev_hold, spec) for k, spec in candidates.items()}
    selected = "recenter" if losses["recenter"] <= losses["ou"] - 0.01 else "ou"
    return dict(
        selected=selected,
        candidates=candidates,
        development_loss=losses,
        ou_train_loss=loss(ou["rate"]),
        recenter_grid=trials,
    )


def sample_weights(sample, lead):
    lengths = sample.log.lengths
    counts = np.maximum(0, np.minimum(lengths, lengths + 1 - lead))
    end = max(0, min(len(sample.features), len(sample.log.velocity) - lead))
    if not (counts > 0).any():
        raise ValueError(f"No valid training pairs at lead {lead} in {sample.name}")
    return (np.arange(end)[:, None] < counts) / np.maximum(1, counts) / (counts > 0).sum()


def fit_cooperative(train, dev):
    # Weighted moments of training-origin features. Each episode and condition contributes equally.
    weights = [sample_weights(s, 0) for s in train]
    mean = np.mean([np.einsum("tn,tnf->f", w, s.features) for s, w in zip(train, weights)], axis=0)
    variance = np.mean(
        [np.einsum("tn,tnf->f", w, (s.features - mean) ** 2) for s, w in zip(train, weights)], axis=0
    )
    scale = np.sqrt(variance)
    scale[scale < 1e-12] = 1.0
    design = []
    for s in train:
        x = (s.features - mean) / scale
        design.append(np.concatenate((np.ones((*x.shape[:2], 1)), x), axis=-1))

    grams, rhs = [], []
    for lead in KNOTS[1:]:
        matrices, vectors = [], []
        for x, s in zip(design, train):
            w = sample_weights(s, lead)
            end = len(w)
            y = s.log.velocity[lead : lead + end] - s.v[:end]
            flat = x[:end].reshape(-1, x.shape[-1])
            weighted = (w[:, :, None] * x[:end]).reshape(flat.shape)
            matrices.append(weighted.T @ flat)
            vectors.append(weighted.T @ y.ravel())
        grams.append(np.mean(matrices, axis=0))
        rhs.append(np.mean(vectors, axis=0))

    dev_hold = baseline_rmse(dev)
    candidates, losses, trials = {}, {}, []
    for variant, names in FEATURES.items():
        n = len(names)
        penalty = np.diag([0.0] + [1.0] * n)
        for reg in REGULARIZATION:
            coeff = np.zeros((len(KNOTS), n + 1))
            for j, (g, b) in enumerate(zip(grams, rhs), start=1):
                coeff[j] = np.linalg.solve(g[: n + 1, : n + 1] + reg * penalty, b[: n + 1])
            spec = dict(
                kind="feedback",
                variant=variant,
                regularization=reg,
                mean=mean[:n].tolist(),
                scale=scale[:n].tolist(),
                weights=coeff.tolist(),
            )
            loss = relative_loss(dev, dev_hold, spec)
            trials.append(dict(variant=variant, regularization=reg, development_loss=loss))
            if variant not in losses or loss < losses[variant]:
                candidates[variant], losses[variant] = spec, loss
    best_loss = min(losses.values())
    selected = next(k for k in FEATURES if losses[k] <= best_loss + 0.01)
    return dict(selected=selected, candidates=candidates, development_loss=losses, ridge_grid=trials)
