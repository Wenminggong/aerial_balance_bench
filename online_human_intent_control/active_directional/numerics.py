"""Adaptive continuous quadrature; panels are caches, never goal hypotheses."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from collections.abc import Callable

import numpy as np
from numpy.polynomial import legendre as leg
from scipy.optimize import brentq, minimize_scalar
from scipy.special import roots_legendre


@dataclass(frozen=True)
class NumericalConfig:
    relative_tolerance: float = 1e-8
    absolute_tolerance: float = 1e-10
    quantile_tolerance: float = 1e-7
    initial_panels: int = 16
    max_panels: int = 256
    retry_panels: int = 1024

    def __post_init__(self):
        if not (0 < self.relative_tolerance < 1 and 0 < self.absolute_tolerance < 1
                and 0 < self.quantile_tolerance < .01):
            raise ValueError("Invalid integration tolerances")
        if not (2 <= self.initial_panels <= self.max_panels <= self.retry_panels):
            raise ValueError("Invalid integration panel budgets")


class NumericalError(RuntimeError):
    def __init__(self, message: str, diagnostics: dict):
        super().__init__(message)
        self.diagnostics = diagnostics


RULES = {n: roots_legendre(n) for n in (16, 32)}
PROJ = {n: (leg.legvander(RULES[n][0], n - 1).T * RULES[n][1])
        * ((2 * np.arange(n) + 1) / 2)[:, None] for n in RULES}
LOW_AT_HIGH = leg.legvander(RULES[32][0], 15)
CDF_VALIDATION = leg.legvander(np.r_[-1., RULES[32][0], 1.], 32)


class ContinuousQuadrature:
    """Integrate exp(log_density), optional moments, and a continuous CDF.

    A 16/32 rule discrepancy AND an L1 interpolation discrepancy drive subdivision.
    Every moment has its own error check. Full support is retained on every retry.
    """

    def __init__(self, log_density: Callable, *, lower=0., upper=.7,
                 config: NumericalConfig | None = None, hints=(), features=None):
        self.cfg = config or NumericalConfig()
        self.lower, self.upper = float(lower), float(upper)
        self.log_density, self.features = log_density, features
        if not self.lower < self.upper:
            raise ValueError("Empty support")
        knots = np.unique(np.r_[np.linspace(lower, upper, self.cfg.initial_panels + 1),
                                [h for h in hints if lower < h < upper]])
        # Locate local peaks in each initial panel, including boundary concentrations.
        probe = np.unique(np.r_[knots, (knots[:-1] + knots[1:]) / 2])
        values = np.asarray(log_density(probe), dtype=np.float64)
        if values.shape != probe.shape or not np.isfinite(values).all():
            raise NumericalError("Nonfinite log density", {"probe": probe.tolist()})
        peaks = []
        for i in range(1, len(probe) - 1):
            if values[i] > values[i - 1] and values[i] > values[i + 1]:
                opt = minimize_scalar(lambda x: -float(log_density(np.asarray(x))),
                                      bounds=(probe[i - 1], probe[i + 1]), method="bounded",
                                      options={"xatol": 1e-12})
                peaks.append(float(opt.x))
        self.shift = float(max(values.max(), max((float(log_density(np.asarray(x))) for x in peaks), default=-np.inf)))
        self.mode_points = np.asarray([self.lower, *peaks, self.upper])
        knots = np.unique(np.r_[knots, peaks])
        for retry, budget in enumerate((self.cfg.max_panels, self.cfg.retry_panels)):
            try:
                self._fit(knots, budget)
                self.diagnostics["retries"] = retry
                self._validate_cdf()
                return
            except NumericalError as exc:
                if retry:
                    raise NumericalError(str(exc), {**exc.diagnostics, "retries": retry,
                                                   "config": asdict(self.cfg)}) from exc

    def _rule(self, left, right, order):
        nodes, weights = RULES[order]
        half = (right - left) / 2
        x = (left + right)[:, None] / 2 + half[:, None] * nodes
        logs = np.asarray(self.log_density(x), dtype=np.float64)
        if not np.isfinite(logs).all():
            raise NumericalError("Nonfinite quadrature density", {})
        if logs.max() > self.shift + 20:
            self.shift = float(logs.max())
            return None
        density = np.exp(logs - self.shift)
        # First moment gives entropy/KL without another unverified integral.
        channels = [np.ones_like(x), logs - self.shift]
        if self.features is not None:
            feature = np.asarray(self.features(x), dtype=np.float64)
            if feature.shape[:2] != x.shape or not np.isfinite(feature).all():
                raise NumericalError("Invalid moment integrand", {})
            channels.extend(np.moveaxis(feature, -1, 0))
        integrands = density[..., None] * np.stack(channels, axis=-1)
        integrals = np.einsum("pnc,n,p->pc", integrands, weights, half)
        return x, integrands, integrals

    def _fit(self, knots, budget):
        left, right = knots[:-1].copy(), knots[1:].copy()
        while True:
            low, high = self._rule(left, right, 16), self._rule(left, right, 32)
            if low is None or high is None:
                continue
            # Both calls must use the same shift.
            coeff_low = np.einsum("kn,pnc->pkc", PROJ[16], low[1])
            interpolated = np.einsum("nk,pkc->pnc", LOW_AT_HIGH, coeff_low)
            discrepancy = np.einsum("pnc,n,p->pc", np.abs(high[1] - interpolated),
                                    RULES[32][1], (right - left) / 2)
            errors = np.maximum(np.abs(high[2] - low[2]), discrepancy)
            totals = high[2].sum(axis=0)
            tolerances = self.cfg.absolute_tolerance + self.cfg.relative_tolerance * np.abs(totals)
            missed = np.zeros(len(left), dtype=bool)
            sampled_max = np.max(self.log_density(high[0]), axis=1)
            for mode in self.mode_points:
                ix = (left <= mode) & (mode <= right)
                missed[ix] |= sampled_max[ix] < float(self.log_density(np.asarray(mode))) - 2
            if (totals[0] <= 0 and not missed.any()) or not np.isfinite(totals).all():
                raise NumericalError("Invalid normalizer", {"totals": totals.tolist()})
            self.diagnostics = {"panels": len(left), "scaled_integrals": totals.tolist(),
                                "absolute_errors": errors.sum(axis=0).tolist(),
                                "tolerances": tolerances.tolist(), "log_shift": self.shift}
            if np.all(errors.sum(axis=0) <= tolerances) and not missed.any():
                self.left, self.right, self.integrals = left, right, high[2]
                self.total, self.nodes = totals, high[0]
                self.density_coeff = np.einsum("kn,pn->pk", PROJ[32], high[1][..., 0])
                self.cdf_coeff = leg.legint(self.density_coeff, axis=1)
                self.cdf_at_minus_one = np.array([leg.legval(-1., c) for c in self.cdf_coeff])
                self.prefix = np.r_[0., np.cumsum(high[2][:, 0])]
                self.log_normalizer = self.shift + np.log(totals[0])
                return
            if len(left) >= budget:
                raise NumericalError("Adaptive quadrature panel budget exhausted", self.diagnostics)
            priority = np.max(errors / tolerances, axis=1)
            priority[missed] = np.inf
            count = min(max(1, int(np.count_nonzero(priority > 1 / len(left)))), budget - len(left))
            split = np.argsort(priority)[-count:]
            knots = np.unique(np.r_[left, right, (left[split] + right[split]) / 2])
            left, right = knots[:-1], knots[1:]

    def cdf(self, x: float) -> float:
        if x <= self.lower:
            return 0.
        if x >= self.upper:
            return 1.
        i = min(int(np.searchsorted(self.right, x, side="left")), len(self.left) - 1)
        half = (self.right[i] - self.left[i]) / 2
        z = (x - self.left[i]) / half - 1
        partial = half * (leg.legval(z, self.cdf_coeff[i]) - self.cdf_at_minus_one[i])
        return float((self.prefix[i] + partial) / self.total[0])

    def quantile(self, probability: float) -> float:
        if not 0 <= probability <= 1:
            raise ValueError("Quantile probability outside [0,1]")
        if probability in (0, 1):
            return self.lower if probability == 0 else self.upper
        i = min(int(np.searchsorted(self.prefix / self.total[0], probability) - 1), len(self.left) - 1)
        return float(brentq(lambda x: self.cdf(x) - probability, self.left[i], self.right[i],
                            xtol=self.cfg.quantile_tolerance, rtol=1e-14))

    def probability(self, lower: float, upper: float) -> float:
        if lower > upper:
            raise ValueError("Reversed probability interval")
        value = self.cdf(upper) - self.cdf(lower)
        if value < -1e-9 or value > 1 + 1e-9:
            raise NumericalError("Invalid interval probability", self.diagnostics)
        return float(np.clip(value, 0., 1.))

    def _validate_cdf(self):
        # Evaluate the identical ordered panel endpoints and interior nodes in one
        # batch. These are validation points, not posterior state or goal atoms.
        primitive = self.cdf_coeff @ CDF_VALIDATION.T
        half = (self.right - self.left) / 2
        cdf = ((self.prefix[:-1, None] + half[:, None]
                * (primitive - self.cdf_at_minus_one[:, None])) / self.total[0]).ravel()
        if np.min(np.diff(cdf)) < -1e-9 or cdf.min() < -1e-9 or cdf.max() > 1 + 1e-9:
            raise NumericalError("CDF failed monotonicity check", self.diagnostics)
        self.diagnostics["cdf_monotone"] = True
        self.diagnostics["normalization_error"] = abs(self.prefix[-1] / self.total[0] - 1.)
