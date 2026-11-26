"""Conditional direction likelihood and continuous tempered posterior."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.special import expit, xlogy

from .numerics import ContinuousQuadrature, NumericalConfig, NumericalError


def entropy(p):
    return -xlogy(p, p) - xlogy(1 - p, 1 - p)


@dataclass(frozen=True)
class DirectionModel:
    epsilon: float
    scale: float
    bias: float

    def __post_init__(self):
        if not (.01 <= self.epsilon <= .49 and .002 <= self.scale <= .35 and -.1 <= self.bias <= .1):
            raise ValueError("Direction parameters outside calibrated bounds")

    def plus(self, goal, position):
        return self.epsilon + (1 - 2 * self.epsilon) * expit((np.asarray(goal) - position - self.bias) / self.scale)


class ContinuousBelief:
    def __init__(self, model: DirectionModel, config: NumericalConfig | None = None, *, temperature=.5,
                 history=()):
        self.model, self.cfg, self.temperature = model, config or NumericalConfig(), float(temperature)
        if not 0 < self.temperature <= 1:
            raise ValueError("Temperature must be in (0,1]")
        self.history = [(float(x), int(y)) for x, y in history]
        if any(not np.isfinite(x) or y not in (-1, 1) for x, y in self.history):
            raise ValueError("Invalid accepted feedback history")
        self.information_cache = {}
        self.rebuild()

    def log_density(self, goal):
        g = np.asarray(goal, dtype=np.float64)
        result = np.full_like(g, -np.log(.7))
        for x, y in self.history:
            plus = self.model.plus(g, x)
            result += self.temperature * np.log(plus if y == 1 else 1 - plus)
        return result

    def rebuild(self):
        hints = [x + self.model.bias for x, _ in self.history]
        if hasattr(self, "summary"):
            hints.extend(self.summary["quantiles"])
        try:
            self.quadrature = ContinuousQuadrature(self.log_density, config=self.cfg, hints=hints)
        except NumericalError as exc:
            exc.diagnostics.update(self.archive())
            raise
        q = [self.quadrature.quantile(p) for p in (.025, .1, .25, .5, .75, .9, .975)]
        self.summary = {"median": q[3], "lower": q[0], "upper": q[-1], "quantiles": q,
                        "local_probability": self.quadrature.probability(q[3] - .01, q[3] + .01),
                        "kl_uniform": float(self.quadrature.total[1] / self.quadrature.total[0]
                            - np.log(self.quadrature.total[0]) + np.log(.7)),
                        "update_id": len(self.history)}
        self.information_cache.clear()

    def update(self, position: float, answer: int):
        if answer == 0:
            return False
        if answer not in (-1, 1) or not np.isfinite(position):
            raise ValueError("Invalid directional feedback")
        self.history.append((float(position), int(answer)))
        self.rebuild()
        return True

    def density(self, goal):
        g = np.asarray(goal, dtype=np.float64)
        return np.where((g >= 0) & (g <= .7), np.exp(self.log_density(g) - self.quadrature.log_normalizer), 0.)

    def information(self, query: float) -> dict:
        query = float(query)
        if query not in self.information_cache:
            def features(g):
                plus = self.model.plus(g, query)
                return np.stack([plus, entropy(plus)], axis=-1)
            integral = ContinuousQuadrature(self.log_density, config=self.cfg,
                hints=[*self.quadrature.left, query + self.model.bias], features=features)
            p, conditional_entropy = integral.total[2:] / integral.total[0]
            information = float(entropy(p) - conditional_entropy)
            if information < -1e-8:
                raise NumericalError("Negative mutual information", integral.diagnostics)
            self.information_cache[query] = {"information_nats": max(0., information), "p_plus": float(p),
                                             "numerics": integral.diagnostics}
        return self.information_cache[query]

    def archive(self):
        return {"prior": {"type": "uniform", "lower": 0., "upper": .7}, "model": asdict(self.model),
                "temperature": self.temperature, "numerical_config": asdict(self.cfg),
                "history": [list(row) for row in self.history]}
