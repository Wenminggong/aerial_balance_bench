"""Continuous posterior candidates and calibrated visit cost scoring."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from .belief import ContinuousBelief


@dataclass(frozen=True)
class VisitModel:
    answer_coefficients: tuple[float, float, float]
    duration_coefficients: tuple[float, float, float]

    def __post_init__(self):
        if len(self.answer_coefficients) != 3 or len(self.duration_coefficients) != 3:
            raise ValueError("Visit models require intercept, distance, reversal")
        if not np.isfinite([*self.answer_coefficients, *self.duration_coefficients]).all():
            raise ValueError("Nonfinite visit model")
        if min(self.duration_coefficients) < 0:
            raise ValueError("Duration model must be nonnegative")

    def predict(self, distance: float, reversal: bool):
        features = np.array([1., distance, float(reversal)])
        return float(expit(features @ self.answer_coefficients)), float(np.clip(features @ self.duration_coefficients, 1., 10.))


def choose_query(belief: ContinuousBelief, strategy: str, current_query: float, position: float,
                 last_direction: int, visit_model: VisitModel, alternate: int):
    median = belief.summary["median"]
    if strategy == "posterior_median":
        q = float(np.clip(median, .05, .65))
        if abs(q - current_query) < .005:
            choices = [float(np.clip(median + alternate * .02, .05, .65)),
                       float(np.clip(median - alternate * .02, .05, .65))]
            q = next((v for v in choices if abs(v - current_query) >= .005),
                     .05 if current_query > .35 else .65)
            alternate *= -1
        return q, [], alternate
    if strategy != "information_rate":
        raise ValueError("Unknown active query strategy")
    candidates = np.unique(np.clip([*belief.summary["quantiles"][1:-1], median - .02, median + .02], .05, .65))
    candidates = [float(q) for q in candidates if abs(q - current_query) >= .005 - 1e-12]
    if not candidates:
        candidates = [.05 if current_query > .35 else .65]
    scores = []
    for q in candidates:
        movement = q - position
        reversal = last_direction != 0 and np.sign(movement) == -last_direction
        answer, cost = visit_model.predict(abs(movement), reversal)
        info = belief.information(q)
        scores.append({"query": q, "distance": abs(movement), "reversal": bool(reversal),
                       "answer_probability": answer, "duration": cost, **info,
                       "score": answer * info["information_nats"] / cost})
    best = min(scores, key=lambda row: (-round(row["score"], 12), row["distance"], row["query"]))
    return best["query"], scores, alternate
