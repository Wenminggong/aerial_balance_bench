"""Scalar conditional rational-quadratic spline with analytic inverse and unit tails."""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .protocol import MIN_BIN_FRACTION, MIN_DERIVATIVE, SPLINE_BINS, SPLINE_BOUND


def _knots(logits: Tensor) -> Tensor:
    fractions = MIN_BIN_FRACTION + (1 - SPLINE_BINS * MIN_BIN_FRACTION) * logits.softmax(-1)
    interior = (2 * SPLINE_BOUND) * fractions[:, :-1].cumsum(-1) - SPLINE_BOUND
    end = torch.full_like(logits[:, :1], SPLINE_BOUND)
    return torch.cat((-end, interior, end), dim=-1)


def transform(values: Tensor, parameters: Tensor, *, inverse: bool = False) -> tuple[Tensor, Tensor]:
    """Map (contexts, points) and return the signed log-Jacobian of the requested direction."""
    widths, heights, slopes = parameters.split((SPLINE_BINS, SPLINE_BINS, SPLINE_BINS - 1), dim=-1)
    x_knots, y_knots = _knots(widths), _knots(heights)
    slopes = F.pad(F.softplus(slopes) + MIN_DERIVATIVE, (1, 1), value=1.)
    interior = (values > -SPLINE_BOUND) & (values < SPLINE_BOUND)
    bounded = values.clamp(-SPLINE_BOUND, SPLINE_BOUND)
    edges = y_knots if inverse else x_knots
    index = torch.searchsorted(edges[:, 1:-1].contiguous(), bounded.contiguous(), right=True)
    x0, y0 = x_knots.gather(1, index), y_knots.gather(1, index)
    width = x_knots.gather(1, index + 1) - x0
    height = y_knots.gather(1, index + 1) - y0
    left, right = slopes.gather(1, index), slopes.gather(1, index + 1)
    secant = height / width

    if inverse:
        eta = ((bounded - y0) / height).clamp(0., 1.)
        b = (1 - eta) * left - eta * right + 2 * eta * secant
        # Positive-sum discriminant and a stable quadratic root, including linear bins.
        root = (((1 - eta) * left - eta * right).square()
                + 4 * secant.square() * eta * (1 - eta)).sqrt()
        t = torch.where(b >= 0, 2 * secant * eta, root - b) / torch.where(
            b >= 0, b + root, 2 * (secant - b))
    else:
        t = ((bounded - x0) / width).clamp(0., 1.)
    complement = 1 - t
    product = t * complement
    denominator = secant * (t.square() + complement.square()) + (left + right) * product
    derivative_term = right * t.square() + 2 * secant * product + left * complement.square()
    log_derivative = 2 * secant.log() + derivative_term.log() - 2 * denominator.log()
    if inverse:
        mapped = x0 + width * t
        log_derivative = -log_derivative
    else:
        mapped = y0 + height * (secant * t.square() + left * product) / denominator
    return torch.where(interior, mapped, values), torch.where(interior, log_derivative, 0.)


class ConditionalSpline(nn.Module):
    def __init__(self):
        super().__init__()
        output = nn.Linear(128, 3 * SPLINE_BINS - 1)
        self.network = nn.Sequential(nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), output)
        # Near identity at initialization, retaining a gradient through the context network.
        nn.init.normal_(output.weight, std=.001)
        nn.init.zeros_(output.bias)
        with torch.no_grad():
            output.bias[2 * SPLINE_BINS:].fill_(math.log(math.expm1(1 - MIN_DERIVATIVE)))

    def negative_log_likelihood(self, history: Tensor, y: Tensor) -> Tensor:
        base, inverse_logdet = transform(y[:, None], self.network(history), inverse=True)
        return (.5 * (base.square() + math.log(2 * math.pi)) - inverse_logdet).mean()

    def forward(self, history: Tensor, base: Tensor) -> Tensor:
        return transform(base, self.network(history))[0]
