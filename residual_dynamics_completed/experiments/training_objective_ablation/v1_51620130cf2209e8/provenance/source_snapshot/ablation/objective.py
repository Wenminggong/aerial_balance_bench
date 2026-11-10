"""Remove gradient-training terms without changing validation or regularization."""
import torch
import torch.nn.functional as F
from ..losses import _loss, _rollout_loss
from .protocol import VARIANTS


def objective_loss(model, batch, config, *, variant, rollout_weight):
    integral_enabled, rollout_enabled = VARIANTS[variant]
    weight = rollout_weight if rollout_enabled else 0.0
    if integral_enabled:
        return _loss(model, batch, config, rollout_weight=weight)
    point = F.smooth_l1_loss(model(batch.features), batch.residual_target, beta=0.02)
    rollout = _rollout_loss(model, batch) if weight > 0 else torch.zeros((), dtype=torch.float64)
    return 0.25 * point + weight * rollout + model.regularization()
