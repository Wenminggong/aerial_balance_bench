"""Causal sequence encoders with scalar conditional FMPE or spline posteriors."""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .protocol import DT, FEATURES, GOAL_MAX, VARIANTS
from .spline import ConditionalSpline


def goal_coordinate(goal: Tensor) -> Tensor:
    if not torch.all(torch.isfinite(goal) & (goal > 0) & (goal < GOAL_MAX)):
        raise ValueError("Training goals must lie strictly inside (0, 0.70) m")
    return torch.log(goal / (GOAL_MAX - goal))


class CausalBlock(nn.Module):
    """Pre-norm self-attention using SDPA's causal kernel without a dense mask."""

    def __init__(self, width: int = 32, heads: int = 4):
        super().__init__()
        self.heads = heads
        self.attention_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width),
                                 nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x: Tensor) -> Tensor:
        batch, length, width = x.shape
        qkv = self.qkv(self.attention_norm(x)).reshape(batch, length, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(attended.transpose(1, 2).reshape(batch, length, width))
        return x + self.mlp(x)


class TransformerEncoder(nn.Module):
    def __init__(self, input_size: int = len(FEATURES)):
        super().__init__()
        self.project = nn.Linear(input_size, 32)
        self.blocks = nn.Sequential(CausalBlock(), CausalBlock(), nn.LayerNorm(32), nn.Linear(32, 64))
        frequencies = torch.exp(torch.arange(0, 32, 2) * (-math.log(10000.0) / 32))
        self.register_buffer("frequencies", frequencies)

    def forward(self, x: Tensor, seconds: Tensor | None) -> Tensor:
        if seconds is None:
            steps = torch.arange(1, x.shape[1] + 1, dtype=x.dtype, device=x.device)
        else:
            steps = seconds / DT
        angles = steps.unsqueeze(-1) * self.frequencies
        position = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(-2)
        # Small-head fused attention on CUDA; keep the flow and the loss in float32.
        use_bf16 = x.is_cuda and torch.cuda.is_bf16_supported()
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            embedded = self.project(x)
            encoded = self.blocks(embedded + position.to(embedded.dtype))
        return encoded.float()


class PosteriorModel(nn.Module):
    def __init__(self, name: str, normalizer: dict):
        super().__init__()
        if name not in VARIANTS:
            raise ValueError(f"Unknown model {name}")
        self.name = name
        self.spec = VARIANTS[name]
        self.indices = tuple(FEATURES.index(f) for f in self.spec.features)
        normalizer = self.spec.normalizer(normalizer)
        self.register_buffer("input_mean", torch.tensor(normalizer["mean"], dtype=torch.float32))
        self.register_buffer("input_std", torch.tensor(normalizer["std"], dtype=torch.float32))
        self.encoder = (nn.GRU(len(self.indices), 64, batch_first=True)
                        if self.spec.encoder == "gru" else TransformerEncoder(len(self.indices)))
        if self.spec.head == "rqs":
            self.spline = ConditionalSpline()
            return
        # Splitting the first affine layer lets all particles share the context projection.
        self.context = nn.Linear(64, 128)
        self.flow_input = nn.Linear(2, 128, bias=False)
        self.flow_output = nn.Sequential(nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 1))

    def encode(self, observations: Tensor, seconds: Tensor | None = None) -> Tensor:
        """Encode whole episodes from reset. Right padding cannot affect an earlier frame."""
        if observations.shape[-1] != len(FEATURES):
            raise ValueError("Pass native observations in the canonical five-column order")
        if self.spec.features != FEATURES:
            observations = observations[..., self.indices]
        x = (observations - self.input_mean) / self.input_std
        if self.spec.encoder == "gru":
            encoded, _ = self.encoder(x)
            return encoded
        return self.encoder(x, seconds)

    def velocity(self, context: Tensor, z: Tensor, flow_time: Tensor | float) -> Tensor:
        # context: (prefixes, 128), z: (prefixes, particles), time: scalar or broadcastable.
        t = torch.as_tensor(flow_time, dtype=z.dtype, device=z.device)
        activation = (context[:, None, :] + z.unsqueeze(-1) * self.flow_input.weight[:, 0]
                      + t.unsqueeze(-1) * self.flow_input.weight[:, 1])
        return self.flow_output(activation).squeeze(-1)

    def matching_loss(self, history: Tensor, y: Tensor, noise: Tensor, s: Tensor, sigma_min: float) -> Tensor:
        """y is the transformed goal; s is generative time, independent of observation time."""
        z = s * y + (1 - (1 - sigma_min) * s) * noise
        target_velocity = y - (1 - sigma_min) * noise
        estimate = self.velocity(self.context(history), z[:, None], s[:, None])
        return F.mse_loss(estimate[:, 0], target_velocity)

    def training_loss(self, history: Tensor, y: Tensor, noise: Tensor, s: Tensor, sigma_min: float) -> Tensor:
        if self.spec.head == "rqs":
            return self.spline.negative_log_likelihood(history, y)
        return self.matching_loss(history, y, noise, s, sigma_min)

    @torch.no_grad()
    def particles(self, history: Tensor, count: int, steps: int) -> Tensor:
        """Midpoint normal quantiles, fixed-step Heun integration, inverse goal transform."""
        if count < 2 or steps < 1:
            raise ValueError("Need >=2 quadrature points and >=1 Heun step")
        probabilities = (torch.arange(count, device=history.device, dtype=history.dtype) + 0.5) / count
        z = (math.sqrt(2) * torch.erfinv(2 * probabilities - 1)).expand(len(history), -1)
        if self.spec.head == "rqs":
            return GOAL_MAX * torch.sigmoid(self.spline(history, z))
        context = self.context(history)
        dt = 1 / steps
        for k in range(steps):
            first = self.velocity(context, z, k * dt)
            second = self.velocity(context, z + dt * first, (k + 1) * dt)
            z = z + 0.5 * dt * (first + second)
        return GOAL_MAX * torch.sigmoid(z)
