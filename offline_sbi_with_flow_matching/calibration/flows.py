"""Bounded scalar transports and causal raw/representation observation flows."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..models import PosteriorModel
from ..protocol import GOAL_MAX
from .data import CFG, SCREEN


def normal_points(n: int, device: torch.device) -> Tensor:
    q = (torch.arange(n, device=device, dtype=torch.float32) + 0.5) / n
    return math.sqrt(2) * torch.erfinv(2 * q - 1)


def heun(field, z: Tensor, steps: int) -> Tensor:
    for k in range(steps):
        first = field(z, k / steps)
        second = field(z + first / steps, (k + 1) / steps)
        z = z + (0.5 / steps) * (first + second)
    return z


def base_z(base: PosteriorModel, h: Tensor, normals: Tensor, steps: int) -> Tensor:
    ctx = base.context(h)
    return heun(lambda z, s: base.velocity(ctx, z, s), normals, steps)


def project(h: Tensor, pca: dict) -> Tensor:
    return (h - pca["mean"]) @ pca["basis"] / pca["scale"]


def raw_stream(obs: Tensor, base: PosteriorModel) -> Tensor:
    """Position is a single path, including its initial anchor. Other channels keep native timing."""
    data = obs[..., [3, 1, 2, 4]]
    initial = torch.cat((obs[:, :1, :3], torch.zeros_like(obs[:, :1, :1])), dim=-1)
    indices = [3, 1, 2, 4]
    return (torch.cat((initial, data), dim=1) - base.input_mean[indices]) / base.input_std[indices]


def observations(stream: Tensor, base: PosteriorModel) -> Tensor:
    indices = [3, 1, 2, 4]
    v = stream * base.input_std[indices] + base.input_mean[indices]
    return torch.cat((v[:, :-1, :1], v[:, 1:, 1:3], v[:, 1:, :1], v[:, 1:, 3:]), dim=-1)


def auxiliary(values: np.ndarray, times: np.ndarray) -> np.ndarray:
    dt = np.diff(times, prepend=0.0)
    velocity = values[:, 4].astype(float)
    first = np.searchsorted(times, times - 1.0, side="right")
    cum2 = np.r_[0.0, np.cumsum(velocity**2 * dt)]
    elapsed = np.r_[0.0, times]
    rms = np.sqrt(np.maximum(0.0, (cum2[1:] - cum2[first]) / (times - elapsed[first])))
    return np.column_stack(
        (
            times / 30.0,
            np.full(len(times), values[0, 0] / GOAL_MAX),
            np.cumsum(velocity * dt) / 0.10,
            rms / 0.10,
        )
    ).astype(np.float32)


class DenseField(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + 1 + 8, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, dim)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z: Tensor, s, cond: Tensor) -> Tensor:
        return self.net(torch.cat((z, torch.ones_like(z[..., :1]) * s, cond), dim=-1))


class RawField(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Conv1d(n, 16, 5, dilation=d) for n, d in zip((10, 16, 16), (1, 4, 16)))
        self.output = nn.Conv1d(16, 4, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, z: Tensor, s, cond: Tensor) -> Tensor:
        a = torch.cat((z, cond, torch.ones_like(z[..., :1]) * s), dim=-1).transpose(1, 2)
        for layer in self.layers:
            a = F.silu(layer(F.pad(a, (4 * layer.dilation[0], 0))))
        return self.output(a).transpose(1, 2)


class Correction(nn.Module):
    def __init__(self, method: str):
        super().__init__()
        if method not in (*SCREEN, "frozen_gru"):
            raise ValueError(f"Unknown calibration method {method}")
        self.method = method
        self.raw = method.endswith("_raw")
        self.latent = method.endswith("_latent")
        self.x = RawField() if self.raw else DenseField(4) if self.latent else None
        self.g = DenseField(1) if method == "g_only" or method.startswith("joint_") else None
        if method == "affine":
            self.abc = nn.Parameter(torch.zeros(3))

    def affine(self, z: Tensor) -> Tensor:
        ordered = z.sort(-1).values
        n = ordered.shape[-1]
        median = (ordered[..., (n - 1) // 2 : n // 2 + 1]).mean(-1, keepdim=True)
        b, log_a, log_c = self.abc.unbind()
        return b + log_a.exp() * median + log_c.exp() * (z - median)


def proxy_noise(draws: int, length: int, device: torch.device) -> Tensor:
    # A separate label-independent stream per draw makes extending the native prefix invariant.
    arr = np.stack(
        [
            np.random.default_rng([CFG.random_seed, 910, j]).standard_normal((length, 4), dtype=np.float32)
            for j in range(draws)
        ]
    )
    return torch.as_tensor(arr, device=device)


@torch.no_grad()
def infer(
    base: PosteriorModel,
    net: Correction,
    pca: dict,
    values: np.ndarray,
    times: np.ndarray,
    frames: np.ndarray,
    *,
    draws: int = CFG.draws,
    particles: int = CFG.particles,
    steps: int = CFG.correction_steps,
    base_steps: int = CFG.base_steps,
    noise: float = CFG.noise,
    native_hidden: Tensor | None = None,
    base_logits: Tensor | None = None,
) -> Tensor:
    """Predict using received observations only. Optional caches must cover precisely these readouts."""
    values = np.asarray(values, dtype=np.float32)
    times = np.asarray(times, dtype=np.float64)
    frames = np.asarray(frames)
    if (
        times.ndim != 1
        or len(times) == 0
        or values.shape != (len(times), 5)
        or not np.isfinite(values).all()
        or not np.isfinite(times).all()
        or times[0] <= 0
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("Expected five finite native observations per positive, increasing time")
    if (
        frames.ndim != 1
        or not len(frames)
        or not np.issubdtype(frames.dtype, np.integer)
        or np.any(frames < 0)
        or np.any(frames >= len(times))
    ):
        raise ValueError("Readout frame indices must lie inside the observed sequence")
    if draws < 1 or particles < 2 or steps < 1 or base_steps < 1 or noise < 0:
        raise ValueError("Invalid calibration sampling settings")
    if native_hidden is not None and native_hidden.shape != (len(frames), 64):
        raise ValueError("Hidden-state cache does not match the readout frames")
    if base_logits is not None and base_logits.shape != (len(frames), particles):
        raise ValueError("Frozen-particle cache does not match the readout frames and particle count")
    device = base.input_mean.device
    obs = torch.tensor(values, device=device).unsqueeze(0)
    idx = torch.as_tensor(frames, device=device, dtype=torch.long)
    h = base.encode(obs)[0, idx] if native_hidden is None else native_hidden
    r = project(h, pca)
    cond = torch.cat((r, torch.as_tensor(auxiliary(values, times)[frames], device=device)), -1)
    m = draws if net.x is not None else 1
    if particles % m:
        raise ValueError("Particle count must be divisible by the number of proxy paths")
    if net.raw:
        stream = raw_stream(obs, base).expand(m, -1, -1)
        clock = torch.as_tensor(np.r_[0.0, times] / 30.0, dtype=torch.float32, device=device)
        xc = torch.cat((stream, clock[None, :, None].expand(m, -1, 1)), -1)
        start = stream + noise * proxy_noise(m, stream.shape[1], device)
        surrogate = heun(lambda v, s: net.x(v, s, xc), start, steps)
        histories = base.encode(observations(surrogate, base))[:, idx].transpose(0, 1)
    elif net.latent:
        xc = cond[:, None].expand(-1, m, -1)
        start = r[:, None] + noise * proxy_noise(m, 1, device)[:, 0]
        surrogate = heun(lambda v, s: net.x(v, s, xc), start, steps)
        histories = h[:, None] + ((surrogate - r[:, None]) * pca["scale"]) @ pca["basis"].T
    else:
        histories = h[:, None]
    points = normal_points(particles, device).reshape(-1, m).T
    output = []
    for left in range(0, len(frames), 64):
        hh = histories[left : left + 64]
        n = len(hh)
        if base_logits is not None and net.x is None:
            z = base_logits[left : left + n]
        else:
            normals = points.expand(n, -1, -1).reshape(n * m, -1)
            z = base_z(base, hh.reshape(n * m, 64), normals, base_steps).reshape(n, -1)
        if net.method == "affine":
            z = net.affine(z)
        if net.g is not None:
            gc = cond[left : left + n, None].expand(-1, particles, -1)
            z = heun(lambda v, s: net.g(v, s, gc), z.unsqueeze(-1), steps).squeeze(-1)
        output.append(GOAL_MAX * z.sigmoid())
    return torch.cat(output)
