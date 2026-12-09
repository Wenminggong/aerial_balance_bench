"""Native-frame causal replay and deterministic one-dimensional posterior scores."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterator, Sequence

import numpy as np
import torch
from torch import Tensor

from .datasets import Trial
from .models import PosteriorModel
from .protocol import FEATURES, GROUPS, PRIOR_BOUNDS, Protocol


STAT_FIELDS = ("q05", "q25", "median", "q75", "q95", "mass_below_010", "mass_above_060", "crps")
CRPS = STAT_FIELDS.index("crps")
WINDOWS = {"first_5s": (0., 5.), "5_to_20s": (5., 20.), "20_to_30s": (20., 30.),
           "full": (0., float("inf"))}


def score_grid(times: np.ndarray, interval: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return evaluation times, last available frame indices and regular-grid flags."""
    if (interval <= 0 or times.ndim != 1 or not len(times) or not np.isfinite(times).all()
            or times[0] <= 0 or np.any(np.diff(times) <= 0)):
        raise ValueError("Expected positive increasing native times and a positive score interval")
    eps = 1e-9  # numerical tolerance for rational sample rates
    grid = interval * np.arange(1, int(np.floor((times[-1] + eps) / interval)) + 1)
    indices = np.searchsorted(times, grid + eps, side="right") - 1
    grid, indices = grid[indices >= 0], indices[indices >= 0]
    on_grid = np.ones(len(grid), dtype=bool)
    if not len(indices) or indices[-1] != len(times) - 1:
        grid = np.append(grid, times[-1])
        indices = np.append(indices, len(times) - 1)
        on_grid = np.append(on_grid, False)
    return grid, indices, on_grid


def particle_scores(samples: Tensor, goals: Tensor) -> Tensor:
    """Physical quantiles and exact CRPS of the equally weighted quadrature measure."""
    values = samples.sort(dim=1).values
    k = values.shape[1]
    levels = samples.new_tensor([.05, .25, .5, .75, .95])
    ranks = (k * levels - .5).clamp(0, k - 1)
    low, high = ranks.floor().long(), ranks.ceil().long()
    quantiles = torch.lerp(values[:, low], values[:, high], ranks - low)
    order = torch.arange(k, device=samples.device, dtype=samples.dtype)
    spread = (values * ((2 * order + 1 - k) / k)).mean(dim=1)
    crps = (values - goals[:, None]).abs().mean(dim=1) - spread
    return torch.cat((quantiles, (values < .10).float().mean(1, keepdim=True),
                      (values > .60).float().mean(1, keepdim=True), crps[:, None]), dim=1)


@dataclass
class ScoredTrial:
    trial: Trial
    score_times: np.ndarray
    indices: np.ndarray
    on_grid: np.ndarray
    statistics: np.ndarray

    def frame_rows(self) -> Iterator[dict]:
        for n, frame in enumerate(self.indices):
            yield {"domain": self.trial.domain, "group": self.trial.group, "id": self.trial.trial_id,
                   "goal_m": self.trial.goal, "score_time_s": self.score_times[n],
                   "source_time_s": self.trial.times[frame], "frame": frame,
                   "on_grid": int(self.on_grid[n]), "terminal": int(frame == len(self.trial.times) - 1),
                   **dict(zip(STAT_FIELDS, self.statistics[n]))}


def prior_replay(trials: Sequence[Trial], interval: float) -> Iterator[ScoredTrial]:
    """Exact quantiles and CRPS of the acquisition prior on the same native readout grid."""
    lo, hi = PRIOR_BOUNDS
    width = hi - lo
    quantiles = lo + width * np.array([.05, .25, .50, .75, .95])
    for trial in trials:
        grid, indices, regular = score_grid(trial.times, interval)
        g = np.clip(trial.goal, lo, hi)
        crps = (g - (lo + hi) / 2) ** 2 / width + width / 12 + abs(trial.goal - g)
        stats = np.broadcast_to([*quantiles, 0., 0., crps], (len(grid), len(STAT_FIELDS)))
        yield ScoredTrial(trial, grid, indices, regular, stats)


@torch.inference_mode()
def replay(model: PosteriorModel, trials: Sequence[Trial], interval: float, particles: int,
           heun_steps: int, batch_size: int) -> Iterator[ScoredTrial]:
    """Encode full histories in parallel and integrate only at requested readouts."""
    model.eval()
    device = model.input_mean.device
    for start in range(0, len(trials), batch_size):
        batch = trials[start:start + batch_size]
        length = max(len(trial.times) for trial in batch)
        values = np.zeros((len(batch), length, len(FEATURES)), dtype=np.float32)
        seconds = np.zeros(values.shape[:2], dtype=np.float32)
        grids = []
        for j, trial in enumerate(batch):
            size = len(trial.times)
            values[j, :size] = trial.values
            seconds[j, :size] = trial.times
            grids.append(score_grid(trial.times, interval))
        histories = model.encode(torch.from_numpy(values).to(device), torch.from_numpy(seconds).to(device))
        counts = [len(grid[0]) for grid in grids]
        rows = np.repeat(np.arange(len(batch)), counts)
        frames = np.concatenate([grid[1] for grid in grids])
        contexts = histories[torch.as_tensor(rows, device=device), torch.as_tensor(frames, device=device)]
        goals = torch.tensor([trial.goal for trial in batch], device=device, dtype=torch.float32)
        labels = goals[torch.as_tensor(rows, device=device)]
        stats = []
        # Bound peak memory independently of the number of trials and readouts.
        for i in range(0, len(contexts), 128):
            subset = slice(i, i + 128)
            samples = model.particles(contexts[subset], particles, heun_steps)
            stats.append(particle_scores(samples, labels[subset]))
        summary = torch.cat(stats).cpu().numpy()
        if not np.isfinite(summary).all():
            raise FloatingPointError("Nonfinite posterior summary")
        offset = 0
        for trial, grid, count in zip(batch, grids, counts):
            yield ScoredTrial(trial, *grid, summary[offset:offset + count])
            offset += count


def validation_scores(model: PosteriorModel, trials: Sequence[Trial], cfg: Protocol, batch: int,
                      groups: Sequence[str] = GROUPS) -> tuple[float, float]:
    """Macro CRPS and median MAE from a single causal validation pass, in metres."""
    by_group = defaultdict(list)
    for result in replay(model, trials, cfg.validation_interval_s, cfg.validation_particles,
                         cfg.heun_steps, batch):
        median = result.statistics[:, STAT_FIELDS.index("median")].astype(np.float64)
        mae = np.abs(median - result.trial.goal).mean()
        by_group[result.trial.group].append((float(result.statistics[:, CRPS].mean()), mae))
    if set(by_group) != set(groups):
        raise ValueError(f"Validation requires every simulation group: {groups}")
    crps, mae = np.mean([np.mean(scores, axis=0) for scores in by_group.values()], axis=0)
    return float(crps), float(mae)


def validation_crps(model: PosteriorModel, trials: Sequence[Trial], cfg: Protocol, batch: int,
                    groups: Sequence[str] = GROUPS) -> float:
    return validation_scores(model, trials, cfg, batch, groups)[0]


def resolution_check(model: PosteriorModel, trials: Sequence[Trial], cfg: Protocol, batch: int,
                     groups: Sequence[str] = GROUPS) -> dict:
    """Compare identical validation prefixes at nominal and double integration resolution."""
    chosen = [trial for group in groups for trial in [t for t in trials if t.group == group][:4]]
    base = replay(model, chosen, cfg.score_interval_s, cfg.score_particles, cfg.heun_steps, batch)
    fine = replay(model, chosen, cfg.score_interval_s, 2 * cfg.score_particles, 2 * cfg.heun_steps, batch)
    errors = np.concatenate([np.abs(a.statistics - b.statistics) for a, b in zip(base, fine)])
    return {"trials": [(t.group, t.trial_id) for t in chosen], "n_prefixes": len(errors),
            "mean_absolute_difference": dict(zip(STAT_FIELDS, errors.mean(axis=0).tolist())),
            "max_absolute_difference": dict(zip(STAT_FIELDS, errors.max(axis=0).tolist()))}
