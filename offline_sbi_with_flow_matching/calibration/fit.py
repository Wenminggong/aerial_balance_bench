"""Nested whole-trial fitting, with the original simulator backbone frozen throughout."""

from __future__ import annotations

from time import perf_counter

import numpy as np
import torch

from refine_offline_human_intent_estimation.data.core import sha256
from ..models import goal_coordinate
from ..protocol import DT, GOAL_MAX, REAL_GROUPS, dump_json, publish_directory
from ..scoring import particle_scores, score_grid
from ..suite import stage_lock
from .data import CFG, Experiment, key, read, split_keys
from .flows import (
    Correction,
    auxiliary,
    base_z,
    heun,
    infer,
    normal_points,
    observations,
    project,
    raw_stream,
)


class TrainingData:
    """Fixed embeddings are cached separately from labels. Only explicit training IDs enter a batch."""

    @torch.no_grad()
    def __init__(self, exp: Experiment, base, pca: dict, device: torch.device):
        self.base, self.pca, self.device = base, pca, device
        self.trials = list(exp.real.values())
        self.lookup = {key(t): i for i, t in enumerate(self.trials)}
        self.windows = []
        obs, clocks, aligned, hidden, conditions, logits, allframes = [], [], [], [], [], [], []
        size = max(len(t.times) for t in self.trials)
        sim_times = (np.arange(exp.data.features.shape[2]) + 1) * DT
        for t in self.trials:
            grid, frames, regular = score_grid(t.times, CFG.score_interval)
            h = base.encode(torch.tensor(t.values, device=device)[None])[0, frames]
            c = torch.cat((project(h, pca), self.tensor(auxiliary(t.values, t.times)[frames])), -1)
            if not np.isfinite(t.values).all():
                raise ValueError("Nonfinite training observables")
            self.windows.append(
                [
                    np.flatnonzero(regular & (grid > lo) & (grid <= hi))
                    for lo, hi in ((0, 5), (5, 20), (20, 30))
                ]
            )
            obs.append(np.pad(t.values, ((0, size - len(t.times)), (0, 0)), mode="edge"))
            clock = np.pad(t.times, (0, size - len(t.times)), mode="edge")
            clocks.append(np.r_[0.0, clock] / 30.0)
            aligned.append(np.r_[0, np.searchsorted(sim_times, clock + 1e-9, side="right")])
            hidden.append(h)
            conditions.append(c)
            z = base_z(base, h, normal_points(CFG.particles, device).expand(len(h), -1), CFG.base_steps)
            logits.append(z)
            allframes.append(self.tensor(frames, torch.long))
        self.labels = self.tensor([t.goal for t in self.trials])
        self.stream = raw_stream(self.tensor(np.stack(obs)), base)
        self.raw_cond = torch.cat((self.stream, self.tensor(np.stack(clocks)).unsqueeze(-1)), -1)
        self.aligned = self.tensor(np.stack(aligned), torch.long)
        self.h, self.cond, self.logits, self.frames = [
            torch.nn.utils.rnn.pad_sequence(items, batch_first=True)
            for items in (hidden, conditions, logits, allframes)
        ]
        self.frame_arrays = self.frames.cpu().numpy()
        ids = sorted(pca["id_index"], key=pca["id_index"].get)
        features = self.tensor(np.ascontiguousarray(exp.data.features[:, ids]))
        self.sim_raw = raw_stream(features.flatten(0, 1), base).reshape(3, len(ids), -1, 4)
        self.sim_pc = self.tensor(np.asarray(pca["donors"]))

    def tensor(self, x, dtype=torch.float32):
        return torch.tensor(x, dtype=dtype, device=self.device)

    def indices(self, split, part):
        return [self.lookup[k] for k in split_keys(split, part)]

    def batch(self, ids, pools, rng):
        rows, positions, strengths, donors = [], [], [], []
        for group in REAL_GROUPS:
            eligible = [i for i in ids if self.trials[i].group == group]
            for window in range(3):
                for row in rng.choice(eligible, CFG.batch_size // 6):
                    trial = self.trials[row]
                    pool = pools[f"{group}/{trial.trial_id}"]
                    donor = rng.choice(pool["ids"], p=pool["probabilities"])
                    rows.append(row)
                    positions.append(rng.choice(self.windows[row][window]))
                    strengths.append(rng.integers(3))
                    donors.append(self.pca["id_index"][donor])
        length = max(int(self.frame_arrays[i, k]) for i, k in zip(rows, positions)) + 2
        return (*(self.tensor(v, torch.long) for v in (rows, positions, strengths, donors)), length)


def loss_for_batch(net, data, batch, random):
    rows, positions, groups, donors, length = batch
    n = len(rows)
    frames = data.frames[rows, positions]
    h = data.h[rows, positions]
    cond = data.cond[rows, positions]
    r = cond[:, :4]
    device = h.device
    # Draw target-flow random variables first to share them across all ablations.
    s_goal = torch.rand((n, 1), generator=random, device=device)
    ranks = torch.randint(CFG.particles, (n,), generator=random, device=device)
    loss = torch.zeros((), device=device)
    if net.x is not None:
        if net.raw:
            y = data.stream[rows, :length]
            xc = data.raw_cond[rows, :length]
            align = data.aligned[rows, :length]
            x1 = data.sim_raw[groups[:, None], donors[:, None], align]
        else:
            y, xc = r, cond
            end = data.aligned[rows, frames + 1] - 1
            x1 = data.sim_pc[groups, donors, end]
        x0 = y + CFG.noise * torch.randn(y.shape, generator=random, device=device)
        s = torch.rand((n,) + (1,) * (y.ndim - 1), generator=random, device=device)
        velocity = net.x(torch.lerp(x0, x1, s), s, xc)
        sq = (velocity - (x1 - x0)).square().mean(-1)
        if net.raw:
            steps = torch.arange(length, device=device)[None]
            valid = (steps <= frames[:, None] + 1) & ((align > 0) | (steps == 0))
            loss = ((sq * valid).sum(1) / valid.sum(1)).mean()
        else:
            loss = sq.mean()
    if net.g is not None:
        with torch.no_grad():
            if net.x is None:
                z0 = data.logits[rows, positions, ranks, None]
            else:
                start = y + CFG.noise * torch.randn(y.shape, generator=random, device=device)
                proxy = heun(lambda v, tau: net.x(v, tau, xc), start, CFG.correction_steps)
                if net.raw:
                    seq = data.base.encode(observations(proxy, data.base))
                    h = seq[torch.arange(n, device=device), frames]
                else:
                    h = h + ((proxy - r) * data.pca["scale"]) @ data.pca["basis"].T
                z0 = base_z(data.base, h, normal_points(CFG.particles, device)[ranks, None], CFG.base_steps)
            z1 = goal_coordinate(data.labels[rows, None])
        velocity = net.g(torch.lerp(z0, z1, s_goal), s_goal, cond)
        loss = loss + (velocity - (z1 - z0)).square().mean()
    return loss


@torch.no_grad()
def early_validation(net, data, ids):
    by_group = {g: [] for g in REAL_GROUPS}
    for i in ids:
        trial = data.trials[i]
        k = data.windows[i][0]
        frames = data.frame_arrays[i, k]
        stop = int(frames[-1]) + 1
        samples = infer(
            data.base,
            net,
            data.pca,
            trial.values[:stop],
            trial.times[:stop],
            frames,
            native_hidden=data.h[i, k],
            base_logits=data.logits[i, k],
        )
        crps = particle_scores(samples, data.labels[i].expand(len(k)))[:, -1].mean().item()
        by_group[trial.group].append(crps)
    return float(np.mean([np.mean(v) for v in by_group.values()]))


def fit_affine(net, data, ids):
    z, goals, weights = [], [], []
    for i in ids:
        n_group = sum(data.trials[j].group == data.trials[i].group for j in ids)
        for window in data.windows[i]:
            z.append(data.logits[i, window])
            goals.append(data.labels[i].expand(len(window)))
            weights.append(torch.full((len(window),), 1 / (6 * n_group * len(window)), device=data.device))
    z, goals, weights = map(torch.cat, (z, goals, weights))
    optimizer = torch.optim.LBFGS(net.parameters(), max_iter=80, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        samples = GOAL_MAX * net.affine(z).sigmoid()
        loss = (
            weights * particle_scores(samples, goals)[:, -1]
        ).sum() / 0.10 + CFG.affine_ridge * net.abc.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return {"parameters_b_a_c": [net.abc[0].item(), *net.abc[1:].exp().detach().cpu().tolist()]}


def fit_once(method, data, ids, pools, fold, inner, updates, validation=()):
    # Initialization and schedules are independent of backbone seed.
    seed = int(np.random.SeedSequence([CFG.random_seed, fold, inner + 1]).generate_state(1)[0])
    torch.manual_seed(seed)
    net = Correction(method).to(data.device)
    start = perf_counter()
    record = {
        "seed": seed,
        "train_trials": [key(data.trials[i]) for i in ids],
        "validation_trials": [key(data.trials[i]) for i in validation],
        "history": [],
    }
    if method == "affine":
        record.update(fit_affine(net, data, ids))
    else:
        optimizer = torch.optim.AdamW(net.parameters(), lr=CFG.learning_rate, weight_decay=CFG.weight_decay)
        rng = np.random.default_rng(seed)
        random = torch.Generator(device=data.device).manual_seed(seed)
        running = torch.zeros((), device=data.device)
        last = 0
        for step in range(1, updates + 1):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for_batch(net, data, data.batch(ids, pools, rng), random)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            running += loss.detach()
            if step in CFG.candidates or step == updates:
                mean_loss = running.item() / (step - last)
                if not np.isfinite(mean_loss):
                    raise FloatingPointError("Nonfinite calibration loss")
                row = {"updates": step, "loss": mean_loss}
                if validation:
                    row["validation_early_crps_m"] = early_validation(net, data, validation)
                record["history"].append(row)
                running.zero_()
                last = step
    record["seconds"] = perf_counter() - start
    if any(not torch.isfinite(p).all() for p in net.parameters()):
        raise FloatingPointError("Nonfinite calibration weights")
    return net, record


def train_fold(exp, seed, method, split, data):
    fold = split["fold"]
    folder = exp.folder(seed, method, fold)
    pools = exp.manifest["donors"][str(fold)]
    identity = {
        "backbone_seed": seed,
        "method": method,
        "fold": fold,
        "manifest_sha256": sha256(exp.root / "manifest.json"),
    }
    with stage_lock(exp.root, f"train_{seed}_{method}_{fold}"):
        if (folder / "fit").exists():
            verify_fit(folder, identity)
            return
        selection = []
        if method != "affine":
            for inner in split["inner"]:
                j = inner["fold"]
                path = folder / f"inner_{j}"
                if not path.exists():
                    _, info = fit_once(
                        method,
                        data,
                        data.indices(inner, "train"),
                        pools,
                        fold,
                        j,
                        max(CFG.candidates),
                        data.indices(inner, "test"),
                    )
                    with publish_directory(path) as work:
                        dump_json(work / "training.json", {**identity, **info})
                info = read(path / "training.json")
                if any(info.get(k) != v for k, v in identity.items()):
                    raise ValueError("Incompatible inner-fold record")
                selection.append([r["validation_early_crps_m"] for r in info["history"]])
        updates = CFG.candidates[int(np.argmin(np.mean(selection, axis=0)))] if selection else 0
        net, info = fit_once(method, data, data.indices(split, "train"), pools, fold, -1, updates)
        with publish_directory(folder / "fit") as work:
            torch.save(net.state_dict(), work / "correction.pt")
            dump_json(
                work / "training.json",
                {
                    **identity,
                    **info,
                    "updates": updates,
                    "inner_crps_m": selection,
                    "sha256": sha256(work / "correction.pt"),
                },
            )
        print(f"Fitted {seed}/{method}/fold_{fold}, updates={updates}", flush=True)


def verify_fit(folder, identity):
    info = read(folder / "fit/training.json")
    if any(info.get(k) != v for k, v in identity.items()) or info["sha256"] != sha256(
        folder / "fit/correction.pt"
    ):
        raise ValueError(f"Invalid calibration checkpoint: {folder}")
    return info
