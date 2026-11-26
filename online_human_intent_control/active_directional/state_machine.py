"""Causal query lifecycle, with batched physical gates and sparse belief updates."""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass, replace
from enum import IntEnum

import numpy as np

from .belief import ContinuousBelief, DirectionModel
from .feedback import FeedbackCollector, FeedbackConfig
from .numerics import NumericalConfig
from .selection import VisitModel, choose_query


class Phase(IntEnum):
    SELECT = 0
    WAIT_STABLE = 1
    COLLECT = 2
    FINAL_APPROACH = 3
    HOLD = 4
    TIMEOUT_HOLD = 5
    FINAL = 6
    CALIBRATION_END = 7


@dataclass(frozen=True)
class ControlConfig:
    strategy: str = "information_rate"
    stage: str = "evaluate"
    horizon: float = 60.
    query_budget: float = 50.
    temperature: float = .5
    initial_query: float = .35
    sequence: tuple = (.35, .33, .38, .28, .48, .18, .05, .65, .35)

    def __post_init__(self):
        if self.strategy not in ("posterior_median", "information_rate"):
            raise ValueError("Unknown strategy")
        if self.stage not in ("smoke", "calibrate", "evaluate"):
            raise ValueError("Unknown simulation stage")
        if not (0 < self.query_budget <= self.horizon and 0 < self.temperature <= 1):
            raise ValueError("Invalid time budget or temperature")
        if self.initial_query != .35 or not self.sequence or any(not .05 <= q <= .65 for q in self.sequence):
            raise ValueError("Invalid query schedule")


class ActiveStateMachine:
    def __init__(self, num_envs: int, dt: float, model: DirectionModel, visit_model: VisitModel,
                 cfg: ControlConfig, feedback: FeedbackConfig, numerics: NumericalConfig):
        self.num_envs, self.dt, self.cfg = num_envs, float(dt), cfg
        self.feedback_cfg, self.visit_model = feedback, visit_model
        self.prior = ContinuousBelief(model, numerics, temperature=cfg.temperature)
        self.beliefs = [deepcopy(self.prior) for _ in range(num_envs)]
        self.collector = FeedbackCollector(num_envs, dt, feedback)
        self.approach = FeedbackCollector(num_envs, dt, replace(feedback, stable_seconds=1.))
        self.phase = np.zeros(num_envs, dtype=int)
        self.steps = np.zeros(num_envs, dtype=int)
        self.episode = np.full(num_envs, -1, dtype=int)
        self.query = np.full(num_envs, .35)
        self.position = np.full(num_envs, .35)
        self.query_id = np.zeros(num_envs, dtype=int)
        self.timeouts = np.zeros(num_envs, dtype=int)
        self.last_direction = np.zeros(num_envs, dtype=int)
        self.alternate = np.ones(num_envs, dtype=int)
        self.script_index = np.zeros(num_envs, dtype=int)
        self.localized = np.zeros(num_envs, dtype=bool)
        self.ever_localized = np.zeros(num_envs, dtype=bool)
        self.hold_count = np.zeros(num_envs, dtype=int)
        self.hold_direction = np.zeros(num_envs, dtype=int)
        self.hold_n = np.zeros(num_envs, dtype=int)
        self.hold_sum = np.zeros(num_envs)
        self.hold_min = np.full(num_envs, np.inf)
        self.hold_max = np.full(num_envs, -np.inf)
        self.probes = [deque() for _ in range(num_envs)]
        self.recovery = np.full(num_envs, np.nan)
        self.visits = [None for _ in range(num_envs)]
        self.events: list[dict] = []
        self.finalized = np.zeros(num_envs, dtype=bool)

    @property
    def time(self):
        return self.steps * self.dt

    def reset(self, ids):
        ids = np.asarray(ids, dtype=int)
        self.collector.reset(ids)
        self.approach.reset(ids)
        for i in ids:
            self.beliefs[i] = deepcopy(self.prior)
            self.visits[i] = None
            self.probes[i].clear()
        self.episode[ids] += 1
        self.phase[ids] = Phase.SELECT
        for array in (self.steps, self.query_id, self.timeouts, self.last_direction, self.script_index,
                      self.hold_n, self.hold_sum, self.hold_count, self.hold_direction):
            array[ids] = 0
        self.query[ids] = self.position[ids] = .35
        self.alternate[ids] = 1
        self.localized[ids] = self.ever_localized[ids] = self.finalized[ids] = False
        self.recovery[ids] = np.nan
        self.hold_min[ids], self.hold_max[ids] = np.inf, -np.inf

    def emit(self, i, kind, **values):
        self.events.append({"env_id": int(i), "episode_id": int(self.episode[i]), "kind": kind,
                            "time": float(self.time[i]), "query_id": int(self.query_id[i]), **values})

    def _stop_visit(self, i, reason, **values):
        visit = self.visits[i]
        if visit is None:
            return
        event = {**visit, "reason": reason, "duration": float(self.time[i] - visit["start_time"]),
                 "censored": reason in ("budget", "horizon"),
                 "position_end": float(self.position[i]), **values}
        self.emit(i, "query_end", **event)
        self.visits[i] = None
        self.collector.reset([i])

    def prepare(self, positions):
        """Called immediately before act; never resets NMPC or its command history."""
        self.position[:] = np.asarray(positions)
        for i in np.flatnonzero(self.phase == Phase.SELECT):
            t = self.time[i]
            candidates = []
            if self.cfg.stage == "calibrate":
                if self.cfg.horizon - t < self.feedback_cfg.timeout_seconds - 1e-9:
                    self.phase[i] = Phase.CALIBRATION_END
                    continue
                index = self.script_index[i] % len(self.cfg.sequence)
                q = self.cfg.sequence[index]
                if i >= self.num_envs // 2:
                    q = .7 - q
                self.script_index[i] += 1
            elif self.query_id[i] == 0:
                q = self.cfg.initial_query
            elif np.isfinite(self.recovery[i]):
                q, self.recovery[i] = self.recovery[i], np.nan
            elif self.probes[i]:
                q = self.probes[i].popleft()
            elif self._converged(i):
                self.query[i] = self.beliefs[i].summary["median"]
                self.phase[i] = Phase.FINAL_APPROACH
                self.approach.reset([i])
                self.emit(i, "model_convergence", posterior=deepcopy(self.beliefs[i].summary))
                continue
            else:
                q, candidates, self.alternate[i] = choose_query(self.beliefs[i], self.cfg.strategy,
                    self.query[i], self.position[i], int(self.last_direction[i]), self.visit_model,
                    int(self.alternate[i]))
            q = float(np.clip(q, .05, .65))
            move = q - self.position[i]
            reversal = self.last_direction[i] != 0 and np.sign(move) == -self.last_direction[i]
            self.query[i] = q
            self.query_id[i] += 1
            self.visits[i] = {"query": q, "start_time": float(t), "start_position": float(self.position[i]),
                              "distance": abs(float(move)), "reversal": bool(reversal),
                              "candidates": candidates, "stable_end": None, "invalid_windows": 0,
                              "update_before": len(self.beliefs[i].history), "previous_direction": int(self.last_direction[i])}
            if abs(move) > 1e-9:
                self.last_direction[i] = int(np.sign(move))
            self.collector.reset([i])
            self.phase[i] = Phase.WAIT_STABLE
            self.emit(i, "query_start", **deepcopy(self.visits[i]))

    def _converged(self, i):
        s = self.beliefs[i].summary
        return .05 <= s["median"] <= .65 and s["local_probability"] >= .95

    def observe(self, samples: np.ndarray, valid: np.ndarray):
        self.steps += 1
        self.position[:] = samples[:, 0]
        # The finite experiment schedule is independent of localization success.
        if self.cfg.stage == "evaluate":
            for i in np.flatnonzero((self.time >= self.cfg.query_budget - 1e-9) & ~self.finalized):
                self._stop_visit(i, "budget")
                self.finalized[i] = True
                if self.phase[i] != Phase.TIMEOUT_HOLD:
                    self.query[i] = np.clip(self.beliefs[i].summary["median"], .05, .65)
                    self.phase[i] = Phase.FINAL
                self.emit(i, "query_budget_end", localized=bool(self.localized[i]),
                          model_converged=bool(self._converged(i)), posterior=deepcopy(self.beliefs[i].summary))
        active = (self.phase == Phase.WAIT_STABLE) | (self.phase == Phase.COLLECT)
        outcome = self.collector.observe(samples, self.query, valid, active)
        for i in np.flatnonzero(outcome["invalidated"]):
            self.visits[i]["invalid_windows"] += 1
            self.visits[i]["stable_end"] = None
            self.phase[i] = Phase.WAIT_STABLE
            self.emit(i, "window_discarded", reason="stability_or_solver", query=float(self.query[i]))
        for i in np.flatnonzero(outcome["stable_ready"]):
            self.visits[i]["stable_end"] = float(self.time[i])
            self.phase[i] = Phase.COLLECT
        for i in np.flatnonzero(outcome["complete"]):
            x, h, y = float(outcome["position"][i]), float(outcome["human_velocity"][i]), int(outcome["answer"][i])
            self.timeouts[i] = 0
            # Scripted calibration records labels offline; it never uses a posterior.
            updated = self.cfg.stage != "calibrate" and self.beliefs[i].update(x, y)
            self._stop_visit(i, "answered" if y else "no_answer", position=x, human_velocity=h, answer=y,
                collect_start=float(self.time[i] - self.collector.nc * self.dt), collect_end=float(self.time[i]),
                update_id=len(self.beliefs[i].history), updated=bool(updated),
                posterior=deepcopy(self.beliefs[i].summary), numerics=deepcopy(self.beliefs[i].quadrature.diagnostics))
            self.phase[i] = Phase.SELECT
        for i in np.flatnonzero(active & ~outcome["complete"]):
            visit = self.visits[i]
            if visit is not None and self.time[i] - visit["start_time"] >= self.feedback_cfg.timeout_seconds - 1e-9:
                self._stop_visit(i, "timeout")
                self.timeouts[i] += 1
                if self.cfg.stage != "calibrate" and self.timeouts[i] >= 3:
                    self.query[i] = self.position[i]
                    self.phase[i] = Phase.TIMEOUT_HOLD
                    self.localized[i] = False
                    self.emit(i, "timeout_stop", hold_position=float(self.query[i]))
                else:
                    if self.cfg.stage != "calibrate":
                        self.recovery[i] = (self.position[i] + self.query[i]) / 2
                    self.phase[i] = Phase.SELECT
        approaching = self.phase == Phase.FINAL_APPROACH
        approach = self.approach.observe(samples, self.query, valid, approaching)
        for i in np.flatnonzero(approach["stable_ready"]):
            self.phase[i] = Phase.HOLD
            self.localized[i] = self.ever_localized[i] = True
            self.hold_n[i] = self.hold_count[i] = self.hold_direction[i] = 0
            self.hold_sum[i] = 0.
            self.hold_min[i], self.hold_max[i] = np.inf, -np.inf
            self.emit(i, "hold_enter", posterior=deepcopy(self.beliefs[i].summary))
        # Nonoverlapping HOLD windows start strictly after approach completion.
        holding = (self.phase == Phase.HOLD) & ~approach["stable_ready"]
        good = self.collector.gate(samples, self.query, valid)
        bad = holding & ~good
        self.hold_n[bad] = self.hold_sum[bad] = self.hold_count[bad] = 0
        self.hold_min[bad], self.hold_max[bad] = np.inf, -np.inf
        ids = np.flatnonzero(holding & good)
        self.hold_n[ids] += 1
        self.hold_sum[ids] += samples[ids, 4]
        self.hold_min[ids] = np.minimum(self.hold_min[ids], samples[ids, 0])
        self.hold_max[ids] = np.maximum(self.hold_max[ids], samples[ids, 0])
        for i in ids[self.hold_n[ids] >= self.collector.nc]:
            h = self.hold_sum[i] / self.hold_n[i]
            y = int(-np.sign(h)) if abs(h) > self.feedback_cfg.answer_threshold else 0
            if self.hold_max[i] - self.hold_min[i] > self.feedback_cfg.position_range:
                y = 0
            self.hold_count[i] = self.hold_count[i] + 1 if y and y == self.hold_direction[i] else int(y != 0)
            self.hold_direction[i] = y
            self.hold_n[i] = self.hold_sum[i] = 0
            self.hold_min[i], self.hold_max[i] = np.inf, -np.inf
            self.emit(i, "hold_feedback", human_velocity=float(h), answer=y, streak=int(self.hold_count[i]))
            if self.hold_count[i] >= 4:
                self.localized[i] = False
                median = self.beliefs[i].summary["median"]
                self.probes[i] = deque([float(np.clip(median - .02, .05, .65)),
                                        float(np.clip(median + .02, .05, .65))])
                self.phase[i] = Phase.SELECT
                self.emit(i, "convergence_revoked")

    def finish(self, ids, reason="terminated"):
        for i in ids:
            self._stop_visit(i, reason)
            self.emit(i, "episode_end", reason=reason, phase=Phase(self.phase[i]).name,
                      localized=bool(self.localized[i]), ever_localized=bool(self.ever_localized[i]),
                      posterior=deepcopy(self.beliefs[i].summary), reconstruction=self.beliefs[i].archive())

    def summaries(self):
        return {key: np.array([b.summary[key] for b in self.beliefs])
                for key in ("median", "lower", "upper", "local_probability", "kl_uniform", "update_id")}
