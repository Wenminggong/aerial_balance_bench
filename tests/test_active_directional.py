from __future__ import annotations

from dataclasses import replace
import json

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq
import torch

from online_human_intent_control.active_directional import ContinuousBelief, DirectionModel, NumericalConfig, NumericalError
from online_human_intent_control.active_directional.numerics import ContinuousQuadrature
from online_human_intent_control.active_directional.feedback import FeedbackConfig, FeedbackCollector
from online_human_intent_control.active_directional.selection import VisitModel, choose_query
from online_human_intent_control.active_directional.state_machine import ActiveStateMachine, ControlConfig, Phase
from online_human_intent_control.active_directional.config import load_config, resolve_run
from online_human_intent_control.active_directional.policy import ActiveDirectionalPolicy
from online_human_intent_control.active_directional.runtime import ActiveRecorder
from online_human_intent_control.active_directional.calibration import fit_direction, fit_visits, balanced_weights
from online_human_intent_control.active_directional.report import replay_run, bootstrap, episode_metrics
from online_human_intent_control.reporting import save_yaml
from dataclasses import asdict
from online_human_intent_control.observations import current_human_extras
from online_human_intent_control.runner import run_loop
from test_acados_nmpc_policy import fields, observation, make_cfg
from test_online_human_intent_policy import controller, make_online
from test_online_human_intent_runner import FakeEnv, experiment
import baselines.acados_nmpc_policy as acados


MODEL = DirectionModel(.1, .02, 0.)
VISIT = VisitModel((1., -1., -.2), (1., 5., .5))


def machine(n=2, dt=.1, stage="smoke", horizon=20., budget=20.):
    m = ActiveStateMachine(n, dt, MODEL, VISIT, ControlConfig(stage=stage, horizon=horizon, query_budget=budget),
                           FeedbackConfig(), NumericalConfig())
    m.reset(np.arange(n))
    return m


def samples(m, h=-.01):
    result = np.zeros((m.num_envs, 5))
    result[:, 0], result[:, 4] = m.query, h
    return result


def test_uniform_and_continuous_replay_no_grid():
    b = ContinuousBelief(MODEL)
    assert b.summary["median"] == pytest.approx(.35)
    assert b.quadrature.probability(.1, .2) == pytest.approx(1 / 7)
    assert b.summary["kl_uniform"] == pytest.approx(0)
    old = b.quadrature
    assert not b.update(.3, 0)
    assert b.quadrature is old and b.history == []
    for x, y in ((.35, 1), (.5, -1), (.42, 1)):
        b.update(x, y)
    saved = json.loads(json.dumps(b.archive()))
    rebuilt = ContinuousBelief(DirectionModel(**saved["model"]), NumericalConfig(**saved["numerical_config"]),
                              temperature=saved["temperature"], history=saved["history"])
    np.testing.assert_allclose(b.summary["quantiles"], rebuilt.summary["quantiles"], atol=1e-7)
    np.testing.assert_allclose(b.density(np.linspace(0, .7, 137)), rebuilt.density(np.linspace(0, .7, 137)), atol=1e-10)
    assert b.density(np.array([0., .7])).min() > 0  # No posterior tail deletion.
    assert len(b.history) == 3
    assert abs(b.summary["median"] * 1000 - round(b.summary["median"] * 1000)) > 1e-3


@pytest.mark.parametrize("center,scale", [(.001, .0002), (.699, .0002), (.317123, .00001), (.4, .02)])
def test_quadrature_peaks_against_independent_quad(center, scale):
    log_density = lambda g: -.5 * ((np.asarray(g) - center) / scale) ** 2
    q = ContinuousQuadrature(log_density)
    strict = ContinuousQuadrature(log_density, config=NumericalConfig(relative_tolerance=1e-11,
                absolute_tolerance=1e-13, quantile_tolerance=1e-10))
    points = sorted(set([0., .7, *np.clip(center + np.array([-10, -3, 0, 3, 10]) * scale, 0, .7)]))
    def integral(a, b):
        interior = [p for p in points if a < p < b]
        return quad(lambda g: float(np.exp(log_density(g))), a, b, points=interior,
                    epsabs=1e-13, epsrel=1e-11, limit=1000)[0]
    mass = integral(0, .7)
    for p in (.025, .5, .975):
        expected = brentq(lambda x: integral(0, x) / mass - p, 0, .7, xtol=1e-11)
        assert abs(q.quantile(p) - expected) < 1e-5
        assert abs(q.quantile(p) - strict.quantile(p)) < 1e-5
    assert abs(q.probability(center - scale, center + scale) - integral(center - scale, center + scale) / mass) < 1e-6


def test_information_integral_and_explicit_budget_failure():
    b = ContinuousBelief(DirectionModel(.01, .002, .02), history=[(.3, 1), (.4, -1)] * 10)
    from online_human_intent_control.active_directional.belief import entropy
    info = b.information(.31)
    plus = lambda x: float(b.model.plus(x, .31))
    p = quad(lambda x: float(b.density(x)) * plus(x), 0, .7, epsabs=1e-11, points=[.3, .32, .33, .4, .42])[0]
    h = quad(lambda x: float(b.density(x)) * entropy(plus(x)), 0, .7, epsabs=1e-11, points=[.3, .32, .33, .4, .42])[0]
    assert info["information_nats"] == pytest.approx(entropy(p) - h, abs=1e-8)
    assert np.all(np.array(info["numerics"]["absolute_errors"]) <= info["numerics"]["tolerances"])
    with pytest.raises(NumericalError) as err:
        ContinuousQuadrature(lambda g: -.5 * ((g - .321) / .00001) ** 2,
            config=NumericalConfig(initial_panels=2, max_panels=2, retry_panels=2))
    assert err.value.diagnostics["retries"] == 1


def test_fresh_windows_instability_solver_and_no_answer():
    c = FeedbackCollector(2, .1, FeedbackConfig())
    x = np.array([[.35, 0, 0, 0, -.01], [.35, 0, 0, 0, 0.]])
    for _ in range(5):
        result = c.observe(x, np.full(2, .35), np.ones(2, bool), np.ones(2, bool))
    assert result["stable_ready"].all() and not result["complete"].any()
    for _ in range(4):
        assert not c.observe(x, np.full(2, .35), np.ones(2, bool), np.ones(2, bool))["complete"].any()
    result = c.observe(x, np.full(2, .35), np.array([False, True]), np.ones(2, bool))
    assert result["invalidated"][0] and not result["complete"][0]
    assert result["complete"][1] and result["answer"][1] == 0
    for _ in range(10):
        result = c.observe(x, np.full(2, .35), np.ones(2, bool), np.array([True, False]))
    assert result["complete"][0] and result["answer"][0] == 1


def test_one_update_causal_switch_partial_reset():
    m = machine()
    m.prepare(np.array([.1, .1]))
    assert np.all(m.query == .35)  # Direct .25m initial move.
    for _ in range(10):
        m.observe(samples(m), np.ones(2, bool))
    assert all(len(b.history) == 1 for b in m.beliefs)
    assert np.all(m.query == .35)  # Feedback alone cannot retroactively change reference.
    m.prepare(m.position)
    assert np.all(np.abs(m.query - .35) >= .005)
    ends = [e for e in m.events if e["kind"] == "query_end"]
    assert all(e["stable_end"] == pytest.approx(.5) and e["collect_start"] == pytest.approx(.5) for e in ends)
    m.reset([0])
    assert len(m.beliefs[0].history) == 0 and len(m.beliefs[1].history) == 1
    assert m.query_id.tolist() == [0, 2]


def test_timeout_midpoint_three_failures_and_budget_priority():
    m = machine(n=1, stage="evaluate", horizon=60, budget=50)
    m.prepare([.1])
    for attempt in range(3):
        for _ in range(100):
            m.observe(np.array([[.1, .1, 0, 0, .1]]), np.ones(1, bool))
        if attempt < 2:
            previous = m.query[0]
            m.prepare([.1])
            assert m.query[0] == pytest.approx((.1 + previous) / 2)
    assert m.phase[0] == Phase.TIMEOUT_HOLD and m.query[0] == .1
    for _ in range(210):
        m.observe(np.array([[.1, 0, 0, 0, 0]]), np.ones(1, bool))
    assert m.phase[0] == Phase.TIMEOUT_HOLD and m.query[0] == .1
    assert not m.beliefs[0].history


def test_hold_revocation_forces_two_distinct_queries():
    m = machine(n=1)
    m.query_id[0] = 1
    m.beliefs[0].summary.update(median=.35, local_probability=.96)
    m.prepare([.35])
    assert m.phase[0] == Phase.FINAL_APPROACH
    for _ in range(10):
        m.observe(samples(m), np.ones(1, bool))
    assert m.localized[0] and m.phase[0] == Phase.HOLD
    for _ in range(20):
        m.observe(samples(m), np.ones(1, bool))
    assert not m.localized[0] and len(m.probes[0]) == 2
    m.prepare(m.position)
    q1 = m.query[0]
    for _ in range(10):
        m.observe(samples(m, h=0), np.ones(1, bool))
    m.prepare(m.position)
    assert abs(m.query[0] - q1) >= .02 and not m.probes[0]
    assert not m.beliefs[0].history


def test_no_maximum_query_displacement_and_candidate_replay():
    b = ContinuousBelief(MODEL)
    q, scores, _ = choose_query(b, "information_rate", .05, .05, 1, VISIT, 1)
    assert q - .05 > .1
    assert all(abs(s["query"] - .05) >= .005 for s in scores)
    for score in scores:
        assert score["score"] == pytest.approx(score["answer_probability"] * b.information(score["query"])["information_nats"] / score["duration"])


def test_active_reference_all_slots_hidden_goal_and_command_continuity(controller):
    def new_policy():
        cfg = make_cfg(predictor=True)
        cfg.state_predictor.delay_step = 4
        cfg.human_motion.enabled = True
        nmpc = acados.AcadosNMPCPolicy(cfg, 2, "cpu", 1 / 60, raw_observation_fields=fields(6))
        p = ActiveDirectionalPolicy(nmpc, machine(dt=1 / 60), fields(6))
        p.reset()
        return p
    first, second = new_policy(), new_policy()
    raw, poison = observation(2, 6), observation(2, 6)
    poison[:, first.adapter.positions + first.adapter.velocities] = torch.nan
    for k in range(3):
        if k == 1:
            for p in (first, second):
                p.machine.query[:] = .65
        for p, obs in ((first, raw), (second, poison)):
            action = p.act(obs, current_human_extras(torch.zeros(2)))
            assert torch.all(p.robot_observation[:, p.adapter.positions] == (.35 if k == 0 else .65))
            assert torch.all(p.robot_observation[:, p.adapter.velocities] == 0)
            if p is first:
                expected = action.clone()
            else:
                torch.testing.assert_close(action, expected)
            p.observe_feedback(ball_position=torch.full((2,), .35), ball_velocity=torch.zeros(2),
                beam_angle=torch.zeros(2), angular_velocity=torch.zeros(2), human_velocity=torch.zeros(2),
                solver_status=np.zeros(2), fallback=np.zeros(2), valid_mask=np.ones(2, bool))
        torch.testing.assert_close(first.nmpc.state_predictor.command_z, second.nmpc.state_predictor.command_z)
    assert len(first.nmpc.controller.reset_calls) == 1


def test_runner_optional_boundary_uses_terminal_snapshot(controller):
    class MeasuredEnv(FakeEnv):
        def step(self, actions):
            result = super().step(actions)
            result[-1]["step"].update(vb=torch.zeros(2), theta=torch.zeros(2), omega=torch.zeros(2))
            return result
    policy = make_online()
    calls = []
    def observe_feedback(**values):
        calls.append(values)
        assert set(values) == {"ball_position", "ball_velocity", "beam_angle", "angular_velocity", "human_velocity",
                               "solver_status", "fallback", "valid_mask"}
        return policy.observe_transition(values["ball_position"], values["human_velocity"])
    policy.observe_feedback = observe_feedback
    recorder = ActiveRecorder(2, fields(6))
    run_loop(MeasuredEnv(), policy, experiment(), recorder)
    assert calls[1]["ball_position"][0] == pytest.approx(.22)
    assert calls[1]["human_velocity"][0] == pytest.approx(.12)


def test_standalone_config_no_estimator_and_matching_formal_seeds():
    cfg = load_config()
    assert "estimator" not in cfg
    first = resolve_run(cfg, "evaluate", "middle", "posterior_median")
    second = resolve_run(cfg, "evaluate", "middle", "information_rate")
    assert first["environment"] == second["environment"]
    assert first["environment"]["unified_tracking_task"]["random_ramp_dwell_num_segments"] == 16
    assert first["control"]["query_budget"] == 50
    smoke = resolve_run(cfg, "smoke", "middle", "information_rate")
    assert smoke["environment"]["env"]["num_envs"] == 2
    assert smoke["control"]["query_budget"] == 20


def test_calibration_holds_out_complete_episodes_and_equal_sources():
    rng = np.random.default_rng(123)
    rows = []
    for source in ("historical", "active"):
        for group in ("weak", "middle", "strong"):
            for i in range(40):
                x, g = rng.uniform(.1, .6, 2)
                y = 1 if rng.random() < MODEL.plus(g, x) else -1
                rows.append(dict(source=source, group=group, env_id=i, split="train" if i < 30 else "holdout",
                    reason="answered" if i % 5 else "timeout", censored=False, goal=g, position=x, answer=y,
                    distance=abs(x - .35), reversal=bool(i % 2), duration=2 + 5 * abs(x - .35)))
    model, _ = fit_direction(rows)
    visits = fit_visits([r for r in rows if r["source"] == "active"])
    for r in rows:
        if r["split"] == "holdout":
            r.update(goal=-999, answer=-r["answer"], duration=999)
    assert fit_direction(rows)[0] == model
    assert fit_visits([r for r in rows if r["source"] == "active"]) == visits
    weights = balanced_weights(rows)
    assert weights[:120].sum() == pytest.approx(.5)
    assert min(visits.duration_coefficients) >= 0
    assert 1 <= visits.predict(.6, True)[1] <= 10


def test_deadline_discards_incomplete_window_and_silent_visit_clears_timeout():
    m = machine(n=1, stage="evaluate", horizon=2, budget=1.5)
    m.prepare([.35])
    m.timeouts[0] = 2
    for _ in range(10):
        m.observe(samples(m, h=0), np.ones(1, bool))
    assert m.timeouts[0] == 0 and not m.beliefs[0].history
    m.prepare(m.position)
    for _ in range(5):
        m.observe(samples(m), np.ones(1, bool))
    assert m.phase[0] == Phase.FINAL
    assert m.query[0] == .35
    assert not m.beliefs[0].history
    canceled = [e for e in m.events if e["kind"] == "query_end"][-1]
    assert canceled["reason"] == "budget" and canceled["censored"]


def test_archive_reconstructs_posteriors_and_candidates(tmp_path):
    m = machine(n=1)
    m.prepare([.35])
    for _ in range(10):
        m.observe(samples(m), np.ones(1, bool))
    m.prepare(m.position)
    for _ in range(10):
        m.observe(samples(m, h=.01), np.ones(1, bool))
    m.finish([0], "horizon")
    save_yaml({"direction": asdict(MODEL), "visit": asdict(VISIT)}, tmp_path / "model.yaml")
    save_yaml({"numerics": asdict(NumericalConfig()), "control": {"temperature": .5}}, tmp_path / "resolved_config.yaml")
    (tmp_path / "query_events.jsonl").write_text("\n".join(json.dumps(e) for e in m.events))
    result = replay_run(tmp_path)
    assert result["passed"] and result["accepted_updates"] == 2 and result["candidate_scores_checked"] > 0
    boot = bootstrap([{"metric": 0.}, {"metric": np.nan}, {"metric": 1.}], 100, 1)
    assert boot["metric"]["mean"] == .5 and boot["metric"]["valid_episodes"] == 2


def test_metrics_keep_early_failures_in_success_denominator_without_tail_fill(tmp_path):
    shape = (60, 2)
    valid = np.ones(shape, dtype=bool)
    valid[10:, 0] = False
    terminated, truncated = np.zeros(shape, bool), np.zeros(shape, bool)
    terminated[9, 0], truncated[-1, 1] = True, True
    goals = np.tile([.3, .4], (60, 1))
    observations = np.zeros((60, 2, 11))
    observations[:, :, 0] = goals
    arrays = {"sample_valid": valid, "episode_id": np.zeros(shape, int), "terminated": terminated,
        "truncated": truncated, "estimate_time_s": np.tile(np.arange(1, 61)[:, None], (1, 2)),
        "estimate": goals + .005, "step_pb": goals, "step_pg": goals, "active_lower": goals - .02,
        "active_upper": goals + .02, "active_localized": np.zeros(shape, bool), "active_update_id": np.ones(shape),
        "observations": observations, **{k: np.full(shape, .001) for k in
            ("policy_act_wall_time", "estimator_wall_time", "decision_wall_time")}}
    np.savez_compressed(tmp_path / "rollout.npz", **arrays)
    save_yaml({"environment": {"env": {"num_envs": 2, "episode_length_s": 60}}, "step_dt": 1.,
               "strategy": "information_rate", "human_group": "middle"}, tmp_path / "resolved_config.yaml")
    (tmp_path / "query_events.jsonl").write_text(json.dumps({"env_id": 0, "kind": "model_convergence",
        "posterior": {"median": .5}}) + "\n")
    rows, timing = episode_metrics(tmp_path)
    metrics = bootstrap(rows, 100, 1)
    assert metrics["final_1s_success_1cm"]["mean"] == .5
    assert metrics["ball_error_60s"]["valid_episodes"] == 1
    assert metrics["ball_error_30s"]["valid_episodes"] == 1
    assert metrics["last5s_ball_mae"]["valid_episodes"] == 1
    assert metrics["false_model_convergence"]["mean"] == .5
    assert timing["decision_wall_time"]["batch_calls"] == 60
