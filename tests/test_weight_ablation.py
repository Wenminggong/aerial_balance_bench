from types import SimpleNamespace

import numpy as np
import pytest
import torch

from online_human_intent_control.goal_switch import HiddenGoalSwitch, sample_goal, switch_tick
from online_human_intent_control.weight_ablation import PROTOCOL, configuration, read_yaml, scenarios


def test_matrix_and_switch_timing(tmp_path):
    protocol = read_yaml(PROTOCOL)
    rows = list(scenarios(protocol))
    assert len(set(rows)) == 43
    cfg = configuration(protocol, rows[0], tmp_path, "test")
    env = SimpleNamespace(task=SimpleNamespace(center=torch.tensor([.2, .35])),
                          episode_length_buf=torch.tensor([1199, 1200]), num_envs=2)
    episodes = np.zeros(2, dtype=int)
    schedule = HiddenGoalSwitch(cfg, env, episodes)
    before = env.task.center.clone()
    schedule.before_transition(env)
    assert env.task.center[0] == before[0]
    assert env.task.center[1] == schedule.second[1]
    assert abs(env.task.center[1] - before[1]) >= .1 - 1e-7
    env.episode_length_buf += 1
    schedule.before_transition(env)
    torch.testing.assert_close(env.task.center, schedule.second)
    untouched = schedule.second[0].clone()
    episodes[1] += 1
    env.task.center[1], env.episode_length_buf[1] = .45, 0
    schedule.reset(env, [1], episodes)
    schedule.before_transition(env)
    assert schedule.switched.tolist() == [True, False]
    assert env.task.center[1] == .45 and schedule.second[0] == untouched
    fixed = configuration(protocol, rows[1], tmp_path, "test")
    assert "goal_switch" not in fixed["experiment"]
    assert not fixed["policy"]["human_motion"]["enabled"]


def test_jump_sampler_and_configuration():
    for initial in np.linspace(.2, .5, 41):
        x = np.array([sample_goal(initial, (.2, .5), .1, u) for u in np.arange(0, 1, .01)])
        assert np.all((x >= .2 - 1e-12) & (x <= .5 + 1e-12) & (abs(x-initial) >= .1-1e-12))
    for seconds, jump in [(40, .1), (0, .1), (20.001, .1), (20, .16)]:
        with pytest.raises(ValueError):
            switch_tick({"seconds": seconds, "min_jump_m": jump}, 1/60, 40, (.2, .5))


def test_recovery_requires_uninterrupted_valid_second():
    from online_human_intent_control.ablation_report import recovery
    # Two samples per second, with a break and then a valid streak in env 0.
    err = np.array([[0., 0.], [0., 0.], [1., 1.], [3., 1.], [1., 1.], [2., 1.]])
    valid = np.ones(err.shape, bool)
    valid[3:, 1] = False
    times = recovery(err, valid, boundary=2, dwell=2, dt=.5)
    assert times[0] == 2.
    assert np.isnan(times[1])


@pytest.mark.parametrize("method,posterior", [("bayes_continuous", "posterior_covariance"),
                                            ("bayes_changepoint", "posterior_goal_variance")])
def test_switch_transition_visibility_and_autoreset(monkeypatch, method, posterior):
    import baselines.acados_nmpc_policy as acados
    from test_online_human_intent_runner import FakeEnv, experiment
    from test_online_human_intent_policy import CountingController, make_online
    from test_acados_nmpc_policy import fields
    from online_human_intent_control.reporting import RolloutRecorder
    from online_human_intent_control.runner import run_loop

    class SwitchingEnv(FakeEnv):
        def reset(self):
            self.task = SimpleNamespace(center=torch.tensor([.32, .38]))
            self.episode_length_buf = torch.zeros(2, dtype=int)
            return super().reset()

        def step(self, actions):
            goal_seen_by_human = self.task.center.clone()
            obs, reward, term, trunc, info = super().step(actions)
            info["step"]["pg"] = goal_seen_by_human
            self.episode_length_buf += 1
            self.episode_length_buf[term | trunc] = 0
            self.task.center[term | trunc] = .35
            return obs, reward, term, trunc, info

    monkeypatch.setattr(acados, "AcadosNMPCController", CountingController)
    cfg = experiment()
    cfg["experiment"]["runner"]["first_episode_only"] = True
    cfg["experiment"]["goal_switch"] = dict(seconds=2*cfg["step_dt"], min_jump_m=.1)
    cases = []
    for value in (.001, .999):
        monkeypatch.setattr("online_human_intent_control.goal_switch.sample_goal",
                            lambda first, bounds, jump, u, fixed=value: sample_goal(first, bounds, jump, fixed))
        recorder = RolloutRecorder(2, fields(6), profile="weighted")
        run_loop(SwitchingEnv(), make_online(method=method), cfg, recorder)
        cases.append(recorder.arrays())
    a, b = cases
    # First environment terminates exactly at the boundary, and the new episode starts unswitched.
    np.testing.assert_allclose(a["step_pg"][:,0], [.32,.32,.35,.35])
    np.testing.assert_allclose(a["step_pg"][:2,1], [.38,.38])
    assert a["step_pg"][2,1] == a["schedule_second_goal"][2,1] != b["step_pg"][2,1]
    for key in ("actions", "policy_estimate", posterior):
        np.testing.assert_array_equal(a[key][:3], b[key][:3])
