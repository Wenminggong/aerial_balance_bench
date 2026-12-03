import numpy as np
import pytest

from online_human_intent_control.changepoint_weight_ablation import OUTPUT, protocol
from online_human_intent_control.online_estimator import create
from online_human_intent_control.parallel_estimation import ParallelEstimator
from online_human_intent_control.weight_ablation import configuration, scenarios
from refine_offline_human_intent_estimation.data import ObservableStep


def test_closed_loop_changepoint_matrix_and_blind_updates():
    spec = protocol()
    rows = list(scenarios(spec))
    assert len(rows) == 43
    cfg = configuration(spec, rows[0], OUTPUT, "test")
    dt, model = cfg["step_dt"], cfg["estimator_spec"]
    assert (model["holding_seconds"], model["grid"]) == (30, [129, 24])
    serial = create("bayes_changepoint", 3, dt, model)
    parallel = ParallelEstimator("bayes_changepoint", 3, dt, model, 2)
    reference = create("bayes_changepoint", 3, dt, model)
    try:
        for k in range(16):
            if k == 7:
                serial.reset([1])
                parallel.reset([1])
            p = np.array([.2, .4, .45]) + .01*k
            sample = ObservableStep(p, .1*p, p, p, .01*p*k, np.array([True, True, k % 2 == 0]))
            res = serial.update(sample)
            hidden = ObservableStep(p, .1*p, p+99, p-99, sample.human_velocity, sample.active)
            untouched = reference.update(hidden)
            other = parallel.update(hidden)
            for key, value in res.diagnostics.items():
                np.testing.assert_array_equal(value, other.diagnostics[key])
                np.testing.assert_array_equal(value[[0, 2]], untouched.diagnostics[key][[0, 2]])
            if k == 7:
                assert res.estimate[1] == pytest.approx(.35)
                assert res.diagnostics["goal_variance"][1] == pytest.approx(.7**2/12)
                assert np.isnan(res.diagnostics["log_predict_jump"][1])
    finally:
        parallel.close()


def test_interaction_and_holdout_are_episode_level():
    import pandas as pd
    from online_human_intent_control.changepoint_report import contrast_table

    rows = []
    for model, raw_value in (("original", 8.), ("change", 5.)):
        for weight, value in (("time", 7.), ("raw", raw_value), ("fixed_0.75", 10.)):
            for i in range(4):
                score = value + (8. if model == "change" and weight == "raw" and i == 0 else 0.)
                rows.append(dict(estimator=model, weight=weight, env_id=i, full=i!=3, group="weak",
                                 task="switch", window="post", ball_mae_cm=score, intent_mae_cm=score,
                                 actual_weight=.6, executed_rms_m_s=.03))
    t = contrast_table(pd.DataFrame(rows), {1, 2, 3}, dict(bootstrap_seed=2027, bootstrap_replicates=200))
    d = t[(t.weight=="time") & (t.contrast=="interaction") & (t.metric=="ball_mae_cm")].set_index("cohort")
    assert d.loc["held70", ["difference", "ci_low", "ci_high"]].tolist() == [-3.]*3
    assert d.loc["held70", "counts"] == "2/2/2/2"
    assert d.loc["all", "difference"] == pytest.approx(-3 + 8/3)


def test_drop_confirmation_preserves_denominators_and_fallback_gaps(tmp_path):
    from online_human_intent_control.changepoint_report import event_rows

    (tmp_path/"resolved_config.yaml").write_text("step_dt: 0.016666666666666666\n")
    w = np.full((1220, 4), .8)
    w[1200:] = .69
    w[:, 1] = .31
    first = np.ones_like(w, dtype=bool)
    first[100:, 3] = False
    fallback = np.zeros_like(first)
    fallback[1204, 2] = True
    np.savez(tmp_path/"rollout.npz", sample_valid=first, episode_id=np.zeros_like(w, dtype=int),
             velocity_weight_weight=w, acados_nmpc_fallback=fallback)
    rows = event_rows(tmp_path, dict(task="switch", group="weak", weight="raw"))
    assert len(rows) == 4
    assert rows[0]["delay_s"] == pytest.approx(5/60)
    assert rows[1]["low_start"] and not rows[1]["by_1s"]
    assert rows[2]["delay_s"] == pytest.approx(10/60)
    assert not rows[3]["reached_switch"] and not rows[3]["by_5s"]
