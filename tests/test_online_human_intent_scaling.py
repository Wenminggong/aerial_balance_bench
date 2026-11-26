from __future__ import annotations

import numpy as np
import pytest

from online_human_intent_control.config import load_experiment
from online_human_intent_control.parallel_estimation import ParallelEstimator
from refine_offline_human_intent_estimation.registry import create
from refine_offline_human_intent_estimation.data import ObservableStep


def test_parallel_estimator_is_bitwise_identical_with_partial_reset():
    cfg = load_experiment(overrides={"estimator": {"method": "bayes_continuous"}})
    serial = create("bayes_continuous", 5, cfg["step_dt"], cfg["estimator_spec"])
    parallel = ParallelEstimator("bayes_continuous", 5, cfg["step_dt"], cfg["estimator_spec"], 2)
    try:
        for k in range(15):
            if k == 8:
                serial.reset([0, 4])
                parallel.reset([0, 4])
            p = .35 + .1*np.sin(np.arange(5)*.2 + k/60)
            sample = ObservableStep(p, .1*np.cos(np.arange(5)*.2+k/60), np.zeros(5), p,
                                    .02*(.3-p), np.asarray([True, True, k % 2 == 0, True, True]))
            expected, actual = serial.update(sample), parallel.update(sample)
            np.testing.assert_array_equal(actual.estimate, expected.estimate)
            np.testing.assert_array_equal(actual.raw, expected.raw)
            for key in expected.diagnostics:
                np.testing.assert_array_equal(actual.diagnostics[key], expected.diagnostics[key])
    finally:
        parallel.close()
    assert not parallel.processes


def test_parallel_estimator_reports_worker_failure():
    cfg = load_experiment(overrides={"estimator": {"method": "bayes_continuous"}})
    estimator = ParallelEstimator("bayes_continuous", 2, cfg["step_dt"], cfg["estimator_spec"], 2)
    try:
        zeros = np.zeros(2)
        sample = ObservableStep(np.full(2, np.nan), zeros, zeros, zeros, zeros, np.ones(2, bool))
        with pytest.raises(RuntimeError, match="Nonfinite active observation"):
            estimator.update(sample)
    finally:
        estimator.close()


def test_native_flat_batch_io_matches_legacy_transfers():
    from baselines.acados_nmpc_core import AcadosNMPCController, AcadosNMPCControllerCfg, acados_available
    from baselines.acados_nmpc_policy import AcadosNMPCPolicyCfg
    if not acados_available():
        pytest.skip("Native acados unavailable")
    cfg = AcadosNMPCPolicyCfg.from_dict(load_experiment()["policy"])
    core = AcadosNMPCControllerCfg(model=cfg.model, objective=cfg.objective,
        constraints=cfg.constraints, solver=cfg.solver, human_motion=cfg.human_motion)
    flat = AcadosNMPCController(core, 4, build_root=cfg.build_root)
    legacy = AcadosNMPCController(core, 4, build_root=cfg.build_root)
    legacy._flat_batch_io = False
    try:
        x = np.tile([.3, 0, .03, 0, 0], (4, 1))
        x[:, 0] = np.linspace(.2, .5, 4)
        parameters = np.tile([.35, 0, .187, 1., -.00485, .01], (4, 31, 1))
        for k in range(12):
            if k == 5:
                flat.reset([1, 3])
                legacy.reset([1, 3])
            x[:, 1] = .02*np.sin(k*.2+np.arange(4))
            a, b = flat.solve(x, parameters), legacy.solve(x, parameters)
            for key in ("action", "status", "fallback", "cost", "max_slack"):
                np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
            for field in ("x", "u"):
                np.testing.assert_array_equal(flat._batch_solver.get_flat(field), legacy._batch_solver.get_flat(field))
    finally:
        flat.close()
        legacy.close()
