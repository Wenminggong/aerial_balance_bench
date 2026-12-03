"""Compare live adapters and closed-loop archives against sealed, blind replay."""
from __future__ import annotations

import numpy as np

from .config import read_yaml
from .intent_change_replay.estimators import Changepoint
from .intent_change_replay.inference import load_input, replay, shard_path
from .intent_change_replay.io import CELLS, digest
from .observations import ObservableStep
from .online_estimator import BRANCH_FIELDS, OnlineChangepoint


def validate_history(directory):
    manifest = read_yaml(directory / "protocol/sources.yaml")
    selection = read_yaml(directory / "protocol/selection.yaml")
    env_id = min(manifest["split"]["evaluate"])
    holding, grid = selection["methods"]["changepoint"], selection["grid"]
    settings = manifest["settings"]
    spec = dict(settings["spec"], holding_seconds=holding, grid=grid)
    checked = {}
    for cell in CELLS:
        estimator = OnlineChangepoint(1, settings["dt"], spec)
        path = shard_path(directory, "evaluate", cell, env_id, "changepoint", holding)
        sensors = directory / "inputs" / cell / "measurements.npy"
        if (digest(path) != read_yaml(path.with_suffix(".yaml"))["sha256"]
                or digest(sensors) != read_yaml(sensors.with_name("sha256.yaml"))[sensors.name]):
            raise ValueError(f"Changed replay source in {cell}")
        summaries = []
        for p, v, h in load_input(directory, cell, env_id):
            sample = ObservableStep(*[np.array([x]) for x in (p, v, np.nan, np.nan, h, True)])
            result = estimator.update(sample)
            diag = result.diagnostics
            summaries.append([*diag["quantiles"][0, [1, 3, 5]], diag["goal_variance"][0],
                              *[diag[key][0] for key in BRANCH_FIELDS]])
        with np.load(path) as archive:
            np.testing.assert_allclose(summaries, np.column_stack((archive["trace"][:, :4], archive["branches"])),
                                       atol=1e-12, rtol=0, equal_nan=True)
        checked[cell] = dict(steps=len(summaries), posterior_sha256=digest(path))
    return dict(status="passed", env_id=env_id, atol=1e-12, cells=checked)


def audit_smoke(directory, cfg):
    spec = cfg["estimator_spec"]
    settings = dict(dt=cfg["step_dt"], weighting=cfg["experiment"]["velocity_weighting"])
    with np.load(directory / "rollout.npz") as a:
        obs, fields, h = a["observations"], a["observation_fields"].tolist(), a["step_human_vel_z"]
        first = a["sample_valid"] & (a["episode_id"] == 0)
        for i in range(first.shape[1]):
            mask = first[:, i]
            samples = np.column_stack((obs[mask, i, fields.index("pb")], obs[mask, i, fields.index("vb")], h[mask, i]))
            model = Changepoint(settings["dt"], spec, spec["holding_seconds"], spec["grid"])
            archived = np.column_stack((a["posterior_quantiles"][mask, i][:, [1, 3, 5]], a["posterior_goal_variance"][mask, i],
                                        a["policy_velocity_weight_target"][mask, i], a["velocity_weight_weight"][mask, i]))
            expected = replay(samples, model, settings)
            np.testing.assert_allclose(archived[:, :5], expected["trace"][:, :5], atol=1e-12, rtol=0)
            np.testing.assert_allclose(archived[:, 5], expected["trace"][:, 5], atol=1e-6, rtol=0)
            branches = np.column_stack([a["posterior_" + key][mask, i] for key in BRANCH_FIELDS])
            np.testing.assert_allclose(branches, expected["branches"], atol=1e-12, rtol=0, equal_nan=True)
    return dict(status="passed", episodes=first.shape[1], transitions=int(first.sum()))
