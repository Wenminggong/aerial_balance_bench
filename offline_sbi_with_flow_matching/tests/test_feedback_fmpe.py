"""Regressions for unpaired feedback goals, survival filtering, and real-baseline reuse."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from offline_sbi_with_flow_matching.feedback_fmpe import data as feedback
from offline_sbi_with_flow_matching.feedback_fmpe.report import _analyze, compare_real, regular_frames, select_architecture
from offline_sbi_with_flow_matching.feedback_fmpe.runner import evaluate
from offline_sbi_with_flow_matching.median_mae import BAYES, GRU, aggregate
from offline_sbi_with_flow_matching.protocol import DT, MODELS, N_STEPS, REAL_GROUPS, TRAIN_SEEDS, Protocol
from offline_sbi_with_flow_matching.training import epoch_batches
from refine_offline_human_intent_estimation.data.core import Episode


def assignment():
    planned = pd.DataFrame([
        {"uid": f"{g}-{i}", "group": g, "env_id": i, "pair_id": f"{g}-{i}", "base_id": f"{g}-{i}",
         "split": part, "goal_m": float(np.float32(.15 + .1*i + .03*j)), "initial_pb_m": .35}
        for j, g in enumerate(("G01", "G02")) for i, part in enumerate(("train", "validation", "test"))])
    rows = planned.assign(actual_initial_pb_m=.35, actual_goal_m=planned.goal_m, episode_id=0,
                          start_step=0, stop_step_exclusive=N_STEPS, length_steps=N_STEPS,
                          terminated=False, truncated=True, ending="timeout")
    rows.loc[1, ["stop_step_exclusive", "length_steps", "terminated", "truncated", "ending"]] = [
        23, 23, True, False, "terminated"]
    return planned, rows


def test_filter_after_split_and_flat_goals_ignore_autoresets(monkeypatch):
    planned, observed = assignment()
    index = feedback.index_episodes(planned.sample(frac=1), observed.sample(frac=1))
    excluded = index[~index.included]
    assert excluded.uid.tolist() == ["G01-1"] and excluded.split.tolist() == ["validation"]
    assert excluded.cache_row.tolist() == [-1]
    kept = index[index.included].reset_index(drop=True)
    x = np.empty((len(kept), N_STEPS, 5), dtype=np.float32)
    monkeypatch.setattr(feedback, "N_ENVS", 3)
    for group, part in index.groupby("group"):
        episodes = []
        for row in part.itertuples():
            values = np.full((row.length_steps, 5), row.goal_m)
            values[0, 0] = row.actual_initial_pb_m
            episodes.append(Episode(row.env_id, 0, values, row.goal_m, DT, row.ending))
            if row.terminated:
                episodes.append(Episode(row.env_id, 1, np.full((N_STEPS, 5), 100.), .59, DT, "timeout"))
        monkeypatch.setattr(feedback, "load_dataset", lambda p: (episodes, {"num_envs": 3, "step_dt": DT, "files": {}}))
        assert feedback._cache_group(group, part, x, {"files": {}}) == len(episodes)
    ids = {p: kept.loc[kept.split.eq(p), "cache_row"].tolist() for p in feedback.SPLITS}
    data = feedback.FeedbackPrepared(x, kept.goal_m.to_numpy(dtype=np.float32), ids, {}, kept)
    keys, *_ = next(epoch_batches(ids["train"], data.paired_env_count, 1, Protocol()))
    values, goals = data.read_batch(keys, 2)
    np.testing.assert_array_equal(values[:, 1, 0], goals)
    assert len(set(goals)) == 2 and set(kept.iloc[keys].env_id) == {0}
    assert [(t.group, t.trial_id) for t in data.trials("validation")] == [("G02", 1)]
    assert x.max() < 1


@pytest.mark.parametrize("field", ["base_id", "pair_id"])
def test_related_assignments_cannot_cross_splits(field):
    planned, observed = assignment()
    for df in (planned, observed):
        df.loc[1, field] = df.loc[0, field]
    with pytest.raises(ValueError, match="crosses"):
        feedback.index_episodes(planned, observed)


def test_physical_termination_at_horizon_has_priority_over_timeout():
    planned, observed = assignment()
    observed.loc[0, ["terminated", "ending"]] = [True, "terminated"]
    first = feedback.index_episodes(planned, observed).set_index("uid").loc["G01-0"]
    assert first.length_steps == N_STEPS and first.truncated and first.split == "train"
    assert not first.included and first.cache_row == -1


def test_real_architecture_choice_weights_operators_and_resolves_unrounded_ties():
    a, b = MODELS
    rows = pd.DataFrame({"group": [REAL_GROUPS[0]]*4 + [REAL_GROUPS[1]], "score_time_s": .2,
                         a: [1., 1., 1., 1., 5.], b: [3., 3., 3., 3., 2.]})
    assert rows[a].mean() < rows[b].mean()
    winner, table = select_architecture(rows, {a: .05, b: .07})
    assert winner == b and table.set_index("model").loc[a, "macro_mae_cm"] == 3.
    rows[b] = rows[a]
    assert select_architecture(rows, {a: .06, b: .05})[0] == b
    assert select_architecture(rows, {a: .05, b: .05})[0] == a


@pytest.mark.parametrize("winner", MODELS)
def test_curve_reuse_paired_trials_and_confidence_intervals(tmp_path, monkeypatch, winner):
    # Every physical trial has a distinct error. Frame replication must not make the CI narrower.
    old = pd.DataFrame([{"group": group, "id": i, "score_time_s": float(t*.2),
                         "frame": t*12-1, "source_time_s": float(t*.2), "goal_m": .35,
                         GRU: float(3+i), BAYES: float(4+i)}
                        for group, n in zip(REAL_GROUPS, (12, 9)) for i in range(n) for t in range(1, 150)])
    baseline = tmp_path / "archived.csv"
    aggregate(old).to_csv(baseline, index=False, float_format="%.12g")
    new = old.drop(columns=[GRU, BAYES]).assign(**{winner: old[GRU] - 1})
    plots = []
    monkeypatch.setattr("offline_sbi_with_flow_matching.feedback_fmpe.report.plot_curves",
                        lambda curves, groups, out, styles: plots.append(list(styles)))
    compare_real(tmp_path, baseline, old, new.sample(frac=1), winner)
    combined = tmp_path / "pointwise_mae.csv"
    assert combined.read_bytes().startswith(baseline.read_bytes())
    assert len(pd.read_csv(combined)) == 894 and plots == [[GRU, BAYES, f"feedback_startup/{winner}"]]
    delta = pd.read_csv(tmp_path / "paired_deltas_cm.csv")
    for method, value in ((GRU, -1), (BAYES, -2)):
        np.testing.assert_allclose(delta.loc[delta.reference.eq(method),
                                   ["new_minus_reference_cm", "ci_low_cm", "ci_high_cm"]], value)
    new.loc[0, "frame"] += 1
    with pytest.raises(ValueError, match="differs"):
        compare_real(tmp_path, baseline, old, new, winner)


@pytest.fixture
def replay_grid():
    trial_rows = pd.DataFrame({"group": ["G01", "G02"], "env_id": [7, 7], "goal_m": [.20, .50]})
    data = feedback.FeedbackPrepared(np.empty(0), np.empty(0), {"test": [0, 1]}, {}, trial_rows)
    tables = []
    for domain, entries in (("simulation", trial_rows.itertuples(index=False, name=None)),
                            ("real", ((g, i, .35) for g, n in zip(REAL_GROUPS, (12, 9)) for i in range(n)))):
        seconds = np.arange(1, 151, dtype=float) * .2
        if domain == "real":
            seconds[-1] = 29.91
        for g, i, goal in entries:
            ticks = np.arange(len(seconds))
            tables.append(pd.DataFrame(dict(domain=domain, group=g, id=i, goal_m=goal, score_time_s=seconds,
                          source_time_s=seconds, frame=np.rint(seconds/DT).astype(int)-1,
                          terminal=(ticks == 149).astype(int), on_grid=((ticks < 149) | (domain == "simulation")).astype(int),
                          q05=.11, q25=.21, median=.35, q75=.49, q95=.59, crps=.03, mass_below_010=0., mass_above_060=0.)))
    return data, pd.concat(tables, ignore_index=True)


def test_grid_verifies_simulation_test_identities_and_keeps_real_terminal_separate(replay_grid):
    data, frames = replay_grid
    assert len(regular_frames(frames, data)) == 2*150 + 21*149
    frames.loc[frames.group.eq("G02"), "goal_m"] = .20
    with pytest.raises(AssertionError):
        regular_frames(frames, data)


def test_six_archives_score_absolute_error_before_seed_average(tmp_path, replay_grid):
    data, frames = replay_grid
    cells, roster = [], {}
    for name in MODELS:
        for seed in TRAIN_SEEDS:
            error = (.02 if seed > TRAIN_SEEDS[0] else -.02) if name == GRU else .0125
            path = tmp_path / f"{seed}-{name}.csv.gz"
            frames.assign(q05=.001, q25=.01, median=frames.goal_m + error, q75=.68,
                          q95=.69).to_csv(path, index=False)
            cells.append(dict(model=name, seed=seed, path=path.name))
            roster[seed, name] = dict(model=name, seed=seed, best_epoch=1, epochs=2, optimizer_updates=2,
                                      validation_crps_m=.01, parameters=1, training_validation_seconds=1,
                                      checkpoint_sha256="fixture")
    out = tmp_path / "analysis"
    out.mkdir()
    _analyze(tmp_path, out, cells, roster, data)
    scores = pd.read_csv(out / "architecture_selection.csv").set_index("model")
    assert scores.loc[GRU, "macro_mae_cm"] == pytest.approx(2.)
    assert scores.loc["transformer_fmpe", "macro_mae_cm"] == pytest.approx(1.25)
    assert json.loads((out / "selection.json").read_text())["winner"] == "transformer_fmpe"
    assert set(pd.read_csv(out / "summary_by_seed.csv").seed) == set(TRAIN_SEEDS)


def test_feedback_evaluation_requires_all_six_before_reading_humans(tmp_path, monkeypatch):
    monkeypatch.setattr("offline_sbi_with_flow_matching.feedback_fmpe.runner.real_trials",
                        lambda: pytest.fail("Real trials read before freeze"))
    with pytest.raises(FileNotFoundError, match="all six"):
        evaluate(tmp_path, None, None)
