"""Selection controls, archive compatibility and physical macro weights."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from offline_sbi_with_flow_matching import scoring, training
from offline_sbi_with_flow_matching.protocol import FEATURES, MedianMAEProtocol, Protocol
from offline_sbi_with_flow_matching.feedback_fmpe.mae_analysis import METRICS, paired_contrasts, summaries
from offline_sbi_with_flow_matching.feedback_fmpe import mae_replay
from offline_sbi_with_flow_matching.feedback_fmpe.mae_report import render
from offline_sbi_with_flow_matching.median_mae import BAYES
from offline_sbi_with_flow_matching.protocol import MODELS, TRAIN_SEEDS


@pytest.mark.parametrize(("mae", "patience", "best_b", "best_c", "stop"), [
    ([.3, .1, .1, .2, .0], 2, 2, 2, 4),
    ([.1, .1, .2, .0], 2, 1, 1, 3),
    ([.4, .3, .2, .1, .08, .09, .09], 2, 4, 5, 7),
    ([.4, .3, .25, .22, .19, .16], 3, 4, 6, 6),
])
def test_paired_mae_checkpoints(tmp_path, monkeypatch, mae, patience, best_b, best_c, stop):
    cfg = MedianMAEProtocol(epochs=len(mae), control_epochs=4, patience=patience)
    scores = iter((.01 + i*.01, m) for i, m in enumerate(mae))
    monkeypatch.setattr(training, "validation_scores", lambda *args: next(scores))
    monkeypatch.setattr(training, "epoch_batches", lambda *args: [None])
    monkeypatch.setattr(training, "update_batch", lambda *args: 1.)
    data = SimpleNamespace(audit={"fingerprint": "example", "normalizer": {
        "mean": [0.]*len(FEATURES), "std": [1.]*len(FEATURES)}}, ids={"train": [0]},
        paired_env_count=None, groups=["G01"], trials=lambda part: [])
    info = training.train(tmp_path, data, "gru_fmpe", torch.device("cpu"), cfg)
    assert (info["control_100"]["best_epoch"], info["best_epoch"], info["epochs"]) == (best_b, best_c, stop)
    assert (info["checkpoint_sha256"] == info["control_100"]["checkpoint_sha256"]) == (best_b == best_c)
    assert info["validation_crps_m"] == pytest.approx(best_c*.01)
    folder = tmp_path / "models/gru_fmpe"
    for file, expected in (("best.pt", best_c), ("best_100.pt", best_b)):
        saved = torch.load(folder / file, weights_only=True)
        assert saved["epoch"] == expected and saved["validation_median_mae_m"] == mae[expected-1]
        with pytest.raises(ValueError, match="mismatch"):
            training.load_frozen(folder / file, "gru_fmpe", data, torch.device("cpu"), Protocol())


def test_validation_averages_time_then_trial_then_group(monkeypatch):
    called = []
    def stream(*args):
        called.append(True)
        for group, errors in (("G01", [-.2, .2]), ("G01", [0.]), ("G02", [.4])):
            stats = np.zeros((len(errors), len(scoring.STAT_FIELDS)))
            stats[:, scoring.STAT_FIELDS.index("median")] = .25 + np.asarray(errors)
            stats[:, scoring.CRPS] = .03
            yield SimpleNamespace(trial=SimpleNamespace(group=group, goal=.25), statistics=stats)
    monkeypatch.setattr(scoring, "replay", stream)
    assert scoring.validation_scores(None, [], Protocol(), 1, ["G01", "G02"]) == pytest.approx((.03, .25))
    assert len(called) == 1


def test_bootstrap_respects_pid_pairing_feedback_families_and_operator_weights():
    rows = []
    for domain, groups in (("real", [("A", [1]), ("B", [1,2,3])]),
                           ("simulation_03", [("weak",[1,2]), ("strong",[1,2])]),
                           ("feedback_startup", [("G01",[1,2,3]), ("G02",[1])])):
        for group, ids in groups:
            for i in ids:
                change = (i if group == "weak" else -i) if domain == "simulation_03" else i
                for m, p, seed in [(m,p,s) for m in MODELS for p in "ABC" for s in TRAIN_SEEDS]+[(BAYES,"Bayes",0)]:
                    v = .1 + (.01*change if p in ("B","C") else 0.)
                    rows.append(dict(domain=domain, window="full", group=group, id=i, goal_m=.35, model=m,
                                     protocol=p, seed=seed, **dict.fromkeys(METRICS,v)))
    episodes = pd.DataFrame(rows)
    data = SimpleNamespace(rows=pd.DataFrame({"group":["G01","G01","G01","G02"], "env_id":[1,2,3,1],
                                               "base_id":["same","same","same","other"]}))
    tab = paired_contrasts(episodes, data, 120).query("model == 'gru_fmpe' and metric == 'mae'")
    tab = tab.set_index(["domain","group","contrast"])
    assert tab.loc[("real","macro","C-A"),"delta_cm"] == pytest.approx(1.5)
    for key, value in ((("feedback_startup","G01","C-A"),2.), (("simulation_03","macro","B-A"),0.),
                       (("real","macro","C-B"),0.)):
        np.testing.assert_allclose(tab.loc[key, ["delta_cm","ci_low_cm","ci_high_cm"]].to_numpy(float),
                                   value, atol=1e-12)
    _, summary = summaries(episodes)
    row = summary.query("domain == 'real' and group == 'macro' and protocol == 'C' and model == 'gru_fmpe'").iloc[0]
    assert row.mae == pytest.approx(.115) and row.n_trials == 4


def test_same_frozen_parameters_share_one_replay(tmp_path, monkeypatch):
    paths = [tmp_path / f"{p}.pt" for p in "ABC"]
    for p, path in zip("ABC", paths):
        torch.save({"selection": p, "state_dict": {"weight": torch.tensor([.3]), "n": torch.tensor(2)}}, path)
    states = [mae_replay.inference_state_digest(path) for path in paths]
    assert len(set(states)) == 1
    roster = [mae_replay.Weight(p, 2026, "gru_fmpe", path, p, state, 2, Protocol())
              for p, path, state in zip("ABC", paths, states)]
    calls = []
    def predict(*args):
        calls.append(args[4].protocol)
        return {"path": "sim.csv.gz", "predictions_sha256": "data"}
    monkeypatch.setattr(mae_replay, "model_predictions", predict)
    cells = mae_replay.replay_roster(tmp_path, "simulation_03", None, [], roster, torch.device("cpu"), "fixture")
    assert calls == ["A"]
    assert [c["checkpoint_sha256"] for c in cells] == list("ABC")
    assert {c["source_checkpoint_sha256"] for c in cells} == {"A"}


def test_report_distinguishes_a_late_checkpoint_from_a_real_improvement(tmp_path):
    episodes, training = [], []
    for domain, groups in (("real",["zero_action","zero_action_mj"]), ("feedback_startup",["G11","G12"]),
                           ("simulation_03",["weak","middle","strong"])):
        folder = tmp_path / "evaluation" / domain / "bayes"
        folder.mkdir(parents=True)
        (folder / "timing.json").write_text('{"readouts": 300, "seconds": 10}')
        for g in groups:
            for w in scoring.WINDOWS:
                for m,p,s in [(m,p,s) for m in MODELS for p in "ABC" for s in TRAIN_SEEDS]+[(BAYES,"Bayes",0)]:
                    episodes.append(dict(model=m, protocol=p, seed=s, group=g, window=w, domain=domain,
                                         id=1, goal_m=.35, **dict.fromkeys(METRICS,.10)))
    for m in MODELS:
        for s in TRAIN_SEEDS:
            for p in "ABC":
                best = 101 if (p,m,s)==("C","gru_fmpe",2027) else 2
                training.append(dict(model=m,seed=s,protocol=p,best_epoch=best,epochs=best+10,
                                     training_validation_seconds=50, max_common_crps_difference_cm=0,
                                     validation_mae_cm=10.))
    data = SimpleNamespace(rows=pd.DataFrame({"group":["G11","G12"], "env_id":[1,1], "base_id":["x","y"]}))
    episodes = pd.DataFrame(episodes)
    seed, summary = summaries(episodes)
    text = render(tmp_path, pd.DataFrame(training), summary, seed, paired_contrasts(episodes,data,20), MODELS[0])
    assert "1 次" in text and "实物 C − B 为 +0.00 cm" in text and "本批试验尚不能判定改善" in text
