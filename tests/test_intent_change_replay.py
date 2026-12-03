from itertools import product

import numpy as np
import pytest
from scipy.stats import norm

from online_human_intent_control.intent_change_replay.estimators import (
    CDF_GRID, PROBS, Original, Window, Changepoint)
from online_human_intent_control.intent_change_replay.inference import replay
from online_human_intent_control.intent_change_replay.scoring import (
    crps, event_index, false_drops, first_confirmation, score_episode)

DT = 1/60
SPEC = dict(response_seconds=.3, representation="continuous",
            posterior=dict(sigma=.01647565040125921,prior_kp_scale=.3,prior_kv_scale=1.))
SETTINGS = dict(dt=DT,spec=SPEC,weighting=dict(mode="raw",alpha_min=.3,c_full=.6))
SENSORS = np.random.default_rng(19).uniform([.15,-.1,-.04],[.55,.1,.04],(50,3))


def test_window_matches_full_and_direct_local_likelihood():
    a,b = Original(DT,SPEC), Window(DT,SPEC,1.)
    local = Window(DT,SPEC,5*DT)
    for k,row in enumerate(SENSORS[:14]):
        full, wide, short = a.update(*row), b.update(*row), local.update(*row)
        np.testing.assert_allclose(full.quantiles,wide.quantiles,atol=1e-7)
        ref = Original(DT,SPEC)
        for s in SENSORS[max(0,k-5):k+1]:
            r = ref.update(*s)
        np.testing.assert_allclose(short.quantiles,r.quantiles,atol=1e-7)
        np.testing.assert_allclose(short.variance,r.variance,atol=1e-9)
        np.testing.assert_allclose(full.cdf,[a.filter.posteriors[0].cdf(x) for x in CDF_GRID],atol=1e-10)
        for truth in (.11,.35,.68):
            assert crps(full.cdf[None,:],np.array([truth]))[0] == pytest.approx(
                a.filter.posteriors[0].crps(truth),abs=.00008)


@pytest.mark.parametrize("hazard",[0.,.18,1.])
def test_exact_change_histories_share_gains(hazard):
    f = Changepoint(DT,SPEC,30,(9,4),hazard=hazard)
    f.update(*SENSORS[0])
    likelihoods = []
    for k,(p,v,h) in enumerate(SENSORS[1:4],1):
        mu = f.rho*SENSORS[k-1,2]+(1-f.rho)*(f.kp[:,None]*(p-f.goals)+f.kv[:,None]*v)
        likelihoods.append(norm.pdf(h,mu,f.sigma))
        result = f.update(p,v,h)
        combined = np.zeros_like(f.mass)
        changed = 0.
        for switches in product((0,1),repeat=k):
            part = np.outer(f.prior_gain,f.prior_g)
            for change,l in zip(switches,likelihoods):
                if change:
                    part = part.sum(1)[:,None]*f.prior_g[None,:]*hazard
                else:
                    part = part*(1-hazard)
                part *= l
            combined += part
            if switches[-1]:
                changed += part.sum()
        np.testing.assert_allclose(f.mass/f.normalizer,combined/combined.sum(),atol=1e-13)
        assert result.branches[2] == pytest.approx(changed/combined.sum())
        assert -1e-14 <= result.branches[3] <= result.variance+1e-14
    if hazard == 1:
        assert np.max(abs(f.gain_mass/f.normalizer-f.prior_gain)) > 1e-4


@pytest.mark.parametrize("estimator",[lambda: Original(DT,SPEC),lambda: Window(DT,SPEC,.2),
                                       lambda: Changepoint(DT,SPEC,30,(65,12))])
def test_reset_prefix_and_hidden_truth_independence(estimator):
    model = estimator()
    base = replay(SENSORS,model,SETTINGS)
    model.reset()
    other = SENSORS.copy()
    other[25:] *= -1
    different = replay(other,model,SETTINGS)
    prefix = replay(SENSORS[:25],estimator(),SETTINGS)
    for key in base:
        np.testing.assert_array_equal(base[key][:25],different[key][:25])
        np.testing.assert_array_equal(base[key][:25],prefix[key])
    assert base["trace"][0,5] == 1 and base["trace"][1,5] == .3
    # Truth is first supplied to the separate scorer, including non-protocol jump times.
    backup = base["trace"].copy()
    for cut in (None,15,30):
        truth = np.full(len(SENSORS),.25)
        if cut is not None:
            truth[cut:] = .45
        assert event_index(truth) == cut
    np.testing.assert_array_equal(base["trace"],backup)


def test_repeated_goal_changes_do_not_restart_filters():
    # A continuous observed response to multiple changes at unrelated indices.
    goals = np.repeat([.21,.46,.28,.49],[17,11,26,14])
    h = 0.
    f = Changepoint(DT,SPEC,10,(65,12))
    for goal in goals:
        h = f.rho*h+(1-f.rho)*.3*(.35-goal)
        s = f.update(.35,0.,h)
        assert np.isfinite(s.variance) and np.all(np.diff(s.cdf)>=0)
    with pytest.raises(ValueError):  # Single-event evaluation protocol only.
        event_index(goals)


def test_alarm_latching_dwell_and_crps():
    weight = np.r_[np.ones(120)*.8,np.ones(120)*.6,np.ones(120)*.8,np.ones(120)*.55]
    np.testing.assert_allclose(false_drops(weight,DT),[125/60,365/60])
    assert first_confirmation(np.array([True,False,True,True]),2) == 3
    trace = np.tile([.035,.35,.665,.7**2/12,.3,.3],(120,1))
    truth = np.r_[np.full(60,.21),np.full(60,.35)]
    cdf = np.tile(CDF_GRID/.7,(120,1))
    e,_,_ = score_episode(trace,cdf,truth,DT)
    assert e["weight_eligible"] == 0 and e["weight_by1s"] == 0 and np.isnan(e["weight_delay_s"])
    assert e["recovered"] == 1 and e["recovery_s"] == 1.
    np.testing.assert_allclose(crps(cdf,truth), .7*((truth/.7)**2-truth/.7+1/3),atol=1e-10)


def test_blind_shard_never_reads_labels(tmp_path):
    from online_human_intent_control.intent_change_replay.inference import run_episode, shard_path
    shots = []
    for case,hidden in (("fixed__weak",.2),("switch__strong",.48)):
        folder = tmp_path/"inputs"/case
        folder.mkdir(parents=True)
        np.save(folder/"measurements.npy", SENSORS[None,:,:])
        # Hidden labels, audit fields, path, and human profile all differ.
        np.save(folder/"truth.npy",np.full((1,50),hidden))
        np.save(folder/"baseline_audit.npy",np.full((1,50,4),np.nan))
        run_episode((tmp_path,"evaluate",case,0,[("changepoint",10)],SETTINGS,(65,12)))
        with np.load(shard_path(tmp_path,"evaluate",case,0,"changepoint",10)) as z:
            shots.append({k:z[k] for k in z.files})
    for key in shots[0]:
        np.testing.assert_array_equal(shots[0][key],shots[1][key])


def test_bootstrap_uses_within_episode_differences():
    import pandas as pd
    from online_human_intent_control.intent_change_replay.report import paired_contrasts, METHODS, GROUPS
    windows,episodes = [],[]
    for group in GROUPS:
        for j,method in enumerate(METHODS):
            for env in range(5):
                key = dict(task="fixed", group=group, method=method, env_id=env)
                metric = 5*env+j
                windows.append(dict(**key,window="entire", **{n:metric for n in
                    ("mae_cm","crps_cm","posterior_sd_cm","width90_cm","coverage90","weight","target_weight")}))
                episodes.append(dict(**key,**{n:metric for n in
                    ("weight_steady_ever","weight_steady_per_minute","weight_startup_ever","target_steady_ever","target_startup_ever")}))
    pairs = paired_contrasts(pd.DataFrame(episodes),pd.DataFrame(windows),dict(bootstrap_seed=1,bootstrap_draws=100))
    assert np.all(pairs.ci_low == pairs.ci_high)
    assert ((pairs[pairs.group=="equal_groups"].paired_ids==5)&
            (pairs[pairs.group=="equal_groups"].paired_trajectories==15)).all()


def test_selection_uses_fixed_guardrails_and_longer_tie_break(tmp_path,monkeypatch):
    import pandas as pd
    from online_human_intent_control.intent_change_replay import scoring
    from online_human_intent_control.intent_change_replay.io import read,save
    methods = [("original",None),("window",1),("window",5),("changepoint",10),("changepoint",30)]
    windows,episodes = [],[]
    for method,param in methods:
        key = scoring.method_key(method,param)
        fixed, early = {"original":(1.,12.),"window_1":(3.,4.),"window_5":(2.,6.),
                        "changepoint_10":(1.1,7.),"changepoint_30":(1.2,7.)}[key]
        for group in ("weak","middle","strong"):
            episodes.append(dict(task="fixed",group=group,candidate=key,weight_steady_ever=0))
            for task,window,mae in (("fixed","entire",fixed),("switch","post5",early)):
                windows.append(dict(task=task,group=group,window=window,mae_cm=mae,candidate=key))
    monkeypatch.setattr(scoring,"collect",lambda *args: (pd.DataFrame(episodes),pd.DataFrame(windows),None))
    manifest = {"protocol":{"steady_mae_allowance_cm":.5,"false_alarm_allowance":.05}}
    save(tmp_path/"protocol/sources.yaml",manifest)
    save(tmp_path/"validation/grid.yaml",{"selected":[129,24]})
    scoring.select_parameters(tmp_path,manifest,methods,[129,24])
    selected = read(tmp_path/"protocol/selection.yaml")
    assert selected["methods"] == {"original":None,"window":5,"changepoint":30}
    assert selected["constraints_met"] == {"window":False,"changepoint":True}
