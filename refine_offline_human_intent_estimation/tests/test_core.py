from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import numpy as np
import pytest

from refine_offline_human_intent_estimation.config import load_config, ROOT
from refine_offline_human_intent_estimation.data import Episode, ObservableStep, make_batch
from refine_offline_human_intent_estimation.data.datasets import load, subset, inner_folds
from refine_offline_human_intent_estimation.registry import bayes_spec, create, ablation
from refine_offline_human_intent_estimation.methods.rls import RidgeRLS, Features
from refine_offline_human_intent_estimation.methods.base import RawEstimate
from refine_offline_human_intent_estimation.methods.position import RollingMean
from refine_offline_human_intent_estimation.methods.stabilization import OutputGuard, GuardConfig
from refine_offline_human_intent_estimation.methods.bayesian.conditional import SufficientStatistics, PosteriorSpec
from refine_offline_human_intent_estimation.methods.bayesian.continuous import ContinuousPosterior
from refine_offline_human_intent_estimation.methods.bayesian.discrete import DiscretePosterior
from refine_offline_human_intent_estimation.methods.bayesian.model import statistics_series, fit_gains, response_decay
from refine_offline_human_intent_estimation.evaluation.replay import replay, fit_scales
from refine_offline_human_intent_estimation.evaluation.selection import raw_series, guarded_scores
from refine_offline_human_intent_estimation.evaluation.metrics import trial_metrics, summaries, draws


def episodes(n=3, length=90):
    rng=np.random.default_rng(44)
    result=[]
    for i in range(n):
        v=rng.normal(size=(length,5))*[.1,.2,.03,.1,.03]
        v[:,[0,3]]+=.35
        result.append(Episode(i,0,v,.27+i*.03,1/60,'timeout'))
    return result


def rls_spec(es, method):
    return {'alpha':1.,'increment_seconds':.1,'fallback_seconds':.25,
            'output_guard':load_config('real')['output_guard'],**fit_scales({'a':es},method)}


def test_rls_matches_batch_and_partial_reset():
    rng=np.random.default_rng(8); x=rng.normal(size=(50,3,5)); y=rng.normal(size=(50,3))
    r=RidgeRLS(3,5,.01)
    for a,b in zip(x,y): r.update(a,b,np.ones(3,bool))
    for i in range(3):
        np.testing.assert_allclose(r.beta[i],np.linalg.solve(x[:,i].T@x[:,i]+.01*np.eye(5),x[:,i].T@y[:,i]),atol=1e-10)
    before=r.beta.copy(); r.reset([1]); np.testing.assert_array_equal(r.beta[[0,2]],before[[0,2]])
    assert not r.beta[1].any()


def test_paused_position_history_and_partial_reset():
    r=RollingMean(3,2)
    for x in (1,2,3): r.update(np.array([x,x]),np.ones(2,bool))
    for _ in range(8): r.update(np.array([99,4]),np.array([False,True]))
    out=r.update(np.array([4,4]),np.ones(2,bool))
    assert out[0]==3
    r.reset([0]); assert r.update(np.array([9,4]),np.ones(2,bool))[0]==9


@pytest.mark.parametrize('method',['static_rls','increment_rls'])
def test_cached_guard_search_matches_direct_replay(method):
    es=episodes(); spec=rls_spec(es,method)
    guards=[{**spec['output_guard'],'smoothing_seconds':t,'max_rate':r} for t,r in ((.1,.1),(.4,.4))]
    scores=np.array(guarded_scores(raw_series(es,method,spec),guards))
    for i,guard in enumerate(guards):
        direct=replay(es,method,{**spec,'output_guard':guard})['estimate']
        expected=[np.abs(direct[:,j]-e.goal).mean() for j,e in enumerate(es)]
        np.testing.assert_allclose(scores[:,i],expected,atol=1e-15)


def test_guard_strict_hold_rate_reset():
    g=OutputGuard(1,.02,[0,.7],GuardConfig(warmup_seconds=0,confirmation_seconds=.02,max_rate=.2))
    previous=None
    for k in range(30):
        raw=RawEstimate(np.array([.6 if k<10 else -1.]),np.zeros(1,np.uint8),denominator=np.array([.2]))
        out=g.update(raw,np.array([.3]),np.ones(1,bool))
        if previous is not None:
            assert abs(out['estimate'][0]-previous)<=.004+1e-14
        if k>=10:
            assert out['holding'][0] and out['estimate'][0]==previous
        previous=out['estimate'][0]
    g.reset([0]); assert not g.initialized.any()


@pytest.mark.parametrize('spacing,count',[(.05,15),(.025,29)])
def test_discrete_prior_crps_and_boundary(spacing,count):
    p=DiscretePosterior(SufficientStatistics(),PosteriorSpec(.02),spacing)
    assert len(p.goals)==count and p.goals[0]==0 and p.goals[-1]==.7
    np.testing.assert_allclose(p.probability,np.ones(count)/count,atol=1e-15)
    assert p.quantiles(np.array([.5]))[0]==pytest.approx(.35)
    for truth in (0,.263,.7):
        independent=p.probability@abs(p.goals-truth)-.5*np.sum(p.probability[:,None]*p.probability[None,:]*abs(p.goals[:,None]-p.goals[None,:]))
        assert p.crps(truth)==pytest.approx(independent,abs=1e-14)
    assert p.cdf(-.1)==0 and p.cdf(.8)==1


def test_discrete_converges_to_continuous_and_gain_integral():
    rng=np.random.default_rng(91); stats=SufficientStatistics()
    for x in rng.normal(size=(30,3))*.08:
        stats.update(x,float(x@np.array([.4,-.2,.04])))
    spec=PosteriorSpec(.02)
    c=ContinuousPosterior(stats,spec)
    d=DiscretePosterior(stats,spec,.0005)
    np.testing.assert_allclose(d.quantiles(),c.quantiles(),atol=.001)
    np.testing.assert_allclose(d.mean,c.mean,atol=.001)
    q=c.density(d.goals); q/=q.sum()
    np.testing.assert_allclose(q,d.probability,rtol=1e-12,atol=1e-14)


@pytest.mark.parametrize('method',['bayes_continuous','bayes_discrete_5cm','bayes_discrete_2p5cm'])
@pytest.mark.parametrize('variant',['instantaneous','response'])
def test_bayesian_statistics_future_and_label_isolation(method,variant):
    e=episodes(1,20)[0]; cfg=load_config('real'); spec=bayes_spec(method,variant,cfg,.02)
    a=replay([e],method,spec)
    expected=statistics_series(e.values,e.dt,spec['response_seconds'])
    np.testing.assert_allclose(a['statistics'][:,0],expected,atol=1e-13)
    assert a['estimate'][0,0]==pytest.approx(.35)
    b=replay([replace(e,goal=.6)],method,spec)
    np.testing.assert_array_equal(a['estimate'],b['estimate'])
    values=e.values.copy(); values[10:]+=1
    c=replay([replace(e,values=values)],method,spec)
    np.testing.assert_array_equal(a['estimate'][:10],c['estimate'][:10])
    est=create(method,2,e.dt,spec); obs=make_batch([e,e]).step(0)
    est.update(obs); est.update(obs); before=est.stats[1].pack().copy(); est.reset([0])
    np.testing.assert_array_equal(est.stats[1].pack(),before)
    inactive=replace(obs,active=np.zeros(2,bool)); est.update(inactive)
    np.testing.assert_array_equal(est.stats[1].pack(),before)


def test_noise_gain_fit_and_zero_response():
    rng=np.random.default_rng(1); x=rng.normal(size=(60,2)); y=x@np.array([.3,-.2])
    np.testing.assert_allclose(fit_gains(x,y),[.3,-.2],atol=1e-12)
    from scipy.optimize import lsq_linear
    y=x@np.array([-.3,.2])
    np.testing.assert_allclose(fit_gains(x,y),lsq_linear(x,y,bounds=([0,-np.inf],[np.inf,np.inf])).x,atol=1e-9)
    assert response_decay(.02,0)==0


def test_continuous_legacy_posterior_regression():
    from offline_human_intent_estimation.bayesian_intent.posterior import ContinuousPosterior as Old
    e=episodes(1,80)[0]
    for seconds in (0.,.3):
        series=statistics_series(e.values,e.dt,seconds)
        for packed in series[::13]:
            stats=SufficientStatistics.unpack(packed); spec=PosteriorSpec(.02)
            new=ContinuousPosterior(stats,spec); old=Old(stats,spec)
            np.testing.assert_array_equal(new.quantiles(),old.quantiles())
            np.testing.assert_array_equal(new.mean,old.mean)
            np.testing.assert_array_equal(new.covariance,old.covariance)


def test_outer_heldout_data_cannot_change_selection():
    from refine_offline_human_intent_estimation.evaluation.selection import select_positions_rls
    data={'zero_action':episodes(6,40)}
    fold={'groups':{'zero_action':{'train':[0,1,2,3],'test':[4,5]}}}
    # Two observations per goal are required by the inner stratification.
    for i in range(4): data['zero_action'][i].goal=.3
    cfg=load_config('real'); cfg.update(window_seconds=[.1,.25],ridge_alphas=[1.],
                                       smoothing_seconds=[.1],max_rates=[.2])
    a=select_positions_rls(subset(data,fold,'train'),cfg,['static_rls'])
    for e in data['zero_action'][4:]: e.values[:]=999; e.goal=.69
    b=select_positions_rls(subset(data,fold,'train'),cfg,['static_rls'])
    assert a==b


def test_increment_history_pauses_without_padding_updates():
    e=episodes(1,50)[0]
    normal=Features('increment_rls',1,e.dt,.35,.1)
    paused=Features('increment_rls',1,e.dt,.35,.1)
    batch=make_batch([e])
    for k in range(50):
        sample=batch.step(k)
        if k==20:
            for _ in range(12): paused.update(replace(sample,active=np.array([False])))
        a=normal.update(sample); b=paused.update(sample)
        for x,y in zip(a,b): np.testing.assert_array_equal(x,y)


def test_window_metrics_actual_tail_short_and_episode_weights():
    def data(times,error,eid):
        return {'sample_time_s':np.array(times),'estimate':np.array(error),'goal':np.array(0.),
                'method':np.array('current_position'),'variant':np.array('full'),
                'env_id':np.array(eid),'episode_id':np.array(0),'fold':np.array(0)}
    a=trial_metrics(data(np.arange(1,31),np.arange(1,31)/100,0),'zero_action')
    assert a[0]['mae_m']==pytest.approx(.03)
    assert a[1]['mae_m']==pytest.approx(.28)
    b=trial_metrics(data([1,2],[.1,.1],1),'zero_action')
    assert np.isnan(b[0]['mae_m']) and np.isnan(b[1]['mae_m'])
    cfg=load_config('real'); cfg['datasets']={'zero_action':'x'}
    rows,_=summaries(a+b,cfg)
    r=next(r for r in rows if r['group']=='zero_action' and r['window']=='full' and r['metric']=='mae_m')
    assert r['mean']==pytest.approx((.155+.1)/2)
    sim=load_config('simulation_02')
    np.testing.assert_array_equal(draws([0,1,2],sim,'weak'),draws([0,1,2],sim,'strong'))


@pytest.mark.parametrize('method',['current_position','window_average','static_rls','increment_rls'])
def test_historical_estimator_regression(method):
    # Legacy code is a test oracle only; the installed package never imports it.
    from offline_human_intent_estimation.engine import replay as old_replay
    es=episodes(); cfg=load_config('real'); old_name={'current_position':'current','window_average':'window'}.get(method,method)
    spec={} if method=='current_position' else {'seconds':.25} if method=='window_average' else rls_spec(es,method)
    old_cfg={'position_reference':.35,'denominator_tolerance':1e-6,'goal_bounds':[0,.7],'checkpoints_seconds':[]}
    old_specs={'window':{'seconds':.25},old_name:spec}
    old=old_replay(make_batch(es),old_cfg,old_specs,names=(old_name,),diagnostics=False)
    new=replay(es,method,spec)
    np.testing.assert_array_equal(new['estimate'],old['estimate'][:,:,0])
    np.testing.assert_array_equal(new['raw'],old['raw'][:,:,0])


def test_real_historical_split_and_inner_separation():
    cfg=load_config('real'); data,audit,times,folds=load(cfg,True)
    for fold in folds:
        train=subset(data,fold,'train')
        for g in data:
            assert not set(fold['groups'][g]['train']) & set(fold['groups'][g]['test'])
        assert len(inner_folds(train,cfg))==2


def test_runtime_does_not_import_legacy_or_diagnostic_packages():
    import ast
    for path in ROOT.rglob('*.py'):
        if 'tests' in path.parts: continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node,ast.ImportFrom):
                assert not any(x in (node.module or '') for x in ('offline_human_intent_estimation','time_calibration','behavior_validation'))
