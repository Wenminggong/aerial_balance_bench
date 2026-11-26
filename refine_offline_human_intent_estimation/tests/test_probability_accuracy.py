from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad

from refine_offline_human_intent_estimation.methods.bayesian.conditional import PosteriorSpec, SufficientStatistics
from refine_offline_human_intent_estimation.methods.bayesian.continuous import ContinuousPosterior
from refine_offline_human_intent_estimation.methods.bayesian.discrete import DiscretePosterior
from refine_offline_human_intent_estimation.methods.bayesian.model import statistics_series, calibrate_noise
from refine_offline_human_intent_estimation.methods.bayesian.point_estimates import maximize_log_density
from refine_offline_human_intent_estimation.data.datasets import load
from refine_offline_human_intent_estimation.registry import bayes_spec
from refine_offline_human_intent_estimation.config import load_config
from refine_offline_human_intent_estimation.evaluation.selection import candidate_score
from refine_offline_human_intent_estimation.evaluation.replay import replay


@pytest.mark.parametrize('goal,sigma',[(.234567,1e-5),(-.1,.002),(.8,.002)])
def test_narrow_and_boundary_posteriors_against_independent_quadrature(goal,sigma):
    rng=np.random.default_rng(912)
    x=.054*np.column_stack((rng.uniform(-.3,.3,150),rng.normal(0,.2,150),np.ones(150)))
    y=x@np.array([.6,-.2,.6*(.35-goal)])+rng.normal(0,sigma,150)
    s=SufficientStatistics()
    for a,b in zip(x,y): s.update(a,b)
    post=ContinuousPosterior(s,PosteriorSpec(sigma))
    q=post.quantiles()
    points=np.unique(np.r_[np.linspace(0,.7,31),q,post.nodes.ravel()])
    density=lambda z:float(post.density(np.array([z]))[0])
    mass=quad(density,0,.7,points=points[1:-1],epsabs=1e-9,epsrel=1e-9,limit=max(1024,len(points)+32))[0]
    assert mass==pytest.approx(1,abs=1e-6)
    median=q[3]
    cdf=quad(density,0,median,points=points[(points>0)&(points<median)],epsabs=1e-9,
             epsrel=1e-9,limit=max(1024,len(points)+32))[0]
    assert cdf==pytest.approx(.5,abs=1e-6)
    assert np.linalg.eigvalsh(post.covariance).min()>-1e-8
    for step in (.05,.025):
        d=DiscretePosterior(s,PosteriorSpec(sigma),step)
        assert np.isfinite(d.probability).all() and d.probability.sum()==pytest.approx(1)
        assert np.linalg.eigvalsh(d.covariance).min()>-1e-8


def test_continuous_mode_resolves_multiple_peaks_and_flat_prior():
    from scipy.special import logsumexp
    def density(g):
        return logsumexp(np.array([np.log(.1/.002)-.5*((g-.113)/.002)**2,
                                  np.log(.9/.06)-.5*((g-.53)/.06)**2]),axis=0)
    assert maximize_log_density(density,0,.7).goal==pytest.approx(.113,abs=1e-7)
    assert maximize_log_density(lambda g:np.zeros_like(g),0,.7).goal==.35


def test_training_noise_migration_and_full_mae_candidate_scoring():
    from offline_human_intent_estimation.bayesian_intent.selection import calibrate_noise as old_noise
    cfg=load_config('real'); data,_,_,_=load(cfg,True)
    for seconds in (0.,.3):
        old,_=old_noise(data,{**cfg,'response_seconds':seconds})
        new=calibrate_noise(data,seconds,cfg['noise_floor'])
        assert new==pytest.approx(old,abs=1e-14)
    e=data['zero_action'][0]
    for method in ('bayes_continuous','bayes_discrete_5cm','bayes_discrete_2p5cm'):
        spec=bayes_spec(method,'response',cfg,.02)
        result=candidate_score(('zero_action',e.env_id,statistics_series(e.values,e.dt,.3),e.goal,spec,0))
        direct=replay([e],method,spec)['estimate'][:,0]
        assert result[-1]==pytest.approx(np.abs(direct-e.goal).mean(),abs=1e-9)
