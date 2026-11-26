from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import minimize
from scipy.special import ndtr
from scipy.stats import multivariate_normal, norm, truncnorm

from refine_offline_human_intent_estimation.methods.bayesian.continuous import ContinuousPosterior
from refine_offline_human_intent_estimation.methods.bayesian.conditional import PosteriorSpec, SufficientStatistics, truncated_standard


def statistics(seed=4, n=50, sigma=.01, goal=.27, kp=.4, kv=-.2):
    rng = np.random.default_rng(seed)
    x = .05404*np.column_stack((rng.uniform(-.3, .3, n), rng.normal(0, .2, n), np.ones(n)))
    beta = np.array([kp, kv, kp*(.35-goal)])
    y = x@beta+rng.normal(0, sigma, n)
    stats = SufficientStatistics()
    for row, value in zip(x, y):
        stats.update(row, value)
    return stats, x, y


def test_prior_normalizes_and_preserves_half_normal_gain_uncertainty():
    spec = PosteriorSpec(.01)
    post = ContinuousPosterior(SufficientStatistics(), spec)
    np.testing.assert_allclose(post.density(np.linspace(0, .7, 101)), 1/.7, atol=1e-12)
    np.testing.assert_allclose(post.quantiles(), .7*np.array([.025, .05, .25, .5, .75, .95, .975]), atol=1e-10)
    np.testing.assert_allclose(post.mean, [.35, .3*np.sqrt(2/np.pi), 0.], atol=1e-12)
    np.testing.assert_allclose(np.diag(post.covariance), [.7**2/12, .3**2*(1-2/np.pi), 1.], atol=1e-12)
    assert post.log_evidence == pytest.approx(0, abs=1e-12)
    for goal in (-.1, 0., .25, .35, .7, .8):
        exact = quad(lambda t: (np.clip(t/.7, 0, 1)-(t >= goal))**2, min(0, goal), max(.7, goal), points=[goal])[0]
        assert post.crps(goal) == pytest.approx(exact, abs=1e-10)


def test_conditional_and_marginal_evidence_match_direct_gaussian_integration():
    stats, x, y = statistics(n=12)
    spec = PosteriorSpec(.01)
    post = ContinuousPosterior(stats, spec)
    for goal in (.05, .3, .65):
        X = x[:, :2].copy()
        X[:, 0] += (.35-goal)*x[:, 2]
        S = np.diag([.3**2, 1.])
        V = np.linalg.inv(np.linalg.inv(S)+X.T@X/spec.sigma**2)
        m = V@X.T@y/spec.sigma**2
        z = m[0]/np.sqrt(V[0, 0])
        log_evidence = multivariate_normal.logpdf(y, cov=spec.sigma**2*np.eye(len(y))+X@S@X.T)+np.log(2*ndtr(z))
        assert post._conditional(np.array([goal]))[0][0]+post.common_log_evidence == pytest.approx(log_evidence, abs=1e-9)
        mean, cov = post.conditional(np.array([goal]))
        ep, vp = truncnorm.stats(-z, np.inf, loc=m[0], scale=np.sqrt(V[0, 0]), moments='mv')
        assert mean[0, 0] == pytest.approx(ep, abs=1e-10)
        assert cov[0, 0, 0] == pytest.approx(vp, abs=1e-10)
        # Independent integration of the original likelihood times both gain priors:
        # integrate kv analytically at each kp, then scipy quad over kp.
        cv = spec.sigma**2*np.eye(len(y))+np.outer(X[:, 1], X[:, 1])*spec.prior_kv_scale**2
        scale_log = log_evidence
        integral = quad(lambda kp: np.exp(multivariate_normal.logpdf(y-X[:, 0]*kp, cov=cv)
            +norm.logpdf(kp, scale=.3)+np.log(2)-scale_log), 0, np.inf, epsabs=1e-10)[0]
        assert integral == pytest.approx(1, abs=2e-8)


def test_continuous_cdf_quantiles_crps_and_moments_against_scipy_quad():
    stats, _, _ = statistics(n=200)
    post = ContinuousPosterior(stats, PosteriorSpec(.01))
    integral = quad(lambda g: float(post.density(np.array([g]))[0]), 0, .7, epsabs=1e-11)[0]
    assert integral == pytest.approx(1., abs=2e-9)
    for p, goal in zip([.025, .05, .25, .5, .75, .95, .975], post.quantiles()):
        actual = quad(lambda g: float(post.density(np.array([g]))[0]), 0, goal, epsabs=1e-11)[0]
        assert actual == pytest.approx(p, abs=2e-8)
    for goal in (.25, .35, .45):
        actual = quad(lambda g: (post.cdf(g)-(g >= goal))**2, 0, .7, points=[goal], epsabs=1e-11)[0]
        assert post.crps(goal) == pytest.approx(actual, abs=2e-9)
    assert np.linalg.eigvalsh(post.covariance).min() >= -1e-12
    packed = SufficientStatistics.unpack(stats.pack())
    again = ContinuousPosterior(packed, post.spec)
    np.testing.assert_array_equal(again.quantiles(), post.quantiles())




def test_tail_moments_low_excitation_boundaries_and_narrow_peak():
    z = np.array([-100., -30., -20., -8., 0., 10.])
    _, mean, variance = truncated_standard(z)
    assert (mean > 0).all() and (variance > 0).all()
    for i in (2,3,4,5):
        a,b = truncnorm.stats(-z[i],np.inf,loc=z[i],moments='mv')
        np.testing.assert_allclose([mean[i],variance[i]],[a,b],atol=2e-9)
    for goal in (0., .36789, .7):
        stats, _, _ = statistics(n=300, sigma=1e-5, goal=goal, kp=.8)
        spec = PosteriorSpec(1e-5)
        post = ContinuousPosterior(stats, spec)
        tight = ContinuousPosterior(stats, replace(spec, relative_tolerance=1e-10, absolute_tolerance=1e-12))
        np.testing.assert_allclose(post.quantiles(), tight.quantiles(), atol=1e-5)
        assert abs(post.quantiles()[3]-goal) < .001
    stats = SufficientStatistics()
    stats.update(np.zeros(3), 0.)
    post = ContinuousPosterior(stats, PosteriorSpec(.01))
    np.testing.assert_allclose(post.quantiles(), .7*np.array([.025,.05,.25,.5,.75,.95,.975]), atol=1e-9)
    # At fixed kp=0, the joint likelihood (and uniform g prior) is independent of g.
    stats, _, _ = statistics(n=100)
    post = ContinuousPosterior(stats, PosteriorSpec(.01))
    values = post.joint_logpdf(np.array([[.1,0,.2],[.6,0,.2]]))
    assert values[0] == values[1]


def test_joint_density_conditional_factorization_and_positive_support():
    stats, _, _ = statistics()
    post = ContinuousPosterior(stats, PosteriorSpec(.01))
    g, kp, kv = .3, .1, -.2
    _, mp, mv, vpp, vpv, vvv = post._conditional(np.array([g]))
    expected = (np.log(post.density(np.array([g]))[0])
        +multivariate_normal.logpdf([kp,kv],mean=[mp[0],mv[0]],cov=[[vpp[0],vpv[0]],[vpv[0],vvv[0]]])
        -np.log(ndtr(mp[0]/np.sqrt(vpp[0]))))
    assert float(post.joint_logpdf(np.array([g,kp,kv]))) == pytest.approx(expected, abs=1e-10)
    assert np.isneginf(post.joint_logpdf(np.array([.3,-.1,.2])))
