"""Three streaming filters. Only causal p, v, h measurements enter update()."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.special import ndtri

from refine_offline_human_intent_estimation.data import ObservableStep
from refine_offline_human_intent_estimation.methods.bayesian.conditional import SufficientStatistics
from refine_offline_human_intent_estimation.methods.bayesian.model import response_decay
from refine_offline_human_intent_estimation.methods.estimators import BayesianEstimator, posterior

CDF_GRID = np.linspace(0., .7, 129)
PROBS = np.array([.05, .5, .95])


@dataclass
class Summary:
    quantiles: np.ndarray
    variance: float
    cdf: np.ndarray
    # Stay and jump one-step log predictive densities, posterior jump mass,
    # and jump/stay between-branch contribution to goal variance.
    branches: tuple | None = None


@njit(cache=True)
def _cdf_series(panels, coefficients, points):
    values = np.empty(len(points))
    i = 0
    for j, goal in enumerate(points):
        while i < len(panels)-1 and goal > panels[i, 1]:
            i += 1
        a, b = panels[i]
        x = 2*(goal-a)/(b-a)-1
        c = coefficients[i]
        # Clenshaw recurrence for the existing continuous posterior's Legendre CDF.
        newer = older = 0.
        for k in range(len(c)-1, -1, -1):
            val = c[k] + (2*k+1)/(k+1)*x*newer - (k+1)/(k+2)*older
            older, newer = newer, val
        values[j] = min(1., max(0., newer))
    values[0], values[-1] = 0., 1.
    return values


def continuous_summary(post, quantiles):
    return Summary(quantiles, post.covariance[0, 0],
                   _cdf_series(post.panels, post.cdf_coefficients, CDF_GRID))


class Original:
    def __init__(self, dt, spec):
        self.filter = BayesianEstimator(1, dt, spec)
        self.active = np.ones(1, bool)
        self.unused = np.zeros(1)

    def reset(self):
        self.filter.reset()

    def update(self, p, v, h):
        sample = ObservableStep(np.array([p]), np.array([v]), self.unused, self.unused,
                                np.array([h]), self.active)
        self.filter.update(sample)
        return continuous_summary(self.filter.posteriors[0], self.filter.quantiles[0, [1, 3, 5]])


class Window:
    def __init__(self, dt, spec, seconds):
        self.spec = spec
        self.capacity = round(seconds / dt)
        if self.capacity < 1:
            raise ValueError("Window must contain at least one observation")
        self.rho = response_decay(dt, spec["response_seconds"])
        self.reset()

    def reset(self):
        self.rows = deque()
        self.stats = SufficientStatistics()
        self.previous = None
        self.post = posterior(self.stats, self.spec)
        self.q = self.post.quantiles(PROBS)

    def update(self, p, v, h):
        if self.previous is not None:
            x = (1-self.rho)*np.array([p-.35, v, 1.])
            y = h-self.rho*self.previous
            if len(self.rows) == self.capacity:
                old_x, old_y = self.rows.popleft()
                self.stats.gram -= np.outer(old_x, old_x)
                self.stats.rhs -= old_x*old_y
                self.stats.square -= old_y**2
                self.stats.count -= 1
            self.rows.append((x, y))
            self.stats.update(x, y)
            self.post = posterior(self.stats, self.spec, previous=self.q)
            self.q = self.post.quantiles(PROBS)
        self.previous = h
        return continuous_summary(self.post, self.q)


@njit(cache=True)
def _grid_update(mass, gain_mass, goals, prior_g, kp, kv, p, v, y, scale, hazard, normalizer):
    """Update joint quadrature masses in place. Re-anchor Gaussian recurrence every 32 nodes."""
    stay = np.zeros(len(goals))
    jump = np.zeros(len(goals))
    for i in range(len(kp)):
        step = scale * kp[i] * (goals[1]-goals[0])
        ratio_decay = np.exp(-step*step)
        gain = gain_mass[i]
        new_gain = 0.
        for j in range(len(goals)):
            if j % 32 == 0:
                residual = y - scale*(kp[i]*(p-goals[j])+kv[i]*v)
                likelihood = np.exp(-.5*residual*residual)
                ratio = np.exp(-step*(residual+.5*step))
            old = mass[i, j] / normalizer * likelihood
            fresh = gain / normalizer * prior_g[j] * likelihood
            stay[j] += old
            jump[j] += fresh
            updated = (1-hazard)*old + hazard*fresh
            mass[i, j] = updated
            new_gain += updated
            likelihood *= ratio
            ratio *= ratio_decay
        gain_mass[i] = new_gain
    return stay, jump


class Changepoint:
    def __init__(self, dt, spec, holding_seconds, grid, *, hazard=None):
        self.rho = response_decay(dt, spec["response_seconds"])
        params = spec["posterior"]
        self.sigma = params["sigma"]
        self.hazard = -np.expm1(-dt/holding_seconds) if hazard is None else hazard
        self.goals = np.linspace(0., .7, grid[0])
        u, w = np.polynomial.legendre.leggauss(grid[1])
        a, b = np.meshgrid(params["prior_kp_scale"]*ndtri(.5+.25*(u+1)),
                           params["prior_kv_scale"]*ndtri((u+1)/2), indexing="ij")
        self.kp, self.kv = a.ravel(), b.ravel()
        self.prior_gain = np.outer(w/2, w/2).ravel()
        self.prior_g = np.ones(len(self.goals))/(len(self.goals)-1)
        self.prior_g[[0, -1]] *= .5
        self.reset()

    def reset(self):
        self.mass = np.outer(self.prior_gain, self.prior_g)
        self.gain_mass = self.prior_gain.copy()
        self.normalizer = 1.
        self.previous = None

    def update(self, p, v, h):
        if self.previous is None:
            self.previous = h
            return Summary(.7*PROBS, .7**2/12, CDF_GRID/.7, (np.nan, np.nan, 0., 0.))
        y = (h-self.rho*self.previous)/self.sigma
        self.previous = h
        stay, fresh = _grid_update(self.mass, self.gain_mass, self.goals, self.prior_g,
                                   self.kp, self.kv, p, v, y, (1-self.rho)/self.sigma,
                                   self.hazard, self.normalizer)
        zs, zj = stay.sum(), fresh.sum()
        self.normalizer = (1-self.hazard)*zs+self.hazard*zj
        if min(zs, zj, self.normalizer) <= 0 or not np.isfinite(self.normalizer):
            raise FloatingPointError("Invalid predictive density in change filter")
        marginal = ((1-self.hazard)*stay+self.hazard*fresh)/self.normalizer
        mean = marginal @ self.goals
        variance = marginal @ ((self.goals-mean)**2)
        density = marginal/self.prior_g
        areas = (density[1:]+density[:-1])/(2*(len(density)-1))
        cdf = np.r_[0., areas.cumsum()]
        cdf[-1] = 1.
        q = self.hazard*zj/self.normalizer
        between = q*(1-q)*((stay/zs-fresh/zj) @ self.goals)**2
        constant = np.log(self.sigma*np.sqrt(2*np.pi))
        return Summary(np.interp(PROBS, cdf, self.goals), variance, np.interp(CDF_GRID,self.goals,cdf),
                       (np.log(zs)-constant, np.log(zj)-constant, q, between))
