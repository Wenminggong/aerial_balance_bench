"""Conditional truncated-Gaussian inference and continuous goal quadrature.

Quadrature nodes are integration locations, never persistent goal hypotheses.
Every posterior can be reconstructed at arbitrary parameters from 14 statistics.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.polynomial import legendre as leg
from scipy.optimize import brentq, minimize_scalar
from scipy.special import log_ndtr, roots_legendre


LOG2PI = np.log(2*np.pi)
PROBABILITIES = np.array([.025, .05, .25, .5, .75, .95, .975])
RULES = {n: roots_legendre(n) for n in (16, 32, 40)}
PROJECTION = (leg.legvander(RULES[32][0], 31).T * RULES[32][1]) * ((2*np.arange(32)+1)/2)[:, None]
LOW_AT_HIGH = leg.legvander(RULES[32][0], 15)
LOW_PROJECTION = (leg.legvander(RULES[16][0], 15).T * RULES[16][1]) * ((2*np.arange(16)+1)/2)[:, None]
CDF_AT_40 = leg.legvander(RULES[40][0], 32)


@dataclass(frozen=True)
class PosteriorSpec:
    sigma: float
    prior_kp_scale: float = .3
    prior_kv_scale: float = 1.
    lower: float = 0.
    upper: float = .7
    reference: float = .35
    relative_tolerance: float = 1e-8
    absolute_tolerance: float = 1e-10
    quantile_tolerance: float = 1e-7
    initial_panels: int = 16
    max_panels: int = 256
    weak_kp: float = .01

    def __post_init__(self):
        positive = (self.sigma, self.prior_kp_scale, self.prior_kv_scale,
                    self.relative_tolerance, self.absolute_tolerance,
                    self.quantile_tolerance, self.weak_kp)
        if not np.isfinite(positive).all() or min(positive) <= 0:
            raise ValueError("Scales and numerical tolerances must be positive and finite")
        if not np.isfinite([self.lower, self.upper, self.reference]).all() or not self.lower <= self.reference <= self.upper or self.lower >= self.upper:
            raise ValueError("Invalid physical goal bounds/reference")
        if type(self.initial_panels) is not int or type(self.max_panels) is not int or not 1 <= self.initial_panels <= self.max_panels:
            raise ValueError("Invalid quadrature budget")


class SufficientStatistics:
    def __init__(self):
        self.gram = np.zeros((3, 3), dtype=np.float64)
        self.rhs = np.zeros(3, dtype=np.float64)
        self.square = 0.
        self.count = 0

    def update(self, feature: np.ndarray, response: float):
        x = np.asarray(feature, dtype=np.float64)
        if x.shape != (3,) or not np.isfinite(x).all() or not np.isfinite(response):
            raise ValueError("Invalid observation")
        self.gram += np.outer(x, x)
        self.rhs += x*response
        self.square += response*response
        self.count += 1

    def pack(self) -> np.ndarray:
        return np.r_[self.gram.ravel(), self.rhs, self.square, self.count]

    @classmethod
    def unpack(cls, values: np.ndarray) -> SufficientStatistics:
        v = np.asarray(values, dtype=np.float64)
        if v.shape != (14,) or not np.isfinite(v).all() or v[-1] < 0 or v[-1] != int(v[-1]):
            raise ValueError("Invalid sufficient statistics")
        out = cls()
        out.gram, out.rhs, out.square, out.count = v[:9].reshape(3, 3).copy(), v[9:12].copy(), float(v[12]), int(v[13])
        return out


def truncated_standard(z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean shift, mean of N(z,1)|positive, and its variance; stable far in a tail."""
    z = np.asarray(z, dtype=np.float64)
    mills = np.exp(-.5*z*z-.5*LOG2PI-log_ndtr(z))
    mean = z+mills
    variance = 1-mills*mean
    tail = z < -20
    if tail.any():
        x = -z[tail]
        r = 1/(x*x)
        delta = (1 + r*(-2 + r*(10 + r*(-74 + r*(706 + r*(-8162 + r*110410))))))/x
        mean[tail] = delta
        mills[tail] = x+delta
        variance[tail] = r*(1+r*(-6+r*(50+r*(-518+r*(6354+r*(-89782))))))
    if np.any(variance < -1e-9) or not np.isfinite(variance).all():
        raise FloatingPointError("Invalid truncated Gaussian variance")
    return mills, mean, np.maximum(variance, 0)


class ConditionalPosterior:
    """Shared gain-marginal likelihood for continuous and discrete goals."""
    def _prepare(self):
        s, p = self.stats, self.spec
        self.A = s.gram/(p.sigma*p.sigma)
        self.b = s.rhs/(p.sigma*p.sigma)
        precision = np.array([1/p.prior_kp_scale**2, 1/p.prior_kv_scale**2])
        # Translate the likelihood around a fixed reference fit. Only the constant
        # residual SSE subtracts large numbers; goal-dependent calculations then
        # avoid cancellation of large explained sums of squares near sharp modes.
        self.center = np.linalg.lstsq(self.A+np.diag(np.r_[precision, 0.]), self.b, rcond=1e-14)[0]
        self.centered_rhs = self.b-self.A@self.center
        residual_square = s.square-2*self.center@s.rhs+self.center@s.gram@self.center
        if residual_square < -1e-10*max(s.square, 1.):
            raise FloatingPointError("Invalid centered residual sum of squares")
        self.center_precision = precision*self.center[:2]
        self.common_log_evidence = (-.5*s.count*(LOG2PI+2*np.log(p.sigma))
            -.5*max(0., residual_square)/(p.sigma*p.sigma)
            -.5*np.dot(self.center[:2], self.center_precision)
            -np.log(p.prior_kp_scale*p.prior_kv_scale))
        self.k11 = self.A[1, 1]+1/p.prior_kv_scale**2

    def _conditional(self, goals: np.ndarray, moments: bool = False):
        g = np.asarray(goals, dtype=np.float64).reshape(-1)
        self.evaluations += len(g)
        p, A, b = self.spec, self.A, self.b
        delta = p.reference-g
        k00 = A[0, 0]+2*delta*A[0, 2]+delta*delta*A[2, 2]+1/p.prior_kp_scale**2
        k01 = A[0, 1]+delta*A[2, 1]
        # Schur-complement solve of the 2x2 positive-definite precision matrix.
        schur = k00-k01*k01/self.k11
        if np.any(schur <= 0):
            raise FloatingPointError("Conditional precision lost positive definiteness")
        vpp = 1/schur
        ratio = -k01/self.k11
        vpv = vpp*ratio
        vvv = 1/self.k11+ratio*ratio*vpp
        offset = self.center[0]*delta-self.center[2]
        centered = self.centered_rhs[None, :]-offset[:, None]*A[:, 2]
        t0 = centered[:, 0]+delta*centered[:, 2]-self.center_precision[0]
        t1 = centered[:, 1]-self.center_precision[1]
        shift_p = (t0-k01*t1/self.k11)/schur
        shift_v = t1/self.k11+ratio*shift_p
        mp, mv = self.center[0]+shift_p, self.center[1]+shift_v
        sd = np.sqrt(vpp)
        z = mp/sd
        logcore = (-.5*(np.log(schur)+np.log(self.k11))+.5*(t0*shift_p+t1*shift_v)
                   +offset*self.centered_rhs[2]-.5*offset*offset*A[2, 2]
                   +np.log(2)+log_ndtr(z))
        if not moments:
            return logcore, mp, mv, vpp, vpv, vvv
        _, standard_mean, standard_var = truncated_standard(z)
        mean_p = sd*standard_mean
        mean_v = b[1]/self.k11+ratio*mean_p
        cov_pp = vpp*standard_var
        cov_pv = ratio*cov_pp
        cov_vv = 1/self.k11+ratio*ratio*cov_pp
        weak = -np.expm1(np.minimum(0, log_ndtr(z-p.weak_kp/sd)-log_ndtr(z)))
        means = np.column_stack((g, mean_p, mean_v))
        second = np.column_stack((g*g, g*mean_p, g*mean_v,
                                  mean_p*mean_p+cov_pp, mean_p*mean_v+cov_pv,
                                  mean_v*mean_v+cov_vv))
        return logcore, means, second, weak

    def conditional(self, goals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Actual truncated conditional gain means/covariances at arbitrary goals."""
        _, mean, second, _ = self._conditional(goals, True)
        cov = np.empty((len(mean), 2, 2))
        cov[:, 0, 0] = second[:, 3]-mean[:, 1]**2
        cov[:, 0, 1] = cov[:, 1, 0] = second[:, 4]-mean[:, 1]*mean[:, 2]
        cov[:, 1, 1] = second[:, 5]-mean[:, 2]**2
        return mean[:, 1:], cov

