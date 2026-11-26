"""Continuous goal inference with adaptive quadrature."""
from __future__ import annotations
import numpy as np
from numpy.polynomial import legendre as leg
from scipy.optimize import brentq, minimize_scalar
from .conditional import (ConditionalPosterior, PosteriorSpec, SufficientStatistics, PROBABILITIES, LOG2PI, RULES, PROJECTION, LOW_AT_HIGH, LOW_PROJECTION, CDF_AT_40)

class ContinuousPosterior(ConditionalPosterior):
    """Exact conditional density with error-controlled one-dimensional integration."""
    def __init__(self, stats: SufficientStatistics, spec: PosteriorSpec,
                 previous_quantiles: np.ndarray | None = None, *, moments: bool = True):
        self.stats = SufficientStatistics.unpack(stats.pack())
        self.spec = spec
        self.has_moments = moments
        self.evaluations = 0
        self.retried = False
        self._prepare()
        points = np.linspace(spec.lower, spec.upper, spec.initial_panels+1)
        if previous_quantiles is not None:
            points = np.unique(np.r_[points, np.clip(previous_quantiles, spec.lower, spec.upper)])
        # Locate steep local maxima, including boundary modes, before integrating.
        # This prevents a narrow peak between two quadrature nodes being missed.
        probes = self._conditional(points)[0]
        modes = []
        peak_values = [float(probes.max())]
        if np.ptp(probes) > 20:
            for i in range(len(points)):
                if (i == 0 or probes[i] >= probes[i-1]) and (i == len(points)-1 or probes[i] >= probes[i+1]):
                    left, right = points[max(0, i-1)], points[min(len(points)-1, i+1)]
                    result = minimize_scalar(lambda g: -float(self._conditional(np.array([g]))[0][0]),
                                             bounds=(left, right), method="bounded",
                                             options={"xatol": 1e-12})
                    modes.append(float(result.x))
                    peak_values.append(float(-result.fun))
        points = np.unique(np.r_[points, modes])
        self._mode_points = np.asarray(modes)
        self.shift = max(peak_values)
        for budget in (spec.max_panels, 4*spec.max_panels):
            try:
                self._integrate(points, budget)
                break
            except ArithmeticError:
                if budget == 4*spec.max_panels:
                    raise FloatingPointError("Continuous posterior integration did not converge")
                self.retried = True
        self.log_evidence = (self.common_log_evidence + self.shift + np.log(self.mass)
                             - np.log(spec.upper-spec.lower))
        self._build_cdf()

    def _rule(self, panels: np.ndarray, order: int):
        nodes, weights = RULES[order]
        half = (panels[:, 1]-panels[:, 0])/2
        goals = panels.mean(axis=1)[:, None]+half[:, None]*nodes
        result = self._conditional(goals.ravel(), self.has_moments)
        logs = result[0].reshape(goals.shape)
        if logs.max()-self.shift > 500:
            raise FloatingPointError("Unresolved posterior peak exceeds log scaling")
        density = np.exp(logs-self.shift)
        integrals = (density@weights)*half
        if self.has_moments:
            scale = np.array([self.spec.upper-self.spec.lower,
                              self.spec.prior_kp_scale, self.spec.prior_kv_scale])
            second_scale = np.array([scale[0]**2, scale[0]*scale[1], scale[0]*scale[2],
                                     scale[1]**2, scale[1]*scale[2], scale[2]**2])
            columns = np.column_stack((np.ones(goals.size), result[1]/scale,
                                       result[2]/second_scale, result[3]))
            integrals = np.sum(columns.reshape(*goals.shape, -1)*density[..., None]
                               *weights[None, :, None], axis=1)*half[:, None]
        return goals, density, integrals, logs.max(axis=1)

    def _integrate(self, points: np.ndarray, budget: int):
        panels = np.column_stack((points[:-1], points[1:]))
        while True:
            high = self._rule(panels, 32)
            low = self._rule(panels, 16)
            half = np.diff(panels, axis=1)[:, 0]/2
            mass = high[2][:, 0] if self.has_moments else high[2]
            # L1 interpolation discrepancy controls the CDF inside each panel too.
            interpolated_low = (low[1]@LOW_PROJECTION.T)@LOW_AT_HIGH.T
            error = (np.abs(high[1]-interpolated_low)@RULES[32][1])*half
            moment_error = np.abs(high[2]-low[2])
            if self.has_moments:
                moment_error = moment_error.max(axis=1)
            error = np.maximum(error, moment_error)
            # A continuous maximum much larger than sampled values requires refinement.
            missed = np.zeros(len(panels), dtype=bool)
            for mode in self._mode_points:
                ix = np.flatnonzero((panels[:, 0] <= mode) & (mode <= panels[:, 1]))
                mode_log = float(self._conditional(np.array([mode]))[0][0])
                missed[ix] = np.maximum(high[3][ix], low[3][ix]) < mode_log-2
            tolerance = self.spec.absolute_tolerance+self.spec.relative_tolerance*mass.sum()
            if mass.sum() > 0 and error.sum() <= tolerance and not missed.any():
                break
            if len(panels) >= budget:
                raise ArithmeticError("Quadrature panel budget exhausted")
            split = missed | (error > tolerance/max(len(panels), 1))
            if not split.any():
                split[np.argmax(error)] = True
            ids = np.flatnonzero(split)
            ids = ids[:budget-len(panels)]
            midpoint = panels[ids].mean(axis=1)
            keep = np.ones(len(panels), bool)
            keep[ids] = False
            panels = np.vstack((panels[keep], np.column_stack((panels[ids, 0], midpoint)),
                                np.column_stack((midpoint, panels[ids, 1]))))
            panels = panels[np.argsort(panels[:, 0])]
        self.panels, self.nodes, self.density_scaled = panels, high[0], high[1]
        self.panel_mass, self.mass, self.integration_error = mass, float(mass.sum()), float(error.sum())
        self.weights = (high[1]*RULES[32][1][None, :]*half[:, None]/self.mass).ravel()
        if self.has_moments:
            values = high[2].sum(axis=0)/self.mass
            self.mean = values[1:4]*np.array([
                self.spec.upper-self.spec.lower, self.spec.prior_kp_scale, self.spec.prior_kv_scale])
            scales = np.array([self.spec.upper-self.spec.lower, self.spec.prior_kp_scale, self.spec.prior_kv_scale])
            second = values[4:10]*np.array([scales[0]**2, scales[0]*scales[1], scales[0]*scales[2],
                                           scales[1]**2, scales[1]*scales[2], scales[2]**2])
            self.covariance = np.array([[second[0], second[1], second[2]],
                                       [second[1], second[3], second[4]],
                                       [second[2], second[4], second[5]]])-np.outer(self.mean, self.mean)
            if np.linalg.eigvalsh(self.covariance/scales[:, None]/scales[None, :]).min() < -1e-8:
                raise FloatingPointError("Posterior covariance is not positive semidefinite")
            self.weak_probability = float(np.clip(values[10], 0, 1))

    def _build_cdf(self):
        coefficients = self.density_scaled@PROJECTION.T
        integrated = leg.legint(coefficients, axis=1)
        integrated[:, 0] -= integrated@((-1.)**np.arange(integrated.shape[1]))
        half = np.diff(self.panels, axis=1)[:, 0]/2
        self.cdf_coefficients = integrated*(half/self.mass)[:, None]
        self.prefix = np.r_[0., np.cumsum(self.panel_mass)/self.mass]
        self.prefix[-1] = 1.
        self.cdf_coefficients[:, 0] += self.prefix[:-1]
        f = self.cdf_coefficients@CDF_AT_40.T
        self.integral_cdf_square = float(np.sum((f*f)@RULES[40][1]*half))
        self.cdf_antiderivative = leg.legint(self.cdf_coefficients, axis=1)
        signs = (-1.)**np.arange(self.cdf_antiderivative.shape[1])
        self.cdf_integral_left = self.cdf_antiderivative@signs
        panel_integrals = (self.cdf_antiderivative.sum(axis=1)-self.cdf_integral_left)*half
        self.cdf_integral_prefix = np.r_[0., np.cumsum(panel_integrals)]

    def cdf(self, goal: float) -> float:
        if goal <= self.spec.lower:
            return 0.
        if goal >= self.spec.upper:
            return 1.
        i = min(np.searchsorted(self.panels[:, 1], goal, side="left"), len(self.panels)-1)
        a, b = self.panels[i]
        return float(np.clip(leg.legval(2*(goal-a)/(b-a)-1, self.cdf_coefficients[i]), 0, 1))

    def quantiles(self, probabilities: np.ndarray = PROBABILITIES) -> np.ndarray:
        answer = []
        for q in np.asarray(probabilities):
            if not 0 <= q <= 1:
                raise ValueError("Probability outside [0,1]")
            if q in (0, 1):
                answer.append(self.spec.lower if q == 0 else self.spec.upper)
                continue
            i = min(max(np.searchsorted(self.prefix, q)-1, 0), len(self.panels)-1)
            a, b = self.panels[i]
            root = brentq(lambda t: float(leg.legval(t, self.cdf_coefficients[i])-q), -1, 1,
                          xtol=min(1e-8, 2*self.spec.quantile_tolerance/(b-a)))
            answer.append(a+(root+1)*(b-a)/2)
        return np.asarray(answer)

    def crps(self, truth: float) -> float:
        """Proper score; truth is used only here, never during posterior construction."""
        y = float(np.clip(truth, self.spec.lower, self.spec.upper))
        i = min(np.searchsorted(self.panels[:, 1], y), len(self.panels)-1)
        a, b = self.panels[i]
        integral_to_y = self.cdf_integral_prefix[i]+(b-a)/2*(
            leg.legval(2*(y-a)/(b-a)-1, self.cdf_antiderivative[i])-self.cdf_integral_left[i])
        return float(self.integral_cdf_square-2*(self.cdf_integral_prefix[-1]-integral_to_y)
                     +self.spec.upper-y+abs(truth-y))

    def density(self, goals: np.ndarray) -> np.ndarray:
        goals = np.asarray(goals, dtype=np.float64)
        values = np.exp(self._conditional(goals.ravel())[0]-self.shift)/self.mass
        return np.where((goals.ravel() >= self.spec.lower) & (goals.ravel() <= self.spec.upper), values, 0).reshape(goals.shape)

    def joint_logpdf(self, parameters: np.ndarray) -> np.ndarray:
        eta = np.asarray(parameters, dtype=np.float64)
        g, kp, kv = np.moveaxis(eta, -1, 0)
        beta = np.stack((kp, kv, kp*(self.spec.reference-g)), axis=-1)
        sse = self.stats.square-2*beta@self.stats.rhs+np.einsum("...i,ij,...j->...", beta, self.stats.gram, beta)
        prior = (-np.log(self.spec.upper-self.spec.lower)+np.log(2)-LOG2PI
                 -np.log(self.spec.prior_kp_scale*self.spec.prior_kv_scale)
                 -.5*(kp/self.spec.prior_kp_scale)**2-.5*(kv/self.spec.prior_kv_scale)**2)
        value = prior-.5*self.stats.count*(LOG2PI+2*np.log(self.spec.sigma))-.5*sse/self.spec.sigma**2-self.log_evidence
        return np.where((g >= self.spec.lower) & (g <= self.spec.upper) & (kp >= 0), value, -np.inf)

    def predictive_mean(self, p: float, v: float, h: float, rho: float) -> float:
        g = self.nodes.ravel()
        mean, _ = self.conditional(g)
        return float(rho*h+(1-rho)*np.sum(self.weights*(mean[:, 0]*(p-g)+mean[:, 1]*v)))

    def joint_goal_kp_density(self, goals: np.ndarray, gains: np.ndarray) -> np.ndarray:
        """Marginalize kv analytically, retaining the joint dependence of g and kp."""
        _, mp, _, variance, _, _ = self._conditional(goals)
        sd = np.sqrt(variance)
        log_conditional = (-.5*((gains[None, :]-mp[:, None])/sd[:, None])**2
            -.5*LOG2PI-np.log(sd[:, None])-log_ndtr(mp/sd)[:, None])
        return self.density(goals)[:, None]*np.exp(log_conditional)*(gains[None, :] >= 0)

