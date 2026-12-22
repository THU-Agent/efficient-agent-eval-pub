"""Joint MAP for p[m,q] = sigmoid(alpha[q] @ theta[m] + beta[q] + eta[m])."""
from dataclasses import dataclass
import math

import numpy as np
from numba import njit
from scipy.optimize import minimize

from .._utils import _integer


@dataclass(frozen=True)
class irt_config:
    """IRT priors use the variable names from method.tex.

    Alpha components have standard deviation sigma_alpha/sqrt(d).
    The other sigma_* parameters are per-component standard deviations.
    The optional mu_* fields extend the paper's zero-mean priors.
    """
    d: int = 16
    sigma_alpha: float = 1
    sigma_beta: float = 4
    sigma_theta: float = 1
    sigma_eta: float = 1
    mu_theta: float = 0.
    mu_alpha: float = 0.
    mu_eta: float = 0.

    def __post_init__(self):
        _integer(self.d, 'd', 1)
        scales = (self.sigma_alpha, self.sigma_beta, self.sigma_theta, self.sigma_eta)
        means = (self.mu_theta, self.mu_alpha, self.mu_eta)
        assert (
            np.isfinite((*scales, *means)).all()
            and min(scales) > 0
        ), 'Gaussian scales must be positive; all parameters must be finite'

    def arguments(self):
        return (self.d, self.sigma_alpha, self.sigma_beta, self.sigma_theta, self.sigma_eta,
                self.mu_theta, self.mu_alpha, self.mu_eta)


@dataclass(frozen=True)
class fit_diagnostics:
    converged: bool
    iterations: int
    objective: float
    gradient_norm: float
    starts: int
    start_objectives: tuple[float, ...]
    retries: int
    message: str


@dataclass
class irt_fit:
    state: np.ndarray
    probabilities: np.ndarray
    variances: np.ndarray
    diagnostics: fit_diagnostics
    config: irt_config
    n_models: int
    n_items: int

    @property
    def theta(self):
        return self.state[:self.n_models*self.config.d].reshape(self.n_models, self.config.d)

    @property
    def alpha(self):
        begin = self.n_models*self.config.d
        return self.state[begin:begin+self.n_items*self.config.d].reshape(self.n_items, self.config.d)

    @property
    def beta(self):
        begin = (self.n_models+self.n_items)*self.config.d
        return self.state[begin:begin+self.n_items]

    @property
    def eta(self):
        return self.state[-self.n_models:]

    def predict_all(self):
        """Return (probabilities, variances) for every fitted model, in row order.

        Both arrays have shape (models, items). This evaluates the same joint
        MAP state; it neither refits nor changes the historical last-row API.
        """
        return _all_model_values(self.state, self.n_models, self.n_items, self.config.d)


@njit(cache=True)
def _sigmoid(z):
    if z >= 0.:
        return 1. / (1. + math.exp(-z))
    a = math.exp(z)
    return a / (1. + a)


@njit(cache=True)
def _softplus(z):
    return max(z, 0.) + math.log1p(math.exp(-abs(z)))


@njit(cache=True)
def _zero_mean_objective(x, s_1, totals, d, sigma_alpha, sigma_beta, sigma_theta, sigma_eta):
    # State layout: theta, alpha, beta, eta; beta is the additive item offset.
    M, n = s_1.shape
    i_alpha = M*d; i_beta = i_alpha+n*d; i_eta = i_beta+n
    grad = np.zeros_like(x); value = 0.
    precision = 1./(sigma_theta*sigma_theta)
    for j in range(i_alpha):
        value += .5*precision*x[j]*x[j]; grad[j] = precision*x[j]
    precision = d/(sigma_alpha*sigma_alpha)
    for j in range(i_alpha, i_beta):
        a = x[j]; value += .5*precision*a*a; grad[j] = precision*a
    for q in range(n):
        value += .5*(x[i_beta+q]/sigma_beta)**2; grad[i_beta+q] = x[i_beta+q]/(sigma_beta*sigma_beta)
    for j in range(i_eta, i_eta+M):
        precision = 1./(sigma_eta*sigma_eta)
        diff = x[j]-0.; value += .5*precision*diff*diff; grad[j] = precision*diff
    for m in range(M):
        for q in range(n):
            if totals[m, q] == 0.:
                continue
            z = x[i_beta+q]
            for k in range(d):
                z += x[m*d+k]*x[i_alpha+q*d+k]
            z += x[i_eta+m]
            s_0 = totals[m, q]-s_1[m, q]
            lp = -_softplus(-z); lq = -_softplus(z)
            dlp = _sigmoid(-z); dlq = -_sigmoid(z)
            dz = -s_1[m, q]*dlp-s_0*dlq
            value -= s_1[m, q]*lp+s_0*lq
            grad[i_beta+q] += dz; grad[i_eta+m] += dz
            for k in range(d):
                grad[m*d+k] += dz*x[i_alpha+q*d+k]
                grad[i_alpha+q*d+k] += dz*x[m*d+k]
    return value, grad


@njit(cache=True)
def _objective(x, s_1, totals, d, sigma_alpha, sigma_beta, sigma_theta, sigma_eta, mu_theta, mu_alpha, mu_eta):
    # Preserve the accumulation order of the frozen experiment implementation.
    value, grad = _zero_mean_objective(x, s_1, totals, d, sigma_alpha, sigma_beta, sigma_theta, sigma_eta)
    if mu_theta == 0. and mu_alpha == 0. and mu_eta == 0.:
        return value, grad
    M, n = s_1.shape
    i_alpha = M*d; i_beta = i_alpha+n*d; i_eta = i_beta+n
    theta_mean = mu_theta/math.sqrt(d); alpha_mean = mu_alpha/math.sqrt(d)
    if mu_theta != 0.:
        precision = 1./(sigma_theta*sigma_theta)
        for j in range(i_alpha):
            value += precision*(-theta_mean*x[j]+.5*theta_mean*theta_mean)
            grad[j] -= precision*theta_mean
    if mu_alpha != 0.:
        precision = d/(sigma_alpha*sigma_alpha)
        for j in range(i_alpha, i_beta):
            value += precision*(-alpha_mean*x[j]+.5*alpha_mean*alpha_mean)
            grad[j] -= precision*alpha_mean
    if mu_eta != 0.:
        precision = 1./(sigma_eta*sigma_eta)
        for j in range(i_eta, i_eta+M):
            value += precision*(-mu_eta*x[j]+.5*mu_eta*mu_eta)
            grad[j] -= precision*mu_eta
    return value, grad


def _initial_state(s_1, totals, cfg, seed):
    M, n = s_1.shape; d = cfg.d
    i_alpha = M*d; i_beta = i_alpha+n*d; i_eta = i_beta+n
    rng = np.random.default_rng(seed+d)
    x = np.zeros(i_eta+M)
    x[:i_alpha] = rng.normal(0., .2, i_alpha)
    x[i_alpha:i_beta] = rng.normal(0., .2, i_beta-i_alpha)
    pooled = (s_1.sum(0)+.5)/(totals.sum(0)+1.)
    x[i_beta:i_eta] = np.log(pooled)-np.log1p(-pooled)
    if cfg.mu_theta != 0. or cfg.mu_alpha != 0. or cfg.mu_eta != 0.:
        x[:i_alpha] += cfg.mu_theta/math.sqrt(d)
        x[i_alpha:i_beta] += cfg.mu_alpha/math.sqrt(d)
        x[i_beta:i_eta] -= cfg.mu_theta*cfg.mu_alpha+cfg.mu_eta
        x[i_eta:] = cfg.mu_eta
    return x


@njit(cache=True)
def _target_values(x, M, n, d):
    i_alpha = M*d; i_beta = i_alpha+n*d; i_eta = i_beta+n
    means = np.empty(n); variances = np.empty(n)
    for q in range(n):
        z = x[i_beta+q]
        for k in range(d):
            z += x[(M-1)*d+k]*x[i_alpha+q*d+k]
        z += x[i_eta+M-1]
        lp = -_softplus(-z); lq = -_softplus(z)
        means[q] = math.exp(lp); variances[q] = math.exp(lp+lq)
    return means, variances


@njit(cache=True)
def _all_model_values(x, M, n, d):
    i_alpha = M*d; i_beta = i_alpha+n*d; i_eta = i_beta+n
    means = np.empty((M, n)); variances = np.empty((M, n))
    for m in range(M):
        for q in range(n):
            z = x[i_beta+q]
            for k in range(d):
                z += x[m*d+k]*x[i_alpha+q*d+k]
            z += x[i_eta+m]
            lp = -_softplus(-z); lq = -_softplus(z)
            means[m, q] = math.exp(lp); variances[m, q] = math.exp(lp+lq)
    return means, variances


def fit_irt(successes, totals, config: irt_config, state=None):
    """Fit revealed binomial counts; the last row is the target model.

    p[m,q] = sigmoid(alpha[q] @ theta[m] + beta[q] + eta[m]).
    Independent zero-mean Gaussian priors use per-component standard deviations
    sigma_theta, sigma_alpha/sqrt(d), sigma_beta and sigma_eta, respectively.
    Optional nonzero means retain the existing extension: theta and alpha have
    means mu_theta/sqrt(d) and mu_alpha/sqrt(d); beta has mean zero and eta has mean mu_eta.
    Initial fits use two starts; later fits can reuse ``previous_fit.state``.
    A finite unsuccessful solve is returned with ``diagnostics.converged=False``.
    """
    if not isinstance(config, irt_config):
        raise TypeError('config must be a irt_config')
    s_1 = np.ascontiguousarray(successes, dtype=np.float64)
    totals = np.ascontiguousarray(totals, dtype=np.float64)
    assert (
        s_1.ndim == 2
        and s_1.shape == totals.shape
        and min(s_1.shape, default=0) >= 1
        and np.isfinite(s_1 + totals).all()
        and np.all(s_1 >= 0)
        and np.all(totals >= s_1)
    ), 'Expected finite count matrices with 0 <= successes <= totals'
    M, n = s_1.shape; length = (M+n)*config.d+n+M
    starts = ([_initial_state(s_1, totals, config, seed) for seed in (101, 271)] if state is None
              else [np.asarray(state, dtype=np.float64).copy()])
    assert all(x.shape == (length,) and np.isfinite(x).all() for x in starts), (
        'Incompatible or nonfinite warm state'
    )
    options = dict(maxiter=400, ftol=1e-10, gtol=1e-5, maxls=40, maxcor=10)
    bounds = [(None, None)]*length
    results = []; iterations = retries = 0
    for start in starts:
        result = minimize(_objective, start, args=(s_1, totals, *config.arguments()), jac=True,
                          method='L-BFGS-B', bounds=bounds, options=options)
        iterations += int(result.nit)
        if not result.success:
            retries += 1
            result = minimize(_objective, result.x, args=(s_1, totals, *config.arguments()), jac=True,
                              method='L-BFGS-B', bounds=bounds,
                              options={**options, 'maxiter': 1000})
            iterations += int(result.nit)
        results.append(result)
    result = min(results, key=lambda r: float(r.fun))
    means, variances = _target_values(result.x, M, n, config.d)
    if (not np.isfinite(result.x).all() or not np.isfinite(result.fun)
            or not np.isfinite(means+variances).all()
            or np.any(variances < 0) or np.any(variances > .25+1e-12)):
        raise FloatingPointError('Invalid IRT fit')
    info = fit_diagnostics(bool(result.success), iterations, float(result.fun),
                          float(np.max(np.abs(result.jac))), len(starts),
                          tuple(float(r.fun) for r in results), retries, str(result.message))
    return irt_fit(result.x, means, variances, info, config, M, n)
