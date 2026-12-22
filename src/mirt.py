"""Joint MAP for p[m,q] = sigmoid(alpha[q] @ theta[m] + h[m] - beta[q])."""
from dataclasses import dataclass
import math

import numpy as np
from numba import njit
from scipy.optimize import minimize

from .allocation import _integer


@dataclass(frozen=True)
class MIRTConfig:
    d: int = 8
    s_alpha: float = 0.707106781186548
    s_beta: float = 3.
    s_h: float = .5
    mu_theta: float = 0.
    mu_alpha: float = 0.
    mu_0: float = 0.

    def __post_init__(self):
        _integer(self.d, 'd', 1)
        scales = (self.s_alpha, self.s_beta, self.s_h)
        means = (self.mu_theta, self.mu_alpha, self.mu_0)
        if not np.isfinite((*scales, *means)).all() or min(scales) <= 0:
            raise ValueError('Gaussian scales must be positive; all parameters must be finite')

    def arguments(self):
        return (self.d, self.s_alpha, self.s_beta, self.s_h,
                self.mu_theta, self.mu_alpha, self.mu_0)


@dataclass(frozen=True)
class FitDiagnostics:
    converged: bool
    iterations: int
    objective: float
    gradient_norm: float
    starts: int
    start_objectives: tuple[float, ...]
    retries: int
    message: str


@dataclass
class MIRTFit:
    state: np.ndarray
    probabilities: np.ndarray
    variances: np.ndarray
    diagnostics: FitDiagnostics
    config: MIRTConfig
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
        return -self.state[begin:begin+self.n_items]

    @property
    def h(self):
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
def _zero_mean_objective(x, s, t, d, sa, sb, sh):
    # Store item easiness e=-beta, so the predictor is theta @ alpha + e + h.
    M, n = s.shape
    ia = M*d; ib = ia+n*d; ih = ib+n
    grad = np.zeros_like(x); value = 0.
    for j in range(ia):
        value += .5*x[j]*x[j]; grad[j] = x[j]
    precision = d/(sa*sa)
    for j in range(ia, ib):
        a = x[j]; value += .5*precision*a*a; grad[j] = precision*a
    for q in range(n):
        value += .5*(x[ib+q]/sb)**2; grad[ib+q] = x[ib+q]/(sb*sb)
    for j in range(ih, ih+M):
        precision = 1./(sh*sh)
        diff = x[j]-0.; value += .5*precision*diff*diff; grad[j] = precision*diff
    for m in range(M):
        for q in range(n):
            if t[m, q] == 0.:
                continue
            z = x[ib+q]
            for k in range(d):
                z += x[m*d+k]*x[ia+q*d+k]
            z += x[ih+m]
            successes = s[m, q]; failures = t[m, q]-successes
            lp = -_softplus(-z); lq = -_softplus(z)
            dlp = _sigmoid(-z); dlq = -_sigmoid(z)
            dz = -successes*dlp-failures*dlq
            value -= successes*lp+failures*lq
            grad[ib+q] += dz; grad[ih+m] += dz
            for k in range(d):
                grad[m*d+k] += dz*x[ia+q*d+k]
                grad[ia+q*d+k] += dz*x[m*d+k]
    return value, grad


@njit(cache=True)
def _objective(x, s, t, d, sa, sb, sh, mt, ma, delta):
    # Preserve the accumulation order of the frozen experiment implementation.
    value, grad = _zero_mean_objective(x, s, t, d, sa, sb, sh)
    if mt == 0. and ma == 0. and delta == 0.:
        return value, grad
    M, n = s.shape
    ia = M*d; ib = ia+n*d; ih = ib+n
    theta_mean = mt/math.sqrt(d); alpha_mean = ma/math.sqrt(d)
    intercept_mean = .5*delta
    if mt != 0.:
        for j in range(ia):
            value += -theta_mean*x[j]+.5*theta_mean*theta_mean
            grad[j] -= theta_mean
    if ma != 0.:
        precision = d/(sa*sa)
        for j in range(ia, ib):
            value += precision*(-alpha_mean*x[j]+.5*alpha_mean*alpha_mean)
            grad[j] -= precision*alpha_mean
    if delta != 0.:
        precision = 1./(sb*sb)
        for j in range(ib, ih):
            value += precision*(-intercept_mean*x[j]+.5*intercept_mean*intercept_mean)
            grad[j] -= precision*intercept_mean
        precision = 1./(sh*sh)
        for j in range(ih, ih+M):
            value += precision*(-intercept_mean*x[j]+.5*intercept_mean*intercept_mean)
            grad[j] -= precision*intercept_mean
    return value, grad


def _initial_state(s, t, cfg, seed):
    M, n = s.shape; d = cfg.d
    ia = M*d; ib = ia+n*d; ih = ib+n
    rng = np.random.default_rng(seed+d)
    x = np.zeros(ih+M)
    x[:ia] = rng.normal(0., .2, ia)
    x[ia:ib] = rng.normal(0., .2, ib-ia)
    pooled = (s.sum(0)+.5)/(t.sum(0)+1.)
    x[ib:ih] = np.log(pooled)-np.log1p(-pooled)
    if cfg.mu_theta != 0. or cfg.mu_alpha != 0. or cfg.mu_0 != 0.:
        x[:ia] += cfg.mu_theta/math.sqrt(d)
        x[ia:ib] += cfg.mu_alpha/math.sqrt(d)
        x[ib:ih] -= cfg.mu_theta*cfg.mu_alpha+.5*cfg.mu_0
        x[ih:] = .5*cfg.mu_0
    return x


@njit(cache=True)
def _target_values(x, M, n, d):
    ia = M*d; ib = ia+n*d; ih = ib+n
    means = np.empty(n); variances = np.empty(n)
    for q in range(n):
        z = x[ib+q]
        for k in range(d):
            z += x[(M-1)*d+k]*x[ia+q*d+k]
        z += x[ih+M-1]
        lp = -_softplus(-z); lq = -_softplus(z)
        means[q] = math.exp(lp); variances[q] = math.exp(lp+lq)
    return means, variances


@njit(cache=True)
def _all_model_values(x, M, n, d):
    ia = M*d; ib = ia+n*d; ih = ib+n
    means = np.empty((M, n)); variances = np.empty((M, n))
    for m in range(M):
        for q in range(n):
            z = x[ib+q]
            for k in range(d):
                z += x[m*d+k]*x[ia+q*d+k]
            z += x[ih+m]
            lp = -_softplus(-z); lq = -_softplus(z)
            means[m, q] = math.exp(lp); variances[m, q] = math.exp(lp+lq)
    return means, variances


def fit_mirt(successes, totals, config: MIRTConfig, state=None, *, strict=False):
    """Fit revealed binomial counts; the last row is the target model.

    theta ~ N(mu_theta/sqrt(d), I); alpha ~ N(mu_alpha/sqrt(d), s_alpha²/d I);
    h ~ N(mu_0/2, s_h²); beta ~ N(-mu_0/2, s_beta²).
    Initial fits use two starts; later fits can reuse ``previous_fit.state``.
    A finite unsuccessful solve is returned with ``diagnostics.converged=False``.
    """
    if not isinstance(config, MIRTConfig):
        raise TypeError('config must be a MIRTConfig')
    s = np.ascontiguousarray(successes, dtype=np.float64)
    t = np.ascontiguousarray(totals, dtype=np.float64)
    if (s.ndim != 2 or s.shape != t.shape or min(s.shape, default=0) < 1
            or not np.isfinite(s+t).all() or np.any(s < 0) or np.any(t < s)):
        raise ValueError('Expected finite count matrices with 0 <= successes <= totals')
    M, n = s.shape; length = (M+n)*config.d+n+M
    starts = ([_initial_state(s, t, config, seed) for seed in (101, 271)] if state is None
              else [np.asarray(state, dtype=np.float64).copy()])
    if any(x.shape != (length,) or not np.isfinite(x).all() for x in starts):
        raise ValueError('Incompatible or nonfinite warm state')
    options = dict(maxiter=1200 if strict else 400, ftol=1e-12 if strict else 1e-10,
                   gtol=1e-7 if strict else 1e-5, maxls=40, maxcor=10)
    bounds = [(None, None)]*length
    results = []; iterations = retries = 0
    for start in starts:
        result = minimize(_objective, start, args=(s, t, *config.arguments()), jac=True,
                          method='L-BFGS-B', bounds=bounds, options=options)
        iterations += int(result.nit)
        if not result.success:
            retries += 1
            result = minimize(_objective, result.x, args=(s, t, *config.arguments()), jac=True,
                              method='L-BFGS-B', bounds=bounds,
                              options={**options, 'maxiter': 2400 if strict else 1000})
            iterations += int(result.nit)
        results.append(result)
    result = min(results, key=lambda r: float(r.fun))
    means, variances = _target_values(result.x, M, n, config.d)
    if (not np.isfinite(result.x).all() or not np.isfinite(result.fun)
            or not np.isfinite(means+variances).all()
            or np.any(variances < 0) or np.any(variances > .25+1e-12)):
        raise FloatingPointError('Invalid MIRT fit')
    info = FitDiagnostics(bool(result.success), iterations, float(result.fun),
                          float(np.max(np.abs(result.jac))), len(starts),
                          tuple(float(r.fun) for r in results), retries, str(result.message))
    return MIRTFit(result.x, means, variances, info, config, M, n)
