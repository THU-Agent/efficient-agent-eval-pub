"""Target ability/intercept posterior moments conditional on joint-MAP items."""
from functools import cache

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, gammaln, logsumexp, ndtri
from scipy.stats import chi2, qmc

HERMITE = np.polynomial.hermite.hermgauss(21)


@cache
def _t_points(dim, power):
    u = qmc.Sobol(dim+1, scramble=True, seed=1188101).random_base2(power)
    z, c = ndtri(u[:, :dim]), chi2.ppf(u[:, -1], 7.)
    x = z*np.sqrt(7./c[:, None])
    radius = np.sum(x*x, axis=1)
    logq = (gammaln((7.+dim)/2)-gammaln(3.5)-.5*dim*np.log(7.*np.pi)
            -(7.+dim)/2*np.log1p(radius/7.))
    return x, logq


def _objective(z, design, item, s, t, mean, precision):
    logits = design@z+item
    p, diff = expit(logits), z-mean
    # Both likelihood and Gaussian penalties are sums, never item averages.
    value = np.sum(t*np.logaddexp(0., logits)-s*logits)+.5*np.sum(precision*diff*diff)
    grad = design.T@(t*p-s)+precision*diff
    return float(value), grad


def _h_integral(theta, alpha, item, s, t, h_mean, h_precision):
    base, h = alpha@theta+item, h_mean
    for _ in range(60):
        p = expit(base+h)
        grad = float(np.sum(t*p-s)+h_precision*(h-h_mean))
        curvature = float(np.sum(t*p*(1-p))+h_precision)
        step = grad/curvature
        h -= step
        if abs(step) < 1e-11:
            break
    p = expit(base+h)
    curvature = float(np.sum(t*p*(1-p))+h_precision)
    nodes, weights = HERMITE
    hh = h+np.sqrt(2/curvature)*nodes
    logits = base[:, None]+hh[None, :]
    nll = (np.sum(t[:, None]*np.logaddexp(0., logits)-s[:, None]*logits, axis=0)
           +.5*h_precision*(hh-h_mean)**2)
    log_weights = np.log(weights)+nodes*nodes-nll+.5*np.log(2/curvature)
    log_z = float(logsumexp(log_weights))
    w = np.exp(log_weights-log_z)
    probabilities = expit(logits)
    return log_z, probabilities@w, (probabilities*(1-probabilities))@w


def posterior_variances(fitted, s, t):
    """Table 5 conditional noise E[p(1-p)] with item parameters fixed at MAP.

    Integrate h by adaptive Gauss-Hermite quadrature. For the joint theta,h
    integral, use a Student-t7 Sobol proposal with 2048 or 8192 points.
    """
    cfg = fitted.config
    d = cfg.d
    alpha, item = fitted.alpha, -fitted.beta
    mean = np.r_[np.full(d, cfg.mu_theta/np.sqrt(d)), cfg.mu_0/2]
    precision = np.r_[np.ones(d), 1/cfg.s_h**2]
    current = np.r_[fitted.theta[-1], fitted.h[-1]]

    def marginal(theta):
        log_z, ep, _ = _h_integral(theta, alpha, item, s, t, mean[-1], precision[-1])
        diff = theta-mean[:-1]
        return float(.5*diff@diff-log_z), diff+alpha.T@(t*ep-s)

    result = minimize(marginal, current[:-1], jac=True, method='L-BFGS-B',
                      options=dict(maxiter=150, ftol=1e-11, gtol=1e-7, maxls=30))
    if not result.success:
        result = minimize(marginal, result.x, jac=True, method='L-BFGS-B',
                          options=dict(maxiter=500, ftol=1e-12, gtol=1e-7, maxls=50))
    marginal_v = _h_integral(result.x, alpha, item, s, t, mean[-1], precision[-1])[2]
    design = np.column_stack([alpha, np.ones(len(item))])
    joint = minimize(_objective, current, args=(design, item, s, t, mean, precision),
                     jac=True, method='L-BFGS-B',
                     options=dict(maxiter=200, ftol=1e-12, gtol=1e-8, maxls=40))
    p = expit(design@joint.x+item)
    hessian = design.T@((t*p*(1-p))[:, None]*design)+np.diag(precision)
    transform = np.linalg.cholesky(np.linalg.inv(hessian))
    for power in (11, 13):
        points, logq = _t_points(d+1, power)
        states = joint.x[None, :]+points@transform.T
        logits = design@states.T+item[:, None]
        centered = states-mean
        logpost = (-np.sum(t[:, None]*np.logaddexp(0., logits)-s[:, None]*logits, axis=0)
                   -.5*np.sum(centered*centered*precision, axis=1))
        log_weights = logpost-logq
        weights = np.exp(log_weights-logsumexp(log_weights))
        ess = float(1/np.sum(weights*weights))
        if ess >= 128:
            break
    probabilities = expit(logits)
    joint_v = (probabilities*(1-probabilities))@weights
    for value in (marginal_v, joint_v):
        if not np.isfinite(value).all() or np.any(value < 0) or np.any(value > .25+1e-12):
            raise FloatingPointError('Invalid posterior Bernoulli noise moments')
    failures = int(not result.success) + int(not joint.success) + int(ess < 128)
    return marginal_v, joint_v, failures
