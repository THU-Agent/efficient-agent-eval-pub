"""HBN and empirical two-stage Neyman with fixed, preselected stage weights."""
from functools import lru_cache

import numpy as np
from scipy.special import betaln, logsumexp

from .._sampling import EvaluationResult, Sampler, sampling_budget, draw_counts
from ..allocation import _integer, allocate


@lru_cache(maxsize=256)
def _hbn_table(m, order):
    z, w = np.polynomial.legendre.leggauss(order)
    xi = (z+1)*.5; delta = xi.copy(); ww = w*.5
    xx, dd = np.meshgrid(xi, delta, indexing='ij')
    weights = (ww[:, None]*ww[None, :]).ravel()
    concentration = (1-dd.ravel())/dd.ravel()
    alpha = xx.ravel()*concentration
    beta = (1-xx.ravel())*concentration
    s = np.arange(m+1)[:, None]
    log_likelihood = betaln(alpha+s, beta+m-s)-betaln(alpha, beta)
    variances = (alpha+s)*(beta+m-s)/((concentration+m)*(concentration+m+1))
    return log_likelihood, variances, np.log(weights)


def hbn_variance(successes, m: int, order: int = 16):
    """Hierarchical posterior E[p_i(1-p_i) | all pilot counts].

    xi and delta have independent Uniform(0,1) priors; conditional on them,
    p_i ~ Beta(xi*(1-delta)/delta, (1-xi)*(1-delta)/delta).
    Gauss-Legendre quadrature integrates both shared hyperparameters.
    """
    m = _integer(m, 'm', 1); order = _integer(order, 'order', 1)
    s = np.asarray(successes, dtype=np.float64)
    if (s.ndim != 1 or not s.size or not np.isfinite(s).all()
            or np.any(s < 0) or np.any(s > m) or np.any(s != np.floor(s))):
        raise ValueError('Pilot successes must be integer counts between 0 and m')
    s = s.astype(np.int64)
    likelihood, variances, prior = _hbn_table(m, order)
    counts = np.bincount(s, minlength=m+1)
    log_weight = counts@likelihood+prior
    posterior = np.exp(log_weight-logsumexp(log_weight))
    return (variances@posterior)[s]


def _two_stage(sample, n_items, b, m, weight, variance_estimator):
    n, _, budget = sampling_budget(n_items, b)
    m = _integer(m, 'pilot_per_item', 1)
    if budget < n*(m+1):
        raise ValueError('Pilot must leave at least one final draw per item')
    if not np.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError('pilot_weight must lie in [0, 1]')
    pilot_counts = np.full(n, m, dtype=np.int64)
    pilot = draw_counts(sample, pilot_counts)
    counts = allocate(variance_estimator(pilot, m), budget-n*m)
    final = draw_counts(sample, counts)
    estimate = weight*pilot/m+(1-weight)*final/counts
    squares = weight*weight/m+(1-weight)**2/counts
    return EvaluationResult(estimate, pilot_counts+counts, pilot+final, np.ones(n), squares)


def hbn(sample: Sampler, n_items: int, b: float, *, pilot_per_item: int,
        pilot_weight: float, quadrature_order: int = 16):
    """Run HBN with its default-design or development-tuned (m, weight).

    Choose both parameters before observing the target; the two HBN variants
    share this estimator and differ only in their offline parameter selection.
    The final stage uses floor(n*b) - n*pilot_per_item draws.
    """
    order = _integer(quadrature_order, 'quadrature_order', 1)
    return _two_stage(sample, n_items, b, pilot_per_item, pilot_weight,
                      lambda s, m: hbn_variance(s, m, order))


def two_stage_neyman(sample: Sampler, n_items: int, b: float, *,
                     pilot_per_item: int, pilot_weight: float):
    """Empirical Neyman using the experiment's s*(m-s)/(m*(m+1)) rule."""
    return _two_stage(sample, n_items, b, pilot_per_item, pilot_weight,
                      lambda s, m: s*(m-s)/(m*(m+1)))
