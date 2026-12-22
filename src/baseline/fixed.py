"""Uniform and oracle Neyman sampling."""
import numpy as np

from .._sampling import EvaluationResult, Sampler, sampling_budget, draw_counts, estimate_variance
from ..allocation import allocate


def _evaluate_counts(sample, counts):
    successes = draw_counts(sample, counts)
    squares = 1./counts
    return EvaluationResult(successes/counts, counts, successes,
                            np.ones(len(counts)), squares,
                            variance_estimate=estimate_variance(counts, successes, squares))


def uniform(sample: Sampler, n_items: int, b: float):
    """Spread floor(n*b) draws evenly and average the equally weighted item means.

    Counts differ by at most one; remaining draws go in item-index order.
    """
    n, _, budget = sampling_budget(n_items, b)
    counts = np.full(n, budget//n, dtype=np.int64)
    counts[:budget % n] += 1
    return _evaluate_counts(sample, counts)


def oracle(sample: Sampler, probabilities, b: float):
    """Allocate floor(n*b) draws using true Bernoulli probabilities (oracle only)."""
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 1 or not p.size or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('probabilities must be a nonempty vector in [0, 1]')
    _, _, budget = sampling_budget(len(p), b)
    return _evaluate_counts(sample, allocate(p*(1-p), budget))
