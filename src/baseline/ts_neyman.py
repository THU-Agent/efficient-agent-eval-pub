"""Thompson Neyman sampling with one equally weighted stratum per item."""
import numpy as np

from .._sampling import EvaluationResult, Sampler, sampling_budget, draw, draw_counts
from ..allocation import _integer


def ts_neyman(sample: Sampler, n_items: int, b: float, *, rng=None,
              initial_per_item: int = 2, prior_df: float = 2.,
              prior_variance: float = .25):
    """Resample every stratum's inverse-chi-square variance at every step.

    The final mean of adaptively stopped item means generally has bias. Evaluate
    this method with MSE/bias, not the predictable-weight variance identity.
    Keep the initial per-item counts fixed, then use the remaining floor(n*b)
    budget for adaptive draws.
    """
    n, _, budget = sampling_budget(n_items, b)
    m0 = _integer(initial_per_item, 'initial_per_item', 2)
    if n*m0 > budget:
        raise ValueError('Initial draws cannot exceed the total sampling budget')
    if not np.isfinite([prior_df, prior_variance]).all() or min(prior_df, prior_variance) <= 0:
        raise ValueError('prior_df and prior_variance must be positive and finite')
    generator = np.random.default_rng(rng)
    counts = np.full(n, m0, dtype=np.int64)
    successes = draw_counts(sample, counts)
    for _ in range(budget-n*m0):
        s = successes.astype(float)
        centered_squares = s-s*s/counts
        chi_square = generator.chisquare(prior_df+counts-1)
        variances = (prior_df*prior_variance+centered_squares)/chi_square
        index = int(np.argmax(variances/(counts*(counts+1))))
        successes[index] += draw(sample, index)
        counts[index] += 1
    if budget == n*m0:
        return EvaluationResult(successes/counts, counts, successes, np.ones(n), 1./counts)
    return EvaluationResult(successes/counts, counts, successes, None, None, unbiased=False)
