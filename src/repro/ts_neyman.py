"""Simulate TS-Neyman with paired response streams at all budget checkpoints."""
import numpy as np
from numba import njit
from numba.typed import List

from ..sampling import sample


@njit(cache=True)
def _trajectory(probabilities, responses, generator, budgets, ci, co):
    m0, df, prior_var = 2, 2., .25
    n = len(probabilities)
    counts = np.full(n, m0, dtype=np.int64)
    successes = np.zeros(n, dtype=np.int64)
    for i in range(n):
        for _ in range(m0):
            successes[i] += int(responses[i].random() < probabilities[i])
    mean = np.sum(successes/counts)/n
    truth = probabilities.mean()
    inputs, outputs = np.sum(counts*ci), np.sum(counts*co)
    values = np.empty((len(budgets), 4))
    total, j = n*m0, 0
    while True:
        if total == budgets[j]:
            error = mean-truth
            values[j, 0] = error
            values[j, 1] = error*error
            values[j, 2], values[j, 3] = inputs, outputs
            j += 1
            if j == len(budgets):
                break
        best, index = -1., 0
        for i in range(n):
            s = float(successes[i])
            centered = s-s*s/counts[i]
            chi_square = generator.chisquare(df+counts[i]-1)
            variance = (df*prior_var+centered)/chi_square
            priority = variance/(counts[i]*(counts[i]+1))
            if priority > best:
                best, index = priority, i
        before = successes[index]/counts[index]
        successes[index] += int(responses[index].random() < probabilities[index])
        counts[index] += 1
        mean += (successes[index]/counts[index]-before)/n
        inputs += ci[index]
        outputs += co[index]
        total += 1
    return values


def simulate_ts_trajectory(successes, totals, budgets, *, response_seed, allocation_seed,
                           input_tokens=None, output_tokens=None):
    """Return error, squared error and token costs at each total query count."""
    env = sample(successes, totals, seed=0).reset_responses(seed=response_seed)
    calls = np.asarray(budgets, dtype=np.int64)
    if not calls.size or calls[0] < 2 * env.n_items or np.any(np.diff(calls) <= 0):
        raise ValueError('TS checkpoints must increase from at least two calls per item')
    if input_tokens is None:
        input_tokens = output_tokens = np.zeros(env.n_items)
    return _trajectory(env.probabilities, List(env._response_rngs),
                       np.random.default_rng(allocation_seed), calls, input_tokens, output_tokens)
