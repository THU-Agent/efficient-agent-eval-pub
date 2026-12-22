"""Reuse the pilot and fitted variances across feasible budgets and round counts."""
import numpy as np
from numba import njit

from ..allocation import _allocate
from ..irt import evaluate_irt
from ..mirt import fit_mirt
from ..multi_irt import evaluate_multi_irt


def warm_prefix(history, env, config, b, k0, k1, rng):
    """Record the actual pilot and all k1+1 predictions from the core estimator."""
    variances = []
    pilot = None

    def record(fit, successes, counts):
        nonlocal pilot
        if pilot is None:
            pilot = counts.astype(np.int64)
        variances.append(fit.variances)
        return fit.variances

    result = evaluate_irt(*history, env, b=b, config=config, k0=k0, k1=k1, rng=rng,
                          variance_estimator=record)
    return pilot, np.array(variances), result.fit_diagnostics


def cold_prefix(envs, config, k0, k1, rng):
    """Each target sees its own prefix. Only the final fit is shared."""
    n, models = envs[0].n_items, len(envs)
    variances = np.empty((models, k1 + 1, n))
    index = 0

    def record(s, t, cfg, state=None, *, strict=False):
        nonlocal index
        fit = fit_mirt(s, t, cfg, state, strict=strict)
        v = fit.predict_all()[1]
        if index < models * k1:
            m, step = divmod(index, k1)
            variances[m, step] = v[m]
        else:
            variances[:, -1] = v
            pilot[:] = t - k1
        index += 1
        return fit

    pilot = np.empty((models, n), dtype=np.int64)
    evaluate_multi_irt(envs, n, b=(k0 + n * (k1 + 1)) / n, config=config,
                       k0=k0, k1=k1, rng=rng, fit_fn=record)
    return pilot, variances


@njit(cache=True)
def replay(pilot, variances, budget):
    """Replay Algorithm 1 without resampling. Return calls and squared weights."""
    n = len(pilot)
    b = budget / n
    k0 = int(pilot.sum())
    k1 = len(variances) - 1
    remaining = 1 - pilot / b
    squares = pilot / (b * b)
    for j in range(k1):
        planned = _allocate(remaining**2 * variances[j], budget - k0 - j*n, k1 - j + 1)
        weights = remaining / planned
        squares += weights**2
        remaining -= weights
    final = _allocate(remaining**2 * variances[-1], budget - k0 - k1*n, 1)
    return pilot + k1 + final, squares + remaining**2 / final


@njit(cache=True)
def variance_ratio(squares, v, uniform):
    return np.sum(squares * v) / (len(v)**2 * uniform)
