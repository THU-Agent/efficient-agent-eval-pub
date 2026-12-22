"""Integer Neyman allocation: minimize sum(v[i] / c[i]) at fixed cost."""
import math

import numpy as np
from numba import njit

from .._utils import _integer


@njit(cache=True)
def _allocate(v, budget, lower):
    n = len(v)
    c = np.full(n, lower, np.int64)
    if budget == n * lower:
        return c
    vmax = np.max(v)
    if vmax <= 0.:
        c[:] = budget // n
        c[:budget % n] += 1
        return c
    lo, hi = 0., vmax / (lower * (lower + 1))
    for _ in range(48):
        mid = (lo + hi) * .5
        total = 0
        for i in range(n):
            total += max(lower, int((math.sqrt(1. + 4. * v[i] / mid) + 1.) * .5))
        if total > budget:
            lo = mid
        else:
            hi = mid
    for i in range(n):
        c[i] = max(lower, int((math.sqrt(1. + 4. * v[i] / hi) + 1.) * .5))
    while c.sum() < budget:
        best, index = -1., 0
        for i in range(n):
            gain = v[i] / (c[i] * (c[i] + 1))
            if gain > best:
                best, index = gain, i
        c[index] += 1
    while c.sum() > budget:
        best, index = np.inf, 0
        for i in range(n):
            if c[i] > lower:
                loss = v[i] / (c[i] * (c[i] - 1))
                if loss < best:
                    best, index = loss, i
        c[index] -= 1
    return c


def allocate(variances, budget, minimum=1):
    """Return counts >= minimum whose sum is exactly budget.

    The objective coefficients may already include squared remaining weights.
    Equal marginal gains are resolved in item-index order.
    """
    v = np.asarray(variances, dtype=np.float64)
    budget = _integer(budget, 'budget')
    minimum = _integer(minimum, 'minimum', 1)
    assert (
        v.ndim == 1
        and v.size
        and np.isfinite(v).all()
        and not np.any(v < 0)
    ), 'variances must be a nonempty finite nonnegative vector'
    assert budget >= v.size * minimum, 'budget is too small for the per-item minimum'
    # Scaling leaves the allocation objective unchanged and avoids extreme ratios.
    largest = v.max()
    if largest > 1e100 or 0 < largest < 1e-100:
        v = v / largest
    return _allocate(np.ascontiguousarray(v), budget, minimum)
