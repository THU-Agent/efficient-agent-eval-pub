"""Shared result and binary-observation helpers; no simulator or data access."""
from dataclasses import dataclass, field
import math
from numbers import Real
from typing import Callable

import numpy as np

from .allocation import _integer

Sampler = Callable[[int], int]


@dataclass
class EvaluationResult:
    """Per-item estimates and actual target sampling cost.

    For predictable-weight estimators, averaging
    ``sum(weight_square_sums * p * (1-p)) / n**2`` over runs gives variance.
    TS-Neyman has no such guarantee and returns None for the weight fields.
    """
    item_estimates: np.ndarray
    counts: np.ndarray
    successes: np.ndarray
    weight_sums: np.ndarray | None
    weight_square_sums: np.ndarray | None
    unbiased: bool = True
    fit_diagnostics: list = field(default_factory=list)
    variance_estimate: float | None = None

    @property
    def estimate(self):
        return float(self.item_estimates.mean())

    @property
    def budget_used(self):
        return int(self.counts.sum())


def estimate_variance(counts, successes, weight_squares, fallback=None):
    """Appendix E.2: use only final-stage outcomes to estimate item noise.

    Singletons use the pre-final MAP prediction. Without a prediction the
    sample variance for a singleton is undefined.
    """
    c = np.asarray(counts, dtype=float)
    r = np.asarray(successes, dtype=float)
    if fallback is None and np.any(c < 2):
        return None
    v = np.zeros_like(c) if fallback is None else np.array(fallback, dtype=float, copy=True)
    np.divide(r * (c - r), c * (c - 1), where=c >= 2, out=v)
    return float(v @ weight_squares / len(c)**2)


def sampling_budget(n_items, b):
    """Return (n, b, floor(n*b)) for a finite real per-item budget b >= 1.

    Correct a product one floating-point step below an integer (for example,
    175 * 8.2) so representation error does not remove an intended query.
    """
    n = _integer(n_items, 'n_items', 1)
    if isinstance(b, (bool, np.bool_)) or not isinstance(b, Real):
        raise ValueError('b must be a finite real number >= 1')
    try:
        b = float(b)
    except OverflowError as exc:
        raise ValueError('b must be a finite real number >= 1') from exc
    if not math.isfinite(b) or b < 1:
        raise ValueError('b must be a finite real number >= 1')
    try:
        total = n*b
    except OverflowError as exc:
        raise ValueError('Total sampling budget must fit in a signed 64-bit integer') from exc
    if not math.isfinite(total) or total >= 2**63:
        raise ValueError('Total sampling budget must fit in a signed 64-bit integer')
    budget = math.floor(total)
    if total != budget and math.nextafter(total, math.inf).is_integer():
        budget += 1
    return n, b, budget


def draw(sample: Sampler, item: int):
    value = sample(item)
    if np.ndim(value) != 0 or value not in (0, 1):
        raise ValueError('sample(item) must return a binary outcome (0 or 1)')
    return int(value)


def draw_counts(sample: Sampler, counts):
    # A simulator may batch independent draws while preserving each item's RNG
    # stream. Ordinary sample(i) callbacks continue to use the scalar interface.
    batch = getattr(sample, 'draw_counts', None)
    if callable(batch):
        successes = np.asarray(batch(counts))
        if (successes.shape != np.shape(counts) or not np.isfinite(successes).all()
                or np.any(successes < 0) or np.any(successes > counts)
                or np.any(successes != np.floor(successes))):
            raise ValueError('draw_counts must return valid integer success counts')
        return successes.astype(np.int64)
    successes = np.zeros(len(counts), dtype=np.int64)
    for item, count in enumerate(counts):
        for _ in range(int(count)):
            successes[item] += draw(sample, item)
    return successes
