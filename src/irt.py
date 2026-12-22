"""Three-stage, fixed-budget evaluation using predictable IRT sampling weights."""
import numpy as np

from ._sampling import EvaluationResult, Sampler, sampling_budget, draw, draw_counts, estimate_variance
from .allocation import _integer, allocate
from .mirt import MIRTConfig, fit_mirt


def evaluate_irt(source_successes, source_totals, sample: Sampler, *, b: float,
                 config: MIRTConfig, k0: int, k1: int, rng=None, strict=False,
                 variance_estimator=None, fit_fn=None):
    """Estimate target accuracy using ``floor(n_items * b)`` target queries.

    Source matrices contain only other models and have shape (sources, items).
    ``sample(i)`` obtains one fresh binary target response for item i. Source
    histories may have arbitrary counts; only revealed target counts enter MAP.
    ``k0`` is the total pilot cost and ``k1`` the fixed number of adaptive rounds.
    A fractional b changes the final-stage draw count, not k0 or k1. Pilot
    weights remain 1/b; adaptive weights use the remaining integer budget.
    An optional ``variance_estimator(fit, target_successes, target_totals)``
    returns E[p(1-p)] conditional on the currently revealed history. ``fit_fn``
    permits caching identical joint fits across variance-estimator comparisons;
    it must have the same signature and result as fit_mirt.
    """
    if not isinstance(config, MIRTConfig):
        raise TypeError('config must be a MIRTConfig')
    ss = np.asarray(source_successes, dtype=np.float64)
    tt = np.asarray(source_totals, dtype=np.float64)
    if (ss.ndim != 2 or ss.shape != tt.shape or ss.shape[1] < 1
            or not np.isfinite(ss+tt).all() or np.any(ss < 0) or np.any(tt < ss)):
        raise ValueError('Expected source count matrices with 0 <= successes <= totals')
    n, b, budget = sampling_budget(ss.shape[1], b)
    k0 = _integer(k0, 'k0'); k1 = _integer(k1, 'k1')
    if k0+n*k1+n > budget:
        raise ValueError('Pilot and adaptive rounds must leave at least one final draw per item')
    generator = np.random.default_rng(rng)
    fit = fit_mirt if fit_fn is None else fit_fn
    def variances(fitted):
        value = (fitted.variances if variance_estimator is None else
                 np.asarray(variance_estimator(fitted, s[-1].copy(), t[-1].copy()), dtype=float))
        if (value.shape != (n,) or not np.isfinite(value).all()
                or np.any(value < 0) or np.any(value > .25+1e-12)):
            raise ValueError('Variance estimator must return one value in [0, .25] per item')
        return value
    s = np.vstack((ss, np.zeros(n))); t = np.vstack((tt, np.zeros(n)))

    # Pilot weights are fixed before any pilot response is observed.
    counts = np.full(n, k0//n, dtype=np.int64)
    counts[generator.permutation(n)[:k0 % n]] += 1
    successes = draw_counts(sample, counts)
    s[-1] = successes; t[-1] = counts
    estimates = successes.astype(float)/b
    weight_sums = counts.astype(float)/b
    weight_squares = counts.astype(float)/(b*b)
    remaining_weights = 1.-counts/b
    state = None; diagnostics = []

    for j in range(k1):
        fitted = fit(s, t, config, state, strict=strict)
        state = fitted.state; diagnostics.append(fitted.diagnostics)
        planned = allocate(remaining_weights**2*variances(fitted), budget-k0-j*n, k1-j+1)
        weights = remaining_weights/planned
        # Fit and all weights for this round precede the new observations.
        outcomes = np.array([draw(sample, i) for i in range(n)], dtype=np.int64)
        estimates += weights*outcomes
        weight_sums += weights; weight_squares += weights**2
        remaining_weights -= weights
        s[-1] += outcomes; t[-1] += 1
        successes += outcomes; counts += 1

    fitted = fit(s, t, config, state, strict=strict)
    diagnostics.append(fitted.diagnostics)
    final_variances = variances(fitted)
    final_counts = allocate(remaining_weights**2*final_variances, budget-k0-k1*n)
    weights = remaining_weights/final_counts
    final_successes = draw_counts(sample, final_counts)
    estimates += weights*final_successes
    weight_sums += remaining_weights
    weight_squares += remaining_weights**2/final_counts
    successes += final_successes; counts += final_counts
    variance = estimate_variance(final_counts, final_successes, weight_squares, final_variances)
    return EvaluationResult(estimates, counts, successes, weight_sums, weight_squares,
                            fit_diagnostics=diagnostics, variance_estimate=variance)
