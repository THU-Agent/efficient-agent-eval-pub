"""Joint cold-start evaluation with separate model budgets and shared counts."""
from dataclasses import dataclass

import numpy as np

from ._sampling import EvaluationResult, sampling_budget, draw_counts, estimate_variance
from .allocation import _integer, allocate
from .mirt import MIRTConfig, fit_mirt


def balanced_cold_pilot(n_models, n_items, k0, *, rng=None):
    """Select k0 distinct questions per model, balancing column coverage.

    Return a binary model-by-item matrix. Every row sums to k0, and each
    column sums to floor(M*k0/n) or ceil(M*k0/n). Model order and ties among
    equally covered questions are randomized before any response is read.
    This is not uniform sampling over all possible balanced binary matrices.
    """
    M = _integer(n_models, 'n_models', 1); n = _integer(n_items, 'n_items', 1)
    k0 = _integer(k0, 'k0')
    if k0 > n:
        raise ValueError('k0 cannot exceed n_items: pilot questions must be distinct')
    generator = np.random.default_rng(rng)
    if k0 == n:
        return np.ones((M, n), dtype=np.int64)
    pilot = np.zeros((M, n), dtype=np.int64)
    if k0 == 0:
        return pilot
    coverage = np.zeros(n, dtype=np.int64)
    for m in generator.permutation(M):
        order = generator.permutation(n)
        selected = order[np.argsort(coverage[order], kind='stable')[:k0]]
        pilot[m, selected] = 1
        coverage[selected] += 1
    return pilot


@dataclass
class MultiModelEvaluation:
    models: tuple[EvaluationResult, ...]
    fit_diagnostics: list
    round_order: tuple[int, ...]

    @property
    def estimates(self):
        return np.array([r.estimate for r in self.models])

    @property
    def budgets_used(self):
        return np.array([r.budget_used for r in self.models], dtype=np.int64)


def evaluate_multi_irt(samples, n_items, *, b, config: MIRTConfig, k0, k1,
                       rng=None, strict=False, fit_fn=None):
    """Evaluate all supplied models from scratch with separate budgets.

    Select k0 distinct questions per model using balanced_cold_pilot, then
    collect k1 complete item rounds. Supply the training-selected k0 and k1
    explicitly; use k0=n_items for a full pilot. rng controls only pilot
    selection, not responses.

    During a target's adaptive rounds, other models' whole prefixes are
    available, but that target's current/future answers remain masked. Each
    target has its own warm-start state. Fits depend on k0, k1 and the pilot
    matrix, and cannot be reused after changing any of them.

    Each model owns floor(n_items*b) queries. Pilot observations have weight
    1/b; all final allocations are frozen before any final response is drawn.
    No historical-count input is accepted. The variance estimate is joint-MAP
    p*(1-p). fit_fn has the fit_mirt signature and can record fitting counts.

    Sampling callbacks are synchronous; all prefix requests are fixed and may
    be executed concurrently by a caller's sampling service. Logical reveal
    order, not the wall-clock completion order, determines valid weights.
    The final shared fit may use the last target's state: at that point every
    prefix answer is visible, and no final-stage answer has been collected.
    """
    samples = tuple(samples)
    if not samples or any(not callable(s) for s in samples):
        raise ValueError('Provide one callable sampler per model')
    if not isinstance(config, MIRTConfig):
        raise TypeError('config must be a MIRTConfig')
    M = len(samples); n, b, budget = sampling_budget(n_items, b)
    k1 = _integer(k1, 'k1')
    k0 = _integer(k0, 'k0')
    if k0 > n:
        raise ValueError('k0 cannot exceed n_items: pilot questions must be distinct')
    if k0+n*(k1+1) > budget:
        raise ValueError('Each model needs its pilot, k1 rounds and >=1 final draw per item')
    fit = fit_mirt if fit_fn is None else fit_fn
    pilot = balanced_cold_pilot(M, n, k0, rng=rng)
    ones = np.ones(n, dtype=np.int64)
    observed = np.array([[draw_counts(sampler, pilot[m]),
                          *[draw_counts(sampler, ones) for _ in range(k1)]]
                         for m, sampler in enumerate(samples)])  # model x stage x item
    prefixes = observed.cumsum(axis=1)
    full_s = prefixes[:, -1].astype(float)
    full_t = pilot.astype(float)+k1
    remaining = 1.-pilot/b
    estimates = observed[:, 0]/b
    squares = pilot/(b*b)
    weight_sums = pilot/b
    diagnostics = []; by_model = [[] for _ in samples]
    final_state = None

    def fitted_variances(s, t, state):
        fitted = fit(s, t, config, state, strict=strict)
        variance = np.asarray(fitted.predict_all()[1])
        if (variance.shape != (M, n) or not np.isfinite(variance).all()
                or np.any(variance < 0) or np.any(variance > .25+1e-12)):
            raise ValueError('Joint fit must return one variance in [0,.25] per model/item')
        diagnostics.append(fitted.diagnostics)
        return fitted, variance

    for m in range(M):
        # Never import a different target's state: it may contain this
        # target's yet-unrevealed answers, even if current counts are masked.
        state = None
        s = full_s.copy(); t = full_t.copy()
        for completed in range(k1):
            s[m] = prefixes[m, completed]; t[m] = pilot[m]+completed
            fitted, variance = fitted_variances(s, t, state)
            state = fitted.state
            planned = allocate(remaining[m]**2*variance[m],
                               budget-k0-n*completed, k1-completed+1)
            weight = remaining[m]/planned
            estimates[m] += weight*observed[m, completed+1]
            squares[m] += weight**2; weight_sums[m] += weight
            remaining[m] -= weight
            by_model[m].append(fitted.diagnostics)
        final_state = state

    fitted, variance = fitted_variances(full_s, full_t, final_state)
    unused = budget-k0-n*k1
    final_counts = np.array([allocate(remaining[m]**2*variance[m], unused)
                             for m in range(M)])
    final_weights = remaining/final_counts
    noise = []
    for m, sampler in enumerate(samples):
        success = draw_counts(sampler, final_counts[m])
        estimates[m] += final_weights[m]*success
        squares[m] += remaining[m]**2/final_counts[m]
        noise.append(estimate_variance(final_counts[m], success, squares[m], variance[m]))
        weight_sums[m] += remaining[m]
        full_s[m] += success
        by_model[m].append(fitted.diagnostics)
    results = tuple(EvaluationResult(estimates[m], pilot[m]+k1+final_counts[m],
                                    full_s[m].astype(np.int64), weight_sums[m],
                                    squares[m], fit_diagnostics=by_model[m],
                                    variance_estimate=noise[m])
                    for m in range(M))
    return MultiModelEvaluation(results, diagnostics,
                               tuple(m for m in range(M) for _ in range(k1)))
