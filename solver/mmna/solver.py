"""Three-stage MMNA evaluation, configured through mmna_solver."""
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from numbers import Real

import numpy as np

from ...core import eval_result, history_record, model_result
from ...sampler import base_sampler
from ..base import base_solver
from ..uniform import uniform_solver
from .._utils import _integer, _identifiers, _merge_histories, _MAX_COUNT
from ._results import evaluation_result
from .allocation import allocate
from .model import irt_config, fit_irt

# Reference schedules at n=200; interpolate before observing data.
_SCHEDULES = ((4, 48, 1), (8, 48, 3), (16, 48, 7),
              (32, 48, 14), (64, 48, 26), (128, 96, 45))


def _schedule(n, budget, k0, k1, min_c=1):
    min_c = _integer(min_c, 'min_c', 1)
    assert n * min_c <= budget, 'budget must leave min_c final draws per question'
    b = budget / n
    anchors, pilots, rounds = np.asarray(_SCHEDULES, dtype=float).T
    default_k0 = int(np.floor(np.interp(b, anchors, pilots) * (n / 200)**(2/3) + .5))
    normalized_k1 = np.interp(b, anchors, (rounds + pilots / 200) / np.sqrt(anchors))
    if k1 is not None:
        k1 = _integer(k1, 'k1')
        assert n * (k1 + min_c) <= budget, 'k1 must leave min_c final draws per question'
    if k0 is None:
        k0 = min(default_k0, n, budget-n*((k1 or 0)+min_c))
    k0 = _integer(k0, 'k0')
    assert k0 <= n, 'k0 cannot exceed the number of questions'
    assert k0 + n * min_c <= budget, 'k0 must leave min_c final draws per question'
    if k1 is None:
        default_k1 = max(0, int(np.floor(normalized_k1 * np.sqrt(b) - k0 / n + .5)))
        k1 = min(default_k1, (budget-k0-n*min_c)//n)
    assert (k0 != 0) + k1 + min_c <= b, 'Require (k0 != 0) + k1 + min_c <= b'
    assert k0 + n * (k1 + min_c) <= budget, 'Pilot and adaptive rounds must leave min_c final draws per question'
    return k0, k1


def balanced_cold_pilot(n_models, n_items, k0, *, rng=None):
    """Select k0 distinct questions per model, balancing column coverage.

    Return a binary model-by-item matrix. Every row sums to k0, and each
    column sums to floor(M*k0/n) or ceil(M*k0/n). Model order and ties among
    equally covered questions are randomized before any response is read.
    This is not uniform sampling over all possible balanced binary matrices.
    """
    M = _integer(n_models, 'n_models', 1); n = _integer(n_items, 'n_items', 1)
    k0 = _integer(k0, 'k0')
    assert k0 <= n, 'k0 cannot exceed n_items: pilot questions must be distinct'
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


def _history_rows(totals, target, limit, temp, rng):
    """Keep the target and at most limit other models, in original row order.

    Selection uses mean counts over all current questions, including fixed
    prefixes. Gumbel ranking samples without replacement with weights
    proportional to mean_count**temp, without exponentiating large powers.
    """
    rows = np.arange(len(totals))
    if limit == -1:
        return rows
    if limit == 0:
        return rows[target:target+1]
    averages = totals.mean(axis=1)
    candidates = rows[(rows != target) & (averages > 0)]
    if len(candidates) > limit:
        noise = rng.gumbel(size=len(candidates))
        scale = max(1., abs(temp))
        scores = np.log(averages[candidates]) * (temp / scale) + noise / scale
        # Noise also breaks rounded score ties at extreme temperatures.
        order = np.lexsort((noise, scores))
        candidates = candidates[order[-limit:]]
    return np.sort(np.append(candidates, target))


@dataclass
class multi_model_evaluation:
    models: tuple[evaluation_result, ...]
    fit_diagnostics: list
    round_order: tuple[int, ...]

    @property
    def estimates(self):
        return np.array([r.estimate for r in self.models])

    @property
    def budgets_used(self):
        return np.array([r.budget_used for r in self.models], dtype=np.int64)


class mmna_solver(base_solver):
    """MMNA allocation with joint IRT fitting and predictable-weight estimation.

    Configuration belongs to the solver instance. Observations, weights and
    fitting warm starts are local to each solve, and to each target within it.
    history_models limits other models per target (None: config.d-1, -1: all,
    0: target only). Excess candidates are sampled without replacement with
    weights proportional to their mean counts**history_models_temp. Counts
    include old histories and this call's fixed prefixes on current questions.
    Each target keeps its selection for all fits; rng controls this and pilots.
    """
    def __init__(self, *, config: irt_config | None = None,
                 k0: int | None = None, k1: int | None = None,
                 history_models: int | None = None,
                 history_models_temp: float = 1., rng=None):
        config = irt_config() if config is None else config
        if not isinstance(config, irt_config):
            raise TypeError('config must be a irt_config')
        self.config = config
        self.k0 = None if k0 is None else _integer(k0, 'k0')
        self.k1 = None if k1 is None else _integer(k1, 'k1')
        self.history_models = (config.d-1 if history_models is None
                               else _integer(history_models, 'history_models', -1))
        temperature_error = 'history_models_temp must be a finite real number'
        assert (
            isinstance(history_models_temp, Real)
            and not isinstance(history_models_temp, (bool, np.bool_))
        ), temperature_error
        try:
            self.history_models_temp = float(history_models_temp)
        except OverflowError:
            raise AssertionError(temperature_error) from None
        assert np.isfinite(self.history_models_temp), temperature_error
        self.rng = rng

    def solve(self, questions: Sequence[str | int], models: Sequence[str],
              sampler: base_sampler, *, budget: int,
              histories: Iterable[history_record] | None = None,
              params: tuple[int | None, int | None] | tuple[int | None, int | None, int] | None = None) -> eval_result:
        """Estimate each model's equal-question mean using additional samples.

        budget is the average new sample count per question; allocate budget*n
        samples per model adaptively, independently of historical counts.
        Historical counts guide the fit and allocations, while the new score
        uses only this call's predictable-weight responses. Duplicate history
        rows are added; unrelated questions are preserved but excluded from
        fitting. history_models limits other models used for each target's
        fits, including other targets. All histories are preserved in the
        result, whether selected or not; pass them directly to a later call.

        params=(k0, k1, min_c) overrides settings for this call only. min_c is
        the positive minimum final-stage count per question; (k0, k1) uses 1.
        With params=None, use the constructor's settings and min_c=1. A None
        entry for k0 or k1 selects that stage using the default schedule.
        """
        if budget <= 3:
            return uniform_solver().solve(questions, models, sampler,
                                          budget=budget, histories=histories)
        questions = _identifiers(questions, 'questions')
        models = _identifiers(models, 'models')
        if not isinstance(sampler, base_sampler):
            raise TypeError('sampler must be a base_sampler instance')
        n = len(questions)
        budget = _integer(budget, 'budget', 1) * n
        assert budget <= _MAX_COUNT, 'budget exceeds the exact float64 integer range'
        min_c = 1
        if params is None:
            k0, k1 = self.k0, self.k1
        else:
            assert (
                isinstance(params, tuple)
                and len(params) in (2, 3)
            ), 'mmna_solver params must be a (k0, k1) or (k0, k1, min_c) tuple'
            k0, k1 = params[:2]
            if len(params) == 3:
                min_c = _integer(params[2], 'min_c', 1)
        k0, k1 = _schedule(n, budget, k0, k1, min_c)
        merged = _merge_histories(histories)
        question_ids = {q: i for i, q in enumerate(questions)}
        model_ids = {m: i for i, m in enumerate(models)}
        for (model, question), (total, _) in merged.items():
            if question in question_ids and total and model not in model_ids:
                model_ids[model] = len(model_ids)
        historical_s = np.zeros((len(model_ids), n), dtype=np.int64)
        historical_t = np.zeros_like(historical_s)
        for (model, question), (total, passed) in merged.items():
            if model in model_ids and question in question_ids:
                row, column = model_ids[model], question_ids[question]
                assert (
                    row >= len(models)
                    or total + budget <= _MAX_COUNT
                ), 'Historical plus new counts exceed the exact float64 integer range'
                historical_t[row, column] = total
                historical_s[row, column] = passed

        def draw_batch(counts):
            # Preserve individual round outcomes even though every prefix task can
            # be submitted at once. Do not combine equal (model, question) pairs.
            positions = np.argwhere(counts > 0)
            tasks = [(models[m], questions[q], int(counts[m, stage, q]))
                     for m, stage, q in positions]
            successes = np.zeros_like(counts)
            if not tasks:
                return successes
            returned = list(sampler.sample_batch(tasks))
            assert len(returned) == len(positions), 'sample_batch must return one success count per task'
            for position, value in zip(positions, returned):
                m, stage, q = position
                value = _integer(value, 'sample_batch success count')
                assert value <= counts[m, stage, q], 'sample_batch success count exceeds the requested count'
                successes[m, stage, q] = value
            return successes

        joint = self._evaluate_joint(
            draw_batch, len(models), n, budget=budget, pilot_weight=1./(budget/n),
            k0=k0, k1=k1, min_c=min_c,
            history_successes=historical_s, history_totals=historical_t,
            models=models, questions=questions,
        )
        results = {}
        for model, evaluated in zip(models, joint.models):
            allocations = {q: int(count) for q, count in zip(questions, evaluated.counts)}
            results[model] = model_result(evaluated.estimate, evaluated.ci_radius,
                                         evaluated.budget_used, allocations)
            for question, count, passed in zip(questions, evaluated.counts, evaluated.successes):
                old_total, old_passed = merged.get((model, question), (0, 0))
                merged[model, question] = (old_total+int(count), old_passed+int(passed))
        return eval_result(results, [(m, q, total, passed)
                                   for (m, q), (total, passed) in merged.items()])

    def _fit(self, successes, totals, state=None):
        return fit_irt(successes, totals, self.config, state)

    def _evaluate_joint(self, draw_batch, n_models, n_items, *, budget,
                        pilot_weight, k0, k1, min_c=1,
                        history_successes=None, history_totals=None,
                        models=None, questions=None):
        """Draw fixed prefixes, reveal each target safely, then freeze allocations.

        The first n_models history rows are targets; remaining rows are sources.
        Batch arrays have shape model x stage x question. Each target has its
        own fitting warm state so its future answers cannot enter its weights.
        Select other model rows from counts before drawing any responses, then
        retain that subset throughout the target's adaptive and final fits.
        """
        config = self.config
        rng = np.random.default_rng(self.rng)
        if not isinstance(config, irt_config):
            raise TypeError('config must be a irt_config')
        M = _integer(n_models, 'n_models', 1)
        n = _integer(n_items, 'n_items', 1)
        budget = _integer(budget, 'budget', n)
        k1 = _integer(k1, 'k1')
        k0 = _integer(k0, 'k0')
        min_c = _integer(min_c, 'min_c', 1)
        assert k0 <= n, 'k0 cannot exceed n_items: pilot questions must be distinct'
        assert (k0 != 0) + k1 + min_c <= budget / n, (
            'Require (k0 != 0) + k1 + min_c <= b'
        )
        assert k0 + n * (k1 + min_c) <= budget, (
            'Each model needs its pilot, k1 rounds and >=min_c final draws per item'
        )
        assert (
            np.isfinite(pilot_weight)
            and 0 < pilot_weight <= 1
        ), 'pilot_weight must be finite and in (0, 1]'
        if history_successes is None and history_totals is None:
            history_successes = np.zeros((M, n))
            history_totals = np.zeros((M, n))
        hs = np.asarray(history_successes, dtype=float)
        ht = np.asarray(history_totals, dtype=float)
        assert (
            hs.ndim == 2
            and hs.shape == ht.shape
            and hs.shape[0] >= M
            and hs.shape[1] == n
            and np.isfinite(hs + ht).all()
            and np.all(hs >= 0)
            and np.all(ht >= hs)
            and np.all(hs == np.floor(hs))
            and np.all(ht == np.floor(ht))
        ), 'Expected historical count matrices with target rows first'
        pilot = balanced_cold_pilot(M, n, k0, rng=rng)
        prefix_counts = np.ones((M, k1+1, n), dtype=np.int64)
        prefix_counts[:, 0] = pilot
        full_t = ht.copy(); full_t[:M] += pilot+k1
        selected_rows = [_history_rows(full_t, m, self.history_models,
                                       self.history_models_temp, rng) for m in range(M)]
        shared_fit = all(np.array_equal(rows, selected_rows[0]) for rows in selected_rows)
        observed = draw_batch(prefix_counts)  # model x stage x item
        prefixes = observed.cumsum(axis=1)
        full_s = hs.copy(); full_s[:M] += prefixes[:, -1]
        remaining = 1.-pilot*pilot_weight
        estimates = observed[:, 0]*pilot_weight
        squares = pilot*pilot_weight**2
        weight_sums = pilot*pilot_weight
        diagnostics = []; by_model = [[] for _ in range(M)]
        final_state = None
        variance = np.empty((M, n))

        def fitted_variances(s, t, state):
            fitted = self._fit(s, t, state)
            variance = np.asarray(fitted.predict_all()[1])
            assert (
                variance.shape == s.shape
                and np.isfinite(variance).all()
                and np.all(variance >= 0)
                and np.all(variance <= 0.25 + 1e-12)
            ), 'Joint fit must return one variance in [0,.25] per model/item'
            diagnostics.append(fitted.diagnostics)
            return fitted, variance

        for m in range(M):
            # Never import a different target's state: it may contain this
            # target's yet-unrevealed answers, even if current counts are masked.
            state = None
            rows = selected_rows[m]
            target = int(np.searchsorted(rows, m))
            s = full_s[rows].copy(); t = full_t[rows].copy()
            for completed in range(k1):
                s[target] = hs[m]+prefixes[m, completed]
                t[target] = ht[m]+pilot[m]+completed
                fitted, subset_variance = fitted_variances(s, t, state)
                state = fitted.state
                planned = allocate(remaining[m]**2*subset_variance[target],
                                   budget-k0-n*completed, k1-completed+min_c)
                weight = remaining[m]/planned
                estimates[m] += weight*observed[m, completed+1]
                squares[m] += weight**2; weight_sums[m] += weight
                remaining[m] -= weight
                by_model[m].append(fitted.diagnostics)
            final_state = state
            if not shared_fit:
                s[target] = full_s[m]; t[target] = full_t[m]
                fitted, subset_variance = fitted_variances(s, t, state)
                variance[m] = subset_variance[target]
                by_model[m].append(fitted.diagnostics)

        if shared_fit:
            # Identical subsets can share the fully revealed final fit. In
            # particular, history_models=-1 preserves the original joint path.
            rows = selected_rows[0]
            fitted, subset_variance = fitted_variances(full_s[rows], full_t[rows], final_state)
            variance[:] = subset_variance[np.searchsorted(rows, np.arange(M))]
            for m in range(M):
                by_model[m].append(fitted.diagnostics)
        unused = budget-k0-n*k1
        final_counts = np.array([allocate(remaining[m]**2*variance[m], unused, min_c)
                                 for m in range(M)])
        final_weights = remaining/final_counts
        final_successes = draw_batch(final_counts[:, None, :])[:, 0]
        # Only third-stage outcomes estimate response variance; singleton items
        # retain the IRT variance fitted before observing the third stage.
        item_variances = variance.copy()
        repeated = final_counts >= 2
        c = final_counts[repeated].astype(float)
        r = final_successes[repeated].astype(float)
        item_variances[repeated] = r*(c-r)/(c*(c-1))
        for m in range(M):
            success = final_successes[m]
            estimates[m] += final_weights[m]*success
            squares[m] += remaining[m]**2/final_counts[m]
            weight_sums[m] += remaining[m]
        results = tuple(evaluation_result(estimates[m], pilot[m]+k1+final_counts[m],
                                        prefixes[m, -1]+final_successes[m], weight_sums[m],
                                        squares[m], item_variances[m], fit_diagnostics=by_model[m])
                        for m in range(M))
        return multi_model_evaluation(results, diagnostics,
                                   tuple(m for m in range(M) for _ in range(k1)))
