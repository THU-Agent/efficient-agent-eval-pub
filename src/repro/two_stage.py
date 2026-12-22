"""Fixed-weight two-stage baselines (C.2) and one-fit IRT ablations (Table 4)."""
from itertools import product

import numpy as np

from .._sampling import EvaluationResult
from ..allocation import allocate
from ..baseline import hbn_variance
from ..mirt import fit_mirt
from .files import write_csv, write_json
from .protocol import WARM_BASELINES, seed


def pilot_variance(method, observed, m):
    if method == 'hbn':
        return hbn_variance(observed, m)
    return observed * (m - observed) / (m * (m + 1))


def _baseline_block(args):
    task, target, budgets, base_seed, start, size = args
    env = task.sampler(target)
    p, n = env.probabilities, task.n_items
    v = p * (1 - p)
    costs = [np.empty((size, 2, b-1)) for b in budgets]
    for i in range(size):
        env.reset_responses(seed=seed(base_seed, task.id, target, start + i))
        observed = np.zeros(n, dtype=int)
        for m in range(1, max(budgets)):
            observed += env.draw_counts(np.ones(n, dtype=int))
            for j, method in enumerate(('hbn', 'en')):
                var = pilot_variance(method, observed, m)
                for b, rows in zip(budgets, costs):
                    if m < b:
                        counts = allocate(var, n * (b - m))
                        rows[i, j, m-1] = np.sum(v / counts) / n**2
    return task.id, target, v.sum() / n**2, [c.mean(axis=0) for c in costs]


def select_baselines(plan, mapper, output, params):
    """Tune on independent test-cohort paths, as specified in Section 5.1.3."""
    targets = {}
    if WARM_BASELINES.intersection(plan.studies):
        targets['warm'] = plan.targets
    if 'cold' in plan.studies:
        targets['cold'] = range(len(plan.models))
    paths, size = plan.selection['baseline_paths'], plan.block_size
    jobs = ((task, m, plan.anchors, plan.config['seeds']['baseline_selection'], start, size)
            for task, m, start in product(plan.test, targets.get('cold', plan.targets), range(0, paths, size)))
    profiles = {}
    for tid, m, a, costs in mapper(_baseline_block, jobs):
        _, sums = profiles.setdefault((tid, m), (a, {b: 0. for b in plan.anchors}))
        for b, c in zip(plan.anchors, costs):
            sums[b] += np.asarray(c) * size / paths

    for setting, models in targets.items():
        group = params.setdefault(setting, {})
        a, costs = zip(*(profiles[t.id, m] for t, m in product(plan.test, models)))
        audit = {}
        for j, method in enumerate(('hbn', 'en')):
            group[method], audit[method] = {}, {}
            for b in plan.anchors:
                # Minimize w² A/m + (1-w)² C_m analytically at each m.
                ms = np.arange(1, b)
                final = np.array([c[b][j] for c in costs])
                if setting == 'warm':
                    final = final / np.asarray(a)[:, None]
                pilot = (1. if setting == 'warm' else np.mean(a)) / ms
                final = final.mean(axis=0)
                weights = final / (pilot + final)
                risks = pilot * final / (pilot + final) * (b if setting == 'warm' else 1.)
                i = int(risks.argmin())
                group[method][str(b)] = dict(m=i + 1, weight=weights[i])
                audit[method][b] = dict(m=ms, weight=weights, risk=risks)
        write_json(output / f'{setting}_baseline_scores.json', audit)


def _fit(history, successes, counts, config):
    s, t = history
    return fit_mirt(np.vstack((s, successes)), np.vstack((t, counts)), config)


def stage_ablation(history, env, config, b, *, pair=None, rng=None):
    n = env.n_items
    if pair is None:
        # Without stage 2 the 64 extra calibration draws have zero weight.
        pilot = np.zeros(n, dtype=int)
        pilot[np.random.default_rng(rng).permutation(n)[:64]] = 1
        weight, budget = 0., b * n
    else:
        pilot = np.full(n, pair['m'])
        weight, budget = pair['weight'], (b - pair['m']) * n
    observed = env.draw_counts(pilot)
    fit = _fit(history, observed, pilot, config)
    counts = allocate(fit.variances, budget)
    final = env.draw_counts(counts)
    estimates = (1 - weight) * final / counts
    squares = (1 - weight)**2 / counts
    if pair is not None:
        estimates += weight * observed / pilot
        squares += weight**2 / pilot
    return EvaluationResult(estimates, pilot + counts, observed + final, np.ones(n), squares,
                            fit_diagnostics=[fit.diagnostics])


def _ablation_path(args):
    task, models, panel, config, b, target, es, rs = args
    envs = {m: task.sampler(m) for m in models}
    s, t, _ = panel.warm_inputs(task, envs, target, b, es, rs)
    env = envs[target].reset_responses(seed=panel.target_seed(task, target, es, rs))
    p, n = env.probabilities, task.n_items
    v = p * (1 - p)
    observed = np.zeros(n, dtype=int)
    costs = []
    for m in range(1, b):
        observed += env.draw_counts(np.ones(n, dtype=int))
        fit = _fit((s, t), observed, np.full(n, m), config)
        counts = allocate(fit.variances, n * (b - m))
        costs.append(np.sum(v / counts) / n**2)
    return np.array(costs) / (v.sum() / n**2)


def select_ablation(plan, config, mapper, output):
    panel, models = plan.panel('development'), plan.split.known
    params = {}
    for b in plan.anchors:
        jobs = ((task, models, panel, config, b, target, es, rs)
                for task, target, es, rs in product(plan.train, models, panel.environments, panel.responses))
        c = np.mean(mapper(_ablation_path, jobs), axis=0)
        w = np.arange(101) / 100
        risk = b * (w**2 / np.arange(1, b)[:, None] + (1 - w)**2 * c[:, None])
        i, j = np.unravel_index(risk.argmin(), risk.shape)
        params[str(b)] = dict(m=int(i + 1), weight=w[j])
        write_csv(output / f'two_stage_irt_b{b}.csv',
                  (dict(m=a+1, weight=w[k], R=risk[a, k], selected=(a, k) == (i, j))
                   for a, k in np.ndindex(risk.shape)))
    return params
