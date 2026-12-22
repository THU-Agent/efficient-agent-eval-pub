"""Alternate the warm-start schedule and IRT scales, then freeze for testing."""
from collections import Counter
from dataclasses import asdict
from itertools import product

import numpy as np

from .files import write_csv, write_json
from .grid import best_schedule, candidates, initial_config, k1_grid
from .protocol import WARM_BASELINES
from .replay import cold_prefix, replay, variance_ratio, warm_prefix
from .two_stage import select_ablation, select_baselines


def _warm_scores(args):
    """Fit the longest prefix once per leave-one-out path on the training split."""
    task, models, panel, config, b, k0, rounds = args
    envs = {m: task.sampler(m) for m in models}
    n = task.n_items
    totals = np.zeros(len(rounds))
    paths = fits = failures = 0
    for es, m, rs in product(panel.environments, models, panel.responses):
        s, t, rng = panel.warm_inputs(task, envs, m, b, es, rs)
        env = envs[m].reset_responses(seed=panel.target_seed(task, m, es, rs))
        pilot, variances, diagnostics = warm_prefix((s, t), env, config, b, k0, max(rounds), rng)
        p = env.probabilities
        v = p * (1 - p)
        uniform = v.sum() / (n*n*b)
        for i, k1 in enumerate(rounds):
            _, squares = replay(pilot, variances[:k1+1], b*n)
            totals[i] += variance_ratio(squares, v, uniform)
        paths += 1
        fits += len(diagnostics)
        failures += sum(not fit.converged for fit in diagnostics)
    return totals / paths, dict(paths=paths, fits=fits, failed_fits=failures)


def select_warm(plan, mapper, output):
    panel = plan.panel('development')
    opts = plan.selection
    centers = {d: initial_config(d) for d in opts['dimensions']}
    current = centers[opts['initial_dimension']]
    steps = dict.fromkeys(centers, 1.)
    scores, diagnostics = {}, Counter()

    def evaluate(requests):
        pending = []
        for cfg, b, k0, rounds in requests:
            missing = tuple(k for k in rounds if (cfg, b, k0, k) not in scores)
            if missing:
                pending.append((cfg, b, k0, missing))
        jobs = ((task, plan.split.known, panel, *args) for args in pending for task in plan.train)
        results = iter(mapper(_warm_scores, jobs))
        for cfg, b, k0, rounds in pending:
            rows = []
            for task in plan.train:
                values, info = next(results)
                diagnostics.update(info)
                rows.append(values)
            for k1, score in zip(rounds, np.mean(rows, axis=0)):
                scores[cfg, b, k0, k1] = score

    for iteration in range(1, opts['rounds'] + 1):
        # Fix the prior and select k0, k1 jointly across budgets.
        evaluate((current, b, a, k1_grid(b)) for b, a in product(plan.anchors, opts['k0']))
        grid = {b: {(a, k): scores[current, b, a, k] for a, k in product(opts['k0'], k1_grid(b))}
                for b in plan.anchors}
        schedule = best_schedule(grid)
        save_schedule(output / f'warm_round_{iteration}_sampling.csv', grid, schedule)

        # Fix the schedule and compare scales on the same trajectories at every d.
        pools = {d: candidates(center, steps[d], iteration) for d, center in centers.items()}
        configs = [cfg for pool in pools.values() for cfg in pool]
        evaluate((cfg, b, a, (k,)) for cfg in configs for b, (a, k) in schedule.items())
        risks = {cfg: np.mean([scores[cfg, b, *pair] for b, pair in schedule.items()])
                 for cfg in configs}
        for d, pool in pools.items():
            winner = min(pool, key=risks.get)
            if risks[centers[d]] - risks[winner] < 1e-4:
                steps[d] = max(.125, steps[d] / 2)
            centers[d] = winner
        current = min(centers.values(), key=risks.get)
        write_csv(output / f'warm_round_{iteration}_irt.csv',
                  (dict(**asdict(cfg), normalized_mse=risks[cfg], selected=cfg == current)
                   for cfg in configs))

    write_json(output / 'warm_diagnostics.json', diagnostics)
    return current, {str(b): pair for b, pair in schedule.items()}


def save_schedule(path, grid, schedule):
    write_csv(path, (dict(b=b, k0=a, k1=k, variance_ratio=risk, selected=schedule[b] == (a, k))
                     for b, scores in grid.items() for (a, k), risk in sorted(scores.items())))


def _cold_scores(args):
    task, models, panel, es, rs, config, k0, k1, budgets = args
    envs, rng = panel.cold_inputs(task, models, es, rs)
    pilots, variances = cold_prefix(envs, config, k0, k1, rng)
    p = np.array([env.probabilities for env in envs])
    n = task.n_items
    risks = []
    for b in budgets:
        squares = [replay(a, v, n*b)[1] for a, v in zip(pilots, variances)]
        risks.append(np.mean(np.sum(squares * p * (1-p), axis=1) / n**2))
    return risks


def select_cold(plan, config, mapper, output):
    """Hold IRT fixed. Refine each k1 grid between the winning point's neighbors."""
    panel = plan.panel('development', cold=True)
    models = plan.split.known
    paths = list(product(plan.train, panel.environments, panel.responses))
    scores = {b: {} for b in plan.anchors}
    uniform = []
    for task in plan.train:
        p = task.successes[list(models)] / task.totals[list(models)]
        uniform.append((p * (1 - p)).mean() / task.n_items)

    def evaluate(grid):
        # Only identical (k0,k1) pairs have the same information in cold start.
        pairs = sorted(set().union(*grid.values()))
        budgets = {q: [b for b in grid if q in grid[b]] for q in pairs}
        jobs = ((task, models, panel, es, rs, config, *q, budgets[q])
                for q in pairs for task, es, rs in paths)
        results = iter(mapper(_cold_scores, jobs))
        for pair in pairs:
            means = np.mean([next(results) for _ in paths], axis=0)
            for b, risk in zip(budgets[pair], means):
                scores[b][pair] = risk * b / np.mean(uniform)

    k0s = plan.selection['k0']
    evaluate({b: set(product(k0s, k1_grid(b))) for b in scores})
    extra = {b: set() for b in scores}
    for b, a in product(scores, k0s):
        grid = k1_grid(b)
        i = min(range(len(grid)), key=lambda j: scores[b][a, grid[j]])
        lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
        extra[b].update((a, k) for k in range(lo, hi + 1) if (a, k) not in scores[b])
    evaluate(extra)
    schedule = best_schedule(scores)
    save_schedule(output / 'cold_scores.csv', scores, schedule)
    return {str(b): pair for b, pair in schedule.items()}


def search(plan, mapper, output):
    config, schedule = select_warm(plan, mapper, output)
    params = {'irt': asdict(config), 'warm': {'schedule': schedule}}
    if WARM_BASELINES.intersection(plan.studies) or 'cold' in plan.studies:
        select_baselines(plan, mapper, output, params)
    if 'cold' in plan.studies:
        params['cold']['schedule'] = select_cold(plan, config, mapper, output)
    if 'stages' in plan.studies:
        params['two_stage_irt'] = select_ablation(plan, config, mapper, output)
    if plan.smoke:
        params['smoke'] = True
    return params
