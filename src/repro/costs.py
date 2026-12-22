"""Equal-MSE token costs for Tables 2, 11 and 15."""
from collections import defaultdict
from functools import cache
from itertools import product
import math

import numpy as np
from numba import njit

from ..allocation import _allocate, allocate
from ..mirt import MIRTConfig
from .evaluation import EN, METHODS, TS
from .files import write_csv
from .protocol import seed
from .replay import replay, variance_ratio, warm_prefix
from .ts_neyman import simulate_ts_trajectory
from .two_stage import pilot_variance

WEIGHTS = np.array([[1., 1.], [1., 5.]])
PHASES = ('search', 'confirmation')


def interpolate_design(params, target):
    """Interpolate at the reference budget, then hold the design fixed."""
    group = params['warm']
    grid = sorted(map(int, group['schedule']))
    if not grid[0] <= target <= grid[-1]:
        raise ValueError('Cost targets must lie between the budget anchors')

    def interpolate(key, field):
        value = np.interp(target, grid, [group[key][str(b)][field] for b in grid])
        return value if field == 'weight' else math.floor(value + .5)

    stages = dict(k0=interpolate('schedule', 0), k1=interpolate('schedule', 1))
    baseline = {name: dict(m=interpolate(key, 'm'), weight=interpolate(key, 'weight'))
                for name, key in [('HBN', 'hbn'), (EN, 'en')]}
    return stages, baseline


def _crossing(risk, lower, reference, limit):
    """Find the first local crossing and check the coarse curve for upward steps."""
    if risk(lower) <= 1:
        return lower, []
    lo, hi = lower, min(limit, max(lower + 1, reference))
    while risk(hi) > 1:
        if hi == limit:
            return None, []
        hi = min(limit, math.ceil(1.5 * hi))
    grid = np.linspace(lower, hi, 9, dtype=int).tolist()
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if risk(mid) <= 1:
            hi = mid
        else:
            lo = mid
    calls = next(q for q in range(max(lower, hi - 8), hi + 1) if risk(q) <= 1)
    steps = np.diff([risk(q) for q in sorted(set(grid + [calls]))])
    return calls, steps


def _cost_row(name, b, v, ci, co, lower, limit, size, evaluate, ts_errors=None):
    """Choose the budget on search paths. Measure cost on independent paths."""
    n, reference = len(v), len(v) * b
    uv = v.sum() / (n * reference)
    b = float(b)

    @cache
    def risk(phase, calls):
        return evaluate(name, phase, calls, uv)[:, 0].mean()

    calls = repeated = reference
    steps = []
    if name != 'Uniform':
        calls, steps = _crossing(lambda q: risk(0, q), lower, reference, limit)
        repeated, _ = _crossing(lambda q: risk(1, q), lower, reference, limit)
        if calls is None or repeated is None:
            return dict(method=name, b_uniform=b, status='no_crossing',
                        reason=f'{name} does not reach the variance target by {limit} calls',
                        cap_queries=limit)

    ratios, inputs, outputs = evaluate(name, 1, calls, uv).T
    previous = calls - 1 if calls > lower else None
    ui, uo = np.full(n, b) @ ci, np.full(n, b) @ co
    total, weighted = inputs + outputs, inputs + 5 * outputs
    ut, uw = ui + uo, ui + 5 * uo
    rt, rw = (total / ut).mean(), (weighted / uw).mean()
    if ts_errors is None:
        blocks = np.column_stack((inputs, outputs)).reshape(-1, size, 2).mean(axis=1)
        se = (blocks @ WEIGHTS).std(axis=0, ddof=1) / np.sqrt(len(blocks))
    else:
        se = ts_errors[calls - lower]
    return dict(method=name, b_uniform=b, n_items=n, required_queries=calls, b_required=calls/n,
                call_ratio=calls/reference, input_tokens=inputs.mean(), output_tokens=outputs.mean(),
                total_tokens=total.mean(), weighted_tokens=weighted.mean(), total_ratio=rt,
                weighted_ratio=rw, input_weight=1., output_weight=5., uniform_input_tokens=ui,
                uniform_output_tokens=uo, uniform_total_tokens=ut, uniform_weighted_tokens=uw,
                uniform_variance=uv, search_variance_ratio=risk(0, calls),
                confirmation_variance_ratio=ratios.mean(), independent_b_required=repeated/n,
                at_feasibility_minimum=calls == lower, previous_queries=previous,
                previous_variance_ratio=risk(0, previous) if previous else None,
                coarse_nonmonotone_steps=sum(int(x > 1e-10) for x in steps),
                largest_coarse_upward_step=max([0., *steps]), status='ok',
                equivalent_budget=b*rt, weighted_equivalent_budget=b*rw,
                mcse=b*se[0]/ut, weighted_mcse=b*se[1]/uw)


def _prefixes(task, m, b, paths, base, config, stages, baseline):
    """All methods see the same target responses up to their pilot lengths."""
    counts = np.full(task.n_items, b)
    pilots = []
    fitted = {name: [] for name in ('MMNA', *baseline)}
    for i in range(paths):
        key = base, task.id, m, i
        history = np.array([task.sampler(j, seed(*key, 1, j)).draw_counts(counts)
                            for j in range(len(task.successes)) if j != m])
        target = seed(*key, 2, 0)
        env = task.sampler(m, target).reset_responses(seed=target)
        pilot, variances, _ = warm_prefix((history, np.full_like(history, b)), env, config, b,
                                          **stages, rng=seed(*key, 3, 0))
        pilots.append(pilot)
        fitted['MMNA'].append(variances)
        for name, pair in baseline.items():
            count = pair['m']
            observed = env.reset_responses(seed=target).draw_counts(np.full(task.n_items, count))
            var = pilot_variance('hbn' if name == 'HBN' else 'en', observed, count)
            fitted[name].append([var])
    return np.array(pilots), {name: np.array(rows) for name, rows in fitted.items()}


@njit(cache=True)
def _path_costs(pilots, predictions, calls, v, ci, co, uv, m, weight):
    paths, n = pilots.shape
    out = np.empty((paths, 3))
    for i in range(paths):
        if m:
            final = _allocate(predictions[i, 0], calls - n*m, 1)
            counts = final + m
            squares = weight**2/m + (1-weight)**2/final
        else:
            counts, squares = replay(pilots[i], predictions[i], calls)
        out[i, 0] = variance_ratio(squares, v, uv)
        out[i, 1] = np.sum(counts*ci)
        out[i, 2] = np.sum(counts*co)
    return out


def _variance_cost(args):
    task, m, ci, co, b, params, paths, size, seeds = args
    stages, baseline = interpolate_design(params, b)
    config = MIRTConfig(**params['irt'])
    panels = [_prefixes(task, m, b, paths, seeds['cost_' + phase], config, stages, baseline)
              for phase in PHASES]
    p, n = task.successes[m] / task.totals[m], task.n_items
    v = p * (1 - p)
    minimum = {'Uniform': n, 'Oracle': n, **{k: n*(a['m']+1) for k, a in baseline.items()},
               'MMNA': stages['k0'] + n*(stages['k1']+1)}

    def evaluate(name, phase, calls, uv):
        if name in ('Uniform', 'Oracle'):
            if name == 'Uniform':
                counts = np.full(n, calls // n)
                counts[:calls % n] += 1
            else:
                counts = allocate(v, calls)
            return np.tile([np.sum(v/counts)/(n*n*uv), counts @ ci, counts @ co], (paths, 1))
        pilots, fitted = panels[phase]
        pair = baseline.get(name, dict(m=0, weight=0.))
        return _path_costs(pilots, fitted[name], calls, v, ci, co, uv, **pair)

    return [_cost_row(name, b, v, ci, co, lower, 4*b*n, size, evaluate)
            for name, lower in minimum.items()]


def _ts_curve(task, m, ci, co, paths, size, base, limit):
    """Stream blocks into a mean curve and token SEs without saving all paths."""
    queries = np.arange(2 * task.n_items, limit + 1)
    mean = np.zeros((len(queries), 4))
    sum_squares = np.zeros((len(queries), 2))
    for block in range(1, paths // size + 1):
        values = np.zeros_like(mean)
        for i in range((block - 1) * size, block * size):
            curve = simulate_ts_trajectory(
                task.successes[m], task.totals[m], queries, response_seed=seed(base, task.id, m, i, 1),
                allocation_seed=seed(base, task.id, m, i, 2), input_tokens=ci, output_tokens=co)
            values += curve / size
        delta = values - mean
        mean += delta / block
        sum_squares += (delta[:, 2:] @ WEIGHTS)**2 * ((block - 1) / block)
    return mean[:, 1:], np.sqrt(sum_squares / (block * (block - 1)))


def _ts_cost(args):
    task, m, ci, co, targets, paths, size, seeds = args
    p = task.successes[m] / task.totals[m]
    lower, limit = 2*len(p), 4*max(targets)*len(p)
    curves = [_ts_curve(task, m, ci, co, paths, size, seeds['ts_cost_' + phase], limit)
              for phase in PHASES]

    def evaluate(name, phase, calls, uv):
        return curves[phase][0][calls - lower][None, :] / [uv, 1., 1.]

    return [_cost_row(TS, b, p*(1-p), ci, co, lower, limit, size, evaluate, curves[1][1])
            for b in targets]


def summarize_costs(rows, expected):
    groups = defaultdict(list)
    for row in rows:
        groups[row['b_uniform'], row['method']].append(row)
    for b, name in sorted(groups, key=lambda key: (key[0], METHODS.index(key[1]))):
        group = groups[b, name]
        if len(group) != expected or len({(r['dataset'], r['model']) for r in group}) != expected:
            raise ValueError('Incomplete or duplicated cost profiles')
        covered = sum(r['status'] == 'ok' for r in group)
        result = dict(b_uniform=b, method=name, profiles=expected, covered=covered,
                      status='ok' if covered == expected else 'incomplete')
        if covered == expected:
            for key in ('equivalent_budget', 'weighted_equivalent_budget', 'total_ratio',
                        'weighted_ratio', 'b_required', 'confirmation_variance_ratio'):
                result[key] = np.mean([r[key] for r in group])
            for key in ('mcse', 'weighted_mcse'):
                result[key] = np.linalg.norm([r[key] for r in group]) / expected
        yield result


def run_costs(plan, params, mapper, output):
    inputs, outputs = plan.tokens()
    profiles = [(task, m, inputs[task.name][m], outputs[task.name][m])
                for task, m in product(plan.test, plan.targets)]
    settings = plan.block_size, plan.config['seeds']
    variance_jobs = [(*profile, b, params, plan.paths(), *settings)
                     for b, profile in product(plan.cost_targets, profiles)]
    ts_jobs = [(*profile, plan.cost_targets, plan.paths(ts=True), *settings) for profile in profiles]
    rows = []
    for fn, jobs in ((_variance_cost, variance_jobs), (_ts_cost, ts_jobs)):
        for job, observations in zip(jobs, mapper(fn, jobs), strict=True):
            for row in observations:
                rows.append(dict(dataset=job[0].name, model=plan.models[job[1]], **row))
    write_csv(output / 'cost_profiles.csv', rows)
    write_csv(output / 'cost.csv', summarize_costs(rows, len(profiles)))
