"""Paired warm-start, cold-start, ablation and TS-Neyman response blocks."""
from collections import defaultdict

import numpy as np

from ..baseline import hbn, oracle, two_stage_neyman, uniform
from ..irt import evaluate_irt
from ..mirt import MIRTConfig, fit_mirt
from ..multi_irt import evaluate_multi_irt
from .posterior import posterior_variances
from .protocol import seed
from .ts_neyman import simulate_ts_trajectory
from .two_stage import stage_ablation

FIGURE_1 = MIRTConfig(d=4, s_alpha=2**-.5, s_beta=4., s_h=1.)
TS = 'TS-Neyman'
EN = '2-stage Neyman'
METHODS = ('Uniform', 'Oracle', 'HBN', EN, TS, 'MMNA')
STAGES = ('W/o stage 1', 'W/o stage 2', 'MMNA')
POSTERIOR = ('MMNA', 'Integrate eta', 'Integrate theta and eta')
DIMENSION = ('HBN', 'MMNA (d=4)', 'MMNA')


def baseline(name, env, p, b, group):
    if name == 'Uniform':
        return uniform(env, len(p), b)
    if name == 'Oracle':
        return oracle(env, p, b)
    method, key = {'HBN': (hbn, 'hbn'), EN: (two_stage_neyman, 'en')}[name]
    pair = group[key][str(b)]
    return method(env, len(p), b, pilot_per_item=pair['m'], pilot_weight=pair['weight'])


def observation(result, p, b, name):
    expected = b * len(p) + (64 if name == STAGES[1] else 0)
    if result.budget_used != expected:
        raise AssertionError(f'{name} used {result.budget_used} of {expected} calls')
    np.testing.assert_allclose(result.weight_sums, 1., rtol=0, atol=1e-12)
    uniform_variance = np.sum(p * (1 - p) / b) / len(p)**2
    risk = np.sum(result.weight_square_sums * p * (1 - p)) / len(p)**2 / uniform_variance
    error = result.estimate - p.mean()
    row = dict(normalized_mse=risk, error=error, calls=expected,
               failed_fits=sum(not d.converged for d in result.fit_diagnostics))
    if name in ('Uniform', 'MMNA'):
        radius = 1.96 * np.sqrt(result.variance_estimate)
        row.update(coverage=float(abs(error) <= radius), width=2 * radius)
    return row


def block_mean(setting, task, target, b, name, es, records):
    row = dict(setting=setting, task_id=task.id, target=target, b=b, method=name,
               block=es, paths=len(records))
    for key in records[0]:
        values = [r[key] for r in records]
        row[key] = sum(values) if key in ('integration_failures', 'failed_fits') else np.mean(values)
    return row


def warm_block(args):
    task, split, target, panel, es, b, names, params = args
    envs = {m: task.sampler(m) for m in split.known + split.test}
    p = envs[target].probabilities
    config = MIRTConfig(**params['irt'])
    k0, k1 = params['warm']['schedule'][str(b)]
    records = defaultdict(list)
    for rs in panel.responses:
        s, t, pilot = panel.warm_inputs(task, envs, target, b, es, rs)
        response_seed = panel.target_seed(task, target, es, rs)
        fits, moments = {}, {}

        # MAP and both integrals see identical pilot and full-round prefixes.
        # Only their predictable weights and final allocations can differ.
        def cached_fit(s, t, config, state=None, *, strict=False):
            key = (s.tobytes(), t.tobytes())
            if key not in fits:
                fits[key] = fit_mirt(s, t, config, state, strict=strict)
            return fits[key]

        def integrate(fit, s, t):
            key = id(fit)
            if key not in moments:
                moments[key] = posterior_variances(fit, s, t)
            return moments[key][POSTERIOR.index(name) - 1]

        for name in names:
            env = envs[target].reset_responses(seed=response_seed)
            if name in STAGES[:2]:
                pair = params['two_stage_irt'][str(b)] if name == STAGES[0] else None
                result = stage_ablation((s, t), env, config, b, pair=pair, rng=pilot)
            elif name in POSTERIOR:
                result = evaluate_irt(s, t, env, b=b, config=config, k0=k0, k1=k1, rng=pilot,
                                      fit_fn=cached_fit if POSTERIOR[1] in names else None,
                                      variance_estimator=None if name == 'MMNA' else integrate)
            elif name == DIMENSION[1]:
                result = evaluate_irt(s, t, env, b=b, config=FIGURE_1, k0=k0, k1=k1, rng=pilot)
            else:
                result = baseline(name, env, p, b, params['warm'])
            row = observation(result, p, b, name)
            if name in POSTERIOR[1:]:
                row['integration_failures'] = sum(v[2] for v in moments.values())
            records[name].append(row)
    return [block_mean('warm', task, target, b, name, es, rows) for name, rows in records.items()]


def cold_block(args):
    task, panel, es, b, params = args
    config = MIRTConfig(**params['irt'])
    models = range(len(task.successes))
    k0, k1 = params['cold']['schedule'][str(b)]
    records = defaultdict(list)
    for rs in panel.responses:
        envs, rng = panel.cold_inputs(task, models, es, rs)
        joint = evaluate_multi_irt(envs, task.n_items, b=b, config=config,
                                   k0=k0, k1=k1, rng=rng)
        for m, env in enumerate(envs):
            p = env.probabilities
            records[m, 'MMNA'].append(observation(joint.models[m], p, b, 'MMNA'))
            for name in METHODS[:4]:
                env.reset_responses(seed=panel.target_seed(task, m, es, rs))
                result = baseline(name, env, p, b, params['cold'])
                records[m, name].append(observation(result, p, b, name))
    return [block_mean('cold', task, m, b, name, es, rows) for (m, name), rows in records.items()]


def ts_block(args):
    setting, task, target, panel, es, budgets = args
    p = task.successes[target] / task.totals[target]
    calls = np.array(budgets) * task.n_items
    uv = (p @ (1 - p)) / (task.n_items * calls)
    values = []
    for rs in panel.responses:
        curve = simulate_ts_trajectory(
            task.successes[target], task.totals[target], calls,
            response_seed=panel.target_seed(task, target, es, rs),
            allocation_seed=seed(panel.stream + 911, task.id, target, es, rs))
        values.append(curve[:, :2])
    errors, mse = np.mean(values, axis=0).T
    return [dict(setting=setting, task_id=task.id, target=target, b=b, method=TS,
                 block=es, paths=len(values), normalized_mse=float(mse[i] / uv[i]),
                 error=float(errors[i]), calls=int(calls[i]), failed_fits=0)
            for i, b in enumerate(budgets)]


def evaluate(plan, params, phase, tables, mapper):
    """Compute each requested cell once, even when several paper tables share it."""
    requests = defaultdict(set)
    for table in tables:
        for tid, m in table.profiles:
            requests[table.setting, tid, m, table.b].update(table.methods)
    warm = plan.panel(phase)
    cold = plan.panel(phase, cold=True)
    warm_jobs, cold_pairs, ts_budgets = [], set(), defaultdict(list)
    for (setting, tid, m, b), names in requests.items():
        task = plan.tasks[tid]
        if TS in names:
            ts_budgets[setting, tid, m].append(b)
        if setting == 'warm':
            warm_jobs.extend((task, plan.split, m, warm, es, b, sorted(names - {TS}), params)
                             for es in warm.environments)
        else:
            cold_pairs.add((tid, b))

    cold_jobs = [(plan.tasks[tid], cold, es, b, params)
                 for tid, b in sorted(cold_pairs) for es in cold.environments]

    ts_jobs = []
    for (setting, tid, m), budgets in ts_budgets.items():
        panel = plan.panel(phase, cold=setting == 'cold', ts=True)
        ts_jobs.extend((setting, plan.tasks[tid], m, panel, es, sorted(budgets))
                       for es in panel.environments)
    for fn, jobs in ((warm_block, warm_jobs), (cold_block, cold_jobs), (ts_block, ts_jobs)):
        if jobs:
            for block in mapper(fn, jobs):
                yield from block
