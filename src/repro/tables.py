"""Map the paper's tables to cohorts, then aggregate aligned simulation blocks."""
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import product

import numpy as np

from .dataset_statistics import dataset_statistics
from .evaluation import DIMENSION, METHODS, POSTERIOR, STAGES, TS
from .files import write_csv


@dataclass(frozen=True)
class Table:
    name: str
    b: int
    profiles: tuple
    methods: tuple
    setting: str = 'warm'
    labels: dict = field(default_factory=dict)


def requested_tables(plan):
    tests = tuple(t.id for t in plan.test)
    tasks = tuple(t.id for t in plan.train + plan.test)
    models = range(len(plan.models))
    heldout = tuple(product(tests, plan.targets))
    for b in plan.budgets:
        for name, methods in (('main', METHODS), ('stages', STAGES),
                              ('posterior', POSTERIOR), ('dimension', DIMENSION)):
            if name in plan.studies:
                yield Table(name, b, heldout, methods)
        if 'cold' in plan.studies:
            yield Table('cold', b, tuple(product(tests, models)), METHODS, 'cold')
        if 'coverage' in plan.studies:
            yield Table('coverage', b, tuple(product(tasks, models)), ('Uniform', 'MMNA'))
    if 'breakdown' in plan.studies:
        # Tables 16 and 17 vary only one axis. The other axis stays held out.
        for tid in sorted(tasks):
            labels = dict(dataset=plan.tasks[tid].name, training=tid not in tests)
            yield Table('by_dataset', 8, tuple(product([tid], plan.targets)), METHODS, labels=labels)
        for m in models:
            labels = dict(model=plan.models[m], training=m in plan.split.known)
            yield Table('by_model', 8, tuple(product(tests, [m])), METHODS, labels=labels)


def write_statistics(plan, output):
    rates, variances = dataset_statistics(plan.tasks, plan.models)
    write_csv(output / 'mean_pass_rates.csv', rates)
    write_csv(output / 'mean_item_variances.csv', variances)


def mean_se(values):
    values = np.asarray(values)
    if not np.isfinite(values).all() or len(values) < 2:
        raise ValueError('Need at least two finite block means')
    return float(values.mean()), float(values.std(ddof=1) / np.sqrt(len(values)))


def export_tables(plan, tables, blocks, output):
    groups = defaultdict(list)
    for row in blocks:
        groups[row['setting'], row['task_id'], row['target'], row['b'], row['method']].append(row)

    profiles = []
    for key, rows in sorted(groups.items()):
        setting, tid, m, b, name = key
        rows.sort(key=lambda r: r['block'])
        paths = plan.paths(name == TS)
        if (len(set(r['block'] for r in rows)) * plan.block_size != paths
                or sum(r['paths'] for r in rows) != paths):
            raise ValueError(f'Incomplete or duplicated block for {key}')
        mean, se = mean_se([r['normalized_mse'] for r in rows])
        if name == 'Uniform' and abs(mean - 1.) > 1e-12:
            raise ValueError('Uniform must have unit normalized MSE')
        profiles.append(dict(setting=setting, dataset=plan.tasks[tid].name,
                             model=plan.models[m], b=b, method=name, paths=paths,
                             normalized_mse=mean, mcse=se, calls_per_path=int(rows[0]['calls']),
                             mean_error=np.mean([r['error'] for r in rows]),
                             failed_fits=sum(r['failed_fits'] for r in rows),
                             integration_failures=sum(r.get('integration_failures', 0) for r in rows)))
    write_csv(output / 'profiles.csv', profiles)

    summaries = defaultdict(list)
    for table in tables:
        for name in table.methods:
            cells = [groups[table.setting, tid, m, table.b, name] for tid, m in table.profiles]
            if not all(cells):
                raise ValueError(f'Missing {name} for {table.name} at b={table.b}')
            # Models in cold start share observations. Average each block across
            # profiles first, keeping this dependence in the Monte Carlo SE.
            row = dict(b=table.b, **table.labels, method=name, profiles=len(cells),
                       paths_per_profile=plan.paths(name == TS))
            if table.name == 'coverage':
                coverage = np.mean([[r['coverage'] for r in block] for block in cells])
                width = np.mean([[r['width'] for r in block] for block in cells])
                row.update(coverage_percent=100 * coverage, mean_width=width)
                if name == 'Uniform':
                    uniform_width = width
                row['width_reduction_percent'] = 100 * (1 - width / uniform_width)
            else:
                values = np.array([[r['normalized_mse'] for r in block] for block in cells])
                row['normalized_mse'], row['mcse'] = mean_se(values.mean(axis=0))
            summaries[table.name].append(row)
    for name, rows in summaries.items():
        write_csv(output / f'{name}.csv', rows)
