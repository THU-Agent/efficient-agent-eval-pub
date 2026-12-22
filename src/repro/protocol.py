"""Released data, fixed split and paired random streams (Section 5.1)."""
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from ..allocation import _integer
from ..mirt import MIRTConfig
from ..sampling import sample

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs'
STUDIES = ('main', 'cost', 'cold', 'stages', 'posterior', 'breakdown', 'dimension', 'coverage')
WARM_BASELINES = {'main', 'dimension', 'cost', 'breakdown'}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def seed(*parts):
    return int(np.random.SeedSequence(parts).generate_state(1, dtype=np.uint64)[0])


@dataclass
class Task:
    id: int
    name: str
    successes: np.ndarray
    totals: np.ndarray

    @property
    def n_items(self):
        return self.successes.shape[1]

    def sampler(self, m, seed=0):
        return sample(self.successes[m], self.totals[m], seed=seed)


def load_counts(path):
    with path.open(newline='', encoding='utf-8') as stream:
        rows = csv.reader(stream)
        models = tuple(next(rows)[2:])
        groups = {}
        for task, item, *cells in rows:
            groups.setdefault(task, []).append([cell.split('/') for cell in cells])
    tasks = []
    for i, (name, rows) in enumerate(groups.items()):
        successes, totals = np.asarray(rows, dtype=float).T
        if np.any(totals != 200) or np.any((successes < 0) | (successes > totals)):
            raise ValueError(f'Invalid pass counts for {name}')
        tasks.append(Task(i, name, successes.copy('F'), totals.copy('F')))
    return tuple(tasks), models


class Split(NamedTuple):
    known: tuple
    test: tuple


class Panel(NamedTuple):
    environments: range
    responses: range
    stream: int

    def target_seed(self, task, m, es, rs):
        return seed(self.stream + 863, task.id, m, es, rs)

    def warm_inputs(self, task, envs, target, b, es, rs):
        """Draw b historical responses per source and item, excluding the target."""
        counts = np.full(task.n_items, b)
        history = [env.reset_responses(seed=seed(self.stream + 853, task.id, es, rs, m)).draw_counts(counts)
                   for m, env in envs.items() if m != target]
        pilot = np.random.SeedSequence([self.stream + 877, task.id, target, es, rs])
        return np.array(history), np.full_like(history, b), pilot

    def cold_inputs(self, task, models, es, rs):
        envs = [task.sampler(m).reset_responses(seed=self.target_seed(task, m, es, rs)) for m in models]
        return envs, seed(self.stream + 1701, task.id, es, rs)


@dataclass
class Plan:
    config: dict
    tasks: tuple
    models: tuple
    split: Split
    studies: tuple
    budgets: tuple
    smoke: bool
    data: Path

    @classmethod
    def load(cls, studies, *, budgets=None, smoke=False, data=ROOT / 'data'):
        cfg = read_json(CONFIG / 'protocol.json')
        for name, digest in cfg['sha256_lf'].items():
            if sha256((data / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest() != digest:
                raise ValueError(f'{name} differs from the released data version')
        tasks, models = load_counts(data / 'aggr.csv')
        split = Split(*(tuple(models.index(m) for m in cfg[key]) for key in ('train_models', 'test_models')))
        if sorted(split.known + split.test) != list(range(len(models))):
            raise ValueError('Invalid model split')
        available = cfg['budgets'][:1] if smoke else cfg['budgets']
        budgets = tuple(budgets or available)
        if not set(budgets) <= set(available) or tuple(sorted(set(budgets))) != budgets:
            raise ValueError(f'Choose distinct increasing budgets from {available}')
        return cls(cfg, tasks, models, split, studies, budgets, smoke, data)

    def __post_init__(self):
        train = self.config['train_datasets']
        self.train = tuple(t for t in self.tasks if t.name in train)
        self.test = tuple(t for t in self.tasks if t.name not in train)
        self.targets = self.split.test
        self.anchors = tuple(self.config['budgets'])
        self.cost_targets = tuple(self.config['cost_targets'])
        self.selection = self.config['selection'].copy()
        self.block_size = self.config['block_size']
        if self.smoke:
            self.train, self.test, self.targets = self.train[:1], self.test[:1], self.targets[:1]
            self.anchors, self.cost_targets = self.anchors[:2], self.cost_targets[:1]
            self.block_size = 1
            self.selection.update(dimensions=[8], k0=[32, 64], rounds=1, warm_paths=1,
                                  cold_paths=1, baseline_paths=2)

    def paths(self, ts=False):
        if self.smoke:
            return 4 if ts else 2
        return self.config['ts_paths' if ts else 'paths']

    def panel(self, phase, *, cold=False, ts=False):
        seeds = self.config['seeds']['cold' if cold else 'warm']
        paths, size = self.paths(ts), self.block_size
        if phase == 'development':
            paths = self.selection['cold_paths' if cold else 'warm_paths']
            size = min(4, paths)
        if paths % size:
            raise ValueError('Use complete Monte Carlo blocks')
        start = seeds[phase]
        return Panel(range(start, start + paths // size), range(start + 1000, start + 1000 + size),
                     seeds['stream'])

    def tokens(self):
        def rows(name):
            with (self.data / name).open(newline='', encoding='utf-8') as stream:
                header, *values = csv.reader(stream)
            if header[2:] != list(self.models):
                raise ValueError(f'Unexpected model columns in {name}')
            return values

        keys = [r[:2] for r in rows('aggr.csv')]
        tables = []
        for kind in ('input', 'output'):
            groups = {}
            for key, row in zip(keys, rows(f'mean_{kind}_tokens.csv'), strict=True):
                if key != row[:2]:
                    raise ValueError(f'Misaligned token costs at {key}')
                groups.setdefault(key[0], []).append(row[2:])
            tables.append({name: np.asarray(v, dtype=float).T.copy() for name, v in groups.items()})
        return tables


def validate_parameters(params, plan):
    if params.get('smoke') and not plan.smoke:
        raise ValueError('Smoke parameters cannot be used for a full run')
    MIRTConfig(**params['irt'])
    for setting in ('warm', 'cold') if 'cold' in plan.studies else ('warm',):
        group = params[setting]
        budgets = plan.anchors if setting == 'warm' and 'cost' in plan.studies else plan.budgets
        keys = ['hbn', 'en'] if setting == 'cold' or WARM_BASELINES.intersection(plan.studies) else []
        for b in budgets:
            k0, k1 = group['schedule'][str(b)]
            if _integer(k0, 'k0') > min(t.n_items for t in plan.tasks) or 2 * _integer(k1, 'k1') >= b:
                raise ValueError(f'Invalid {setting} schedule at b={b}')
            pairs = [group[key][str(b)] for key in keys]
            if setting == 'warm' and 'stages' in plan.studies:
                pairs.append(params['two_stage_irt'][str(b)])
            for pair in pairs:
                if _integer(pair['m'], 'm', 1) >= b or not 0 <= pair['weight'] <= 1:
                    raise ValueError(f'Invalid two-stage parameters at b={b}')
