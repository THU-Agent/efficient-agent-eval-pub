"""Table 8 grids, seeded scale proposals and joint schedule selection."""
from hashlib import sha256
from itertools import combinations, combinations_with_replacement, product
import json
import math
import random

import numpy as np

from ..mirt import MIRTConfig


def k1_grid(b):
    lo, hi = math.isqrt(b), (b - 1) // 2
    grid = np.geomspace(lo, hi, min(16, hi - lo + 1))
    return sorted({int(k + .5) for k in grid})


def best_schedule(scores):
    """Minimize mean risk over budgets with nondecreasing k0, then break ties by (k0,k1)."""
    budgets = sorted(scores)
    levels = sorted({a for grid in scores.values() for a, k in grid})
    # Given k0, the best k1 at each budget is independent of all other budgets.
    best = {}
    for b, grid in scores.items():
        for (a, k), risk in grid.items():
            if not math.isfinite(risk):
                raise ValueError('Nonfinite schedule score')
            best[b, a] = min(best.get((b, a), (math.inf,)), (risk, k))

    options = []
    for sequence in combinations_with_replacement(levels, len(budgets)):
        keys = list(zip(budgets, sequence))
        if all(key in best for key in keys):
            schedule = tuple((a, best[b, a][1]) for b, a in keys)
            options.append((sum(best[key][0] for key in keys) / len(keys), schedule))
    return dict(zip(budgets, min(options)[1]))


def initial_config(d):
    return MIRTConfig(d=d, s_alpha=float(f'{math.sqrt(d)/4:.15g}'), s_beta=1., s_h=.25)


def _probe_rng(center, step, iteration):
    # Preserve the original seed encoding so the sampled joint probes stay identical.
    def digest(fields):
        return sha256(json.dumps(fields, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

    model = dict(family='mean_mirt', d=center.d, sa=center.s_alpha, sb=center.s_beta,
                 sh=center.s_h, mt=0., ma=0., delta=0.)
    key = dict(base_seed=761017, center='mean_' + digest(model)[:20], arm='zero_mean',
               steps=dict(sa=step, sb=step, sh=step), round_id=iteration, mode='empirical')
    return random.Random(int(digest(key)[:16], 16))


def candidates(center, step, iteration):
    """Move one, two or three scales by up to two steps in log2 space."""
    rng = _probe_rng(center, step, iteration)
    shifts = (-2, -1, 1, 2)
    values = (center.s_alpha, center.s_beta, center.s_h)
    pool = {initial_config(center.d), center}

    def add(axes, offsets):
        scales = list(values)
        for i, offset in zip(axes, offsets):
            x = 2. ** (math.log2(values[i]) + offset * step)
            scales[i] = min(16., max(1/64, float(f'{x:.15g}')))
        pool.add(MIRTConfig(center.d, *scales))

    for axis, shift in product(range(3), shifts):
        add([axis], [shift])
    pairs = list(combinations(range(3), 2))
    offsets = list(product(shifts, repeat=2))
    chosen = [(pair, rng.choice(offsets)) for pair in pairs]
    remaining = [q for q in product(pairs, offsets) if q not in chosen]
    for pair, moves in chosen + rng.sample(remaining, 24 - len(chosen)):
        add(pair, moves)
    for moves in rng.sample(list(product(shifts, repeat=3)), 24):
        add(range(3), moves)
    return sorted(pool, key=MIRTConfig.arguments)
