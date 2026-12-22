"""Bounded parallelism, deterministic ordering and resumable job results."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from hashlib import sha256
import json
import pickle
import platform
import sqlite3
import time

import numba
import numpy as np
import scipy

from .files import encode, write_json
from .protocol import ROOT, read_json


def prepare_run(plan, run_id, mode, parameters, confirmation, search_only, workers):
    sources = [ROOT / 'requirements.txt', *sorted((ROOT / 'scripts').glob('*.sh')),
               *sorted((ROOT / 'src').rglob('*.py'))]
    files = {str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest() for path in sources}
    protocol = dict(mode=mode, smoke=plan.smoke, studies=plan.studies, budgets=plan.budgets,
                    confirmation=confirmation, search_only=search_only, config=plan.config,
                    selection=plan.selection, anchors=plan.anchors, cost_targets=plan.cost_targets,
                    paths=plan.paths(), ts_paths=plan.paths(ts=True), block_size=plan.block_size,
                    train_tasks=[t.name for t in plan.train], test_tasks=[t.name for t in plan.test],
                    warm_targets=[plan.models[m] for m in plan.targets], parameters=parameters,
                    versions=dict(python=platform.python_version(), numpy=np.__version__,
                                  scipy=scipy.__version__, numba=numba.__version__), sources=files)
    digest = sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    output = ROOT / 'data' / 'results' / run_id
    run = ROOT / 'experiment' / f'paper_{digest[:12]}' / run_id
    manifest = output / 'run.json'
    if output.exists():
        if not manifest.is_file() or read_json(manifest)['digest'] != digest:
            raise ValueError('This run ID has different inputs, code or settings. Choose another --run-id.')
    else:
        output.mkdir(parents=True)
        for path in sources:
            copy = run / 'code' / path.relative_to(ROOT)
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_bytes(path.read_bytes())
        write_json(run.parent / 'protocol.yaml', protocol)
    metadata = dict(digest=digest, run_id=run_id, workers=workers,
                    experiment=str(run.relative_to(ROOT)), **protocol)
    return output, metadata


def _timed_job(fn, args):
    start = time.process_time()
    result = fn(args)
    return result, time.process_time() - start


class JobMap:
    """Persist only JSON results. Pickle is used solely to fingerprint local job inputs."""

    def __init__(self, pool, db):
        self.pool = pool
        self.db = db
        db.execute('CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, result TEXT, cpu REAL)')

    def __call__(self, fn, jobs):
        results, pending = [], {}
        for args in jobs:
            key = sha256(pickle.dumps((fn.__module__, fn.__name__, args), protocol=5)).hexdigest()
            cached = self.db.execute('SELECT result FROM jobs WHERE id = ?', (key,)).fetchone()
            if cached:
                results.append(json.loads(cached[0]))
            else:
                pending[self.pool.submit(_timed_job, fn, args)] = len(results), key
                results.append(None)
        name = fn.__name__.strip('_')
        total = len(results)
        if not total:
            return []
        done = total - len(pending)
        print(f'{name}: {done}/{total} cached', flush=True)
        last = time.monotonic()
        for future in as_completed(pending):
            index, key = pending[future]
            value, cpu = future.result()
            results[index] = value
            payload = json.dumps(value, default=encode, allow_nan=False)
            self.db.execute('INSERT OR REPLACE INTO jobs VALUES (?, ?, ?)', (key, payload, cpu))
            done += 1
            if done % 16 == 0 or done == total or time.monotonic() - last >= 30:
                self.db.commit()
            if done == total or time.monotonic() - last >= 30:
                print(f'{name}: {done}/{total} complete', flush=True)
                last = time.monotonic()
        return results


@contextmanager
def execution(output, metadata):
    start = time.monotonic()
    metadata['state'] = 'running'
    write_json(output / 'run.json', metadata)
    db = sqlite3.connect(output / 'checkpoint.sqlite')
    try:
        with ProcessPoolExecutor(metadata['workers']) as pool:
            yield JobMap(pool, db)
        metadata['state'] = 'complete'
    except BaseException as exc:
        metadata.update(state='interrupted', reason=str(exc))
        raise
    finally:
        db.commit()
        metadata['jobs'], metadata['worker_cpu_seconds'] = db.execute(
            'SELECT COUNT(*), COALESCE(SUM(cpu), 0) FROM jobs').fetchone()
        db.close()
        metadata['last_invocation_seconds'] = time.monotonic() - start
        write_json(output / 'run.json', metadata)
