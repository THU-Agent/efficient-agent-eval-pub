"""Shared backend for the two Bash entry points."""
import argparse
from datetime import datetime
from pathlib import Path
import re
import sys

from .costs import run_costs
from .evaluation import evaluate
from .execution import execution, prepare_run
from .files import write_json
from .protocol import CONFIG, STUDIES, Plan, read_json, validate_parameters
from .search import search
from .tables import export_tables, requested_tables, write_statistics


def main(mode, argv):
    parser = argparse.ArgumentParser(prog=f'bash scripts/{mode}.sh')
    parser.add_argument('--studies', nargs='+', choices=(*STUDIES, 'stats', 'all'), metavar='NAME',
                        help='main (default), cost, cold, stages, posterior, breakdown, dimension, coverage, stats, all')
    parser.add_argument('--smoke', action='store_true', help='Check the pipeline on a small real subset.')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--run-id', help='Reuse this folder under data/results to resume.')
    parser.add_argument('--budgets', nargs='+', type=int, help='Evaluation budgets. Search keeps all anchors.')
    parser.add_argument('--confirmation', action='store_true', help='Repeat on independent test paths.')
    if mode == 'search':
        parser.add_argument('--search-only', action='store_true', help='Save parameters without evaluation.')
    else:
        parser.add_argument('--parameters', type=Path, default=CONFIG / 'frozen.json')
    args = parser.parse_args(argv)
    run_id = args.run_id or datetime.now().strftime(f'{mode}-%Y%m%d-%H%M%S-%f')
    if args.workers < 1 or not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]*', run_id):
        parser.error('Use positive workers and a simple run ID')
    search_only = mode == 'search' and args.search_only
    requested = args.studies or (['all'] if search_only else ['main'])
    studies = tuple(s for s in STUDIES if s in requested or 'all' in requested)
    if not studies and mode == 'search':
        parser.error('Use frozen.sh --studies stats for dataset statistics')
    plan = Plan.load(studies, budgets=args.budgets, smoke=args.smoke)
    params = read_json(args.parameters) if mode == 'frozen' and studies else None
    output, metadata = prepare_run(plan, run_id, mode, params, args.confirmation, search_only, args.workers)
    print(f'{"Smoke test" if plan.smoke else "Output"}: {output}', flush=True)
    with execution(output, metadata) as mapper:
        write_statistics(plan, output)
        if not studies:
            return
        if mode == 'search':
            params = search(plan, mapper, output / 'selection')
        validate_parameters(params, plan)
        write_json(output / 'parameters.json', params)
        if search_only:
            return
        tables = list(requested_tables(plan))
        if tables:
            for phase in (('test', 'confirmation') if args.confirmation else ('test',)):
                blocks = evaluate(plan, params, phase, tables, mapper)
                export_tables(plan, tables, blocks, output if phase == 'test' else output / phase)
        if 'cost' in studies:
            run_costs(plan, params, mapper, output)


if __name__ == '__main__':
    if sys.argv[1:2] not in (['frozen'], ['search']):
        raise SystemExit('Use bash scripts/frozen.sh or bash scripts/search.sh')
    try:
        main(sys.argv[1], sys.argv[2:])
    except (ValueError, KeyError, FileNotFoundError) as exc:
        raise SystemExit(f'Cannot run study: {exc}') from exc
