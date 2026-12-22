"""Run from the repository root: python -m examples.terminal_bench_v4_1.sampler."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess

from efficient_eval import base_sampler, evaluate, mmna_solver

from .model import presets, select_models


assets_dir = Path(__file__).resolve().parent / 'assets'
dataset = json.loads((assets_dir / 'sources.json').read_text(encoding='utf-8'))['dataset']


def read_reward(path, question):
    trial = json.loads(path.read_text(encoding='utf-8'))
    if trial.get('task_name', '').removeprefix('terminal-bench/') != question:
        raise ValueError(f'Unexpected task in {path}')
    error = trial.get('exception_info')
    # Agent timeouts still have a verifier result. Infrastructure/API errors are not failures.
    valid_error = error and error.get('exception_type') in {
        'AgentTimeoutError', 'ContextWindowExceededError', 'OutputTokenExceededError',
        'ContextLengthExceededError', 'OutputLengthExceededError', 'NonZeroAgentExitCodeError',
        'AgentSafetyRefusalError', 'ContentPolicyViolationError',
    }
    if not trial.get('finished_at') or trial.get('reward_valid') is False or (error and not valid_error):
        reason = (f'{error.get("exception_type")}: {error.get("exception_message", "")}'
                  if error else 'missing or invalid verifier reward')
        raise RuntimeError(f'Unscored Harbor trial ({reason}); inspect {path}')
    reward = (trial.get('verifier_result') or {}).get('rewards') or {}
    value = reward.get('reward')
    if not isinstance(value, (int, float)) or value not in (0, 1):
        raise ValueError(f'Expected a binary verifier reward in {path}')
    return int(value)


class terminal_bench_sampler(base_sampler):
    def __init__(self, models, *, environment='modal', max_workers=4,
                 trajectory_path='data/terminal_bench_v4.1/trajectories'):
        super().__init__(max_workers=max_workers, trajectory_path=trajectory_path)
        if not models or any(not name or name in ('.', '..') or
                             any(c in name for c in '/\\\x00') for name in models):
            raise ValueError('Model aliases must be single directory names')
        self.models = deepcopy(models)
        self.environment = environment

    def sample_single(self, model, question, id):
        if question not in dataset['tasks']:
            raise ValueError(f'Unknown Terminal-Bench 4.1 task: {question}')
        if type(id) is not int or id < 0:
            raise ValueError('Sample ID must be a nonnegative integer')
        directory = (self.trajectory_path / model / question / str(id)).resolve()
        config = dict(
            schema_version=2, job_name='trial', jobs_dir=str(directory),
            n_samples=1, n_concurrent_trials=1, retry=dict(max_retries=0),
            agents=[self.models[model]], environment=dict(type=self.environment),
            datasets=[dict(name=dataset['name'], ref=dataset['ref'],
                           task_names=['terminal-bench/' + question])],
        )
        directory.mkdir(parents=True, exist_ok=True)
        request = directory / 'request.json'
        if request.exists():
            if json.loads(request.read_text(encoding='utf-8')) != config:
                raise ValueError('Trial configuration changed; use a new output directory')
        else:
            request.write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
        results = list((directory / 'trial').glob('*/result.json'))
        if not results:
            # No shell interpolation; one subprocess per draw, bounded by base_sampler.
            with (directory / 'harbor.log').open('a', encoding='utf-8') as log:
                subprocess.run(['harbor', 'run', '-c', str(request)],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            results = list((directory / 'trial').glob('*/result.json'))
        if len(results) != 1:
            raise RuntimeError(f'Expected one trial; inspect {directory / "harbor.log"}')
        return read_reward(results[0], question)


def run(names=('deepseek-chat',), budget=4, environment='modal', max_workers=4,
        output_dir='data/terminal_bench_v4.1', num_questions=None):
    questions = sorted(dataset['tasks'])
    if num_questions is not None:
        if type(num_questions) is not int or not 1 <= num_questions <= len(questions):
            raise ValueError(f'num_questions must be an integer between 1 and {len(questions)}')
        questions = questions[:num_questions]
    output_dir = Path(output_dir)
    models = select_models(names)
    sampler = terminal_bench_sampler(models, environment=environment, max_workers=max_workers,
                                     trajectory_path=output_dir / 'trajectories')
    history = assets_dir / 'histories.json'
    return evaluate(
        questions=questions, models=list(models), sampler=sampler,
        solver=mmna_solver(rng=42), budget=budget,
        histories=history if history.is_file() else None,
        save_history_to=output_dir / 'histories.json',
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=presets, default=['deepseek-chat'])
    parser.add_argument('--budget', type=int, default=4, help='New trials per task on average')
    parser.add_argument('--num-questions', type=int,
                        help='Evaluate the first N tasks sorted by name (default: all)')
    parser.add_argument('--environment', default='modal', help='Harbor environment (default: modal)')
    parser.add_argument('--max-workers', type=int, default=4)
    parser.add_argument('--output-dir', default='data/terminal_bench_v4.1')
    args = parser.parse_args()
    result = run(args.models, args.budget, args.environment, args.max_workers, args.output_dir,
                 num_questions=args.num_questions)
    for model, score in result.models.items():
        print(f'{model}: mean={score.mean:.4f}, ci_radius={score.ci_radius:.4f}, '
              f'total_samples={score.total_samples}')
