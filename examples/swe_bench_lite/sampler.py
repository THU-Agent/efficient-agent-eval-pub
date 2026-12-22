"""Run from the repository root: python -m examples.swe_bench_lite.sampler."""
import argparse
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import re
import subprocess
import sys

from efficient_eval import base_sampler, evaluate, mmna_solver


dataset = 'princeton-nlp/SWE-bench_Lite'


class swe_bench_sampler(base_sampler):
    def __init__(self, models, *, max_workers=4, trajectory_path='data/swe_bench_lite/trajectories'):
        super().__init__(max_workers=max_workers, trajectory_path=trajectory_path)
        self.models = models

    def sample_single(self, model, question, id):
        from .model import prepare_model

        directory = (self.trajectory_path / model / question / str(id)).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        request = directory / 'request.yaml'  # JSON is also valid YAML.
        config, environment = prepare_model(self.models[model])
        if request.exists() and json.loads(request.read_text()) != config:
            raise ValueError('Model configuration changed; use a new output directory')
        request.write_text(json.dumps(config, indent=2) + '\n')
        result = directory / 'result.json'
        if result.exists():
            return int(json.loads(result.read_text())['resolved'])

        predictions = directory / 'preds.json'
        with (directory / 'run.log').open('a') as log:
            def run(*args):
                try:
                    subprocess.run([sys.executable, '-m', *args], cwd=directory,
                                   stdout=log, stderr=subprocess.STDOUT, check=True, env=environment)
                except subprocess.CalledProcessError as error:
                    raise RuntimeError(f'{args[0]} exited with code {error.returncode}; '
                                       f'inspect {directory / "run.log"}') from error

            if not predictions.exists():
                run('minisweagent.run.benchmarks.swebench', '--subset', dataset,
                    '--split', 'test', '--filter', '^' + re.escape(question) + '$',
                    '--workers', '1', '--output', str(directory),
                    '-c', 'swebench.yaml', '-c', str(request))
            trajectory = directory / question / f'{question}.traj.json'
            if not trajectory.exists():
                raise RuntimeError(f'Agent did not produce a trajectory; inspect {directory / "run.log"}')
            status = json.loads(trajectory.read_text())['info']['exit_status']
            if status not in {'Submitted', 'LimitsExceeded', 'TimeExceeded', 'RepeatedFormatError'}:
                raise RuntimeError(f'Unscored agent error ({status}); inspect {trajectory}')
            prediction = json.loads(predictions.read_text())[question]
            patch = prediction['model_patch']
            if not isinstance(patch, str):
                raise ValueError(f'Missing patch in {predictions}')
            resolved = False
            if patch.strip():
                # A unique run ID also keeps concurrent Docker container names distinct.
                run_id = sha256(str(directory).encode()).hexdigest()[:16]
                prediction_file = directory / 'prediction.json'
                prediction_file.write_text(json.dumps([
                    dict(instance_id=question, model_name_or_path='agent', model_patch=patch)]))
                run('swebench.harness.run_evaluation', '--dataset_name', dataset,
                    '--split', 'test', '--instance_ids', question,
                    '--predictions_path', str(prediction_file), '--run_id', run_id,
                    '--max_workers', '1', '--cache_level', 'instance')
                logs = directory / 'logs' / 'run_evaluation' / run_id / 'agent' / question
                report = logs / 'report.json'
                if report.exists():
                    resolved = json.loads(report.read_text())[question]['resolved']
                elif not (logs / 'run_instance.log').exists() or '>>>>> Patch Apply Failed' not in (
                        logs / 'run_instance.log').read_text():
                    raise RuntimeError(f'Missing verifier result; inspect {directory / "run.log"}')
        if type(resolved) is not bool:
            raise ValueError(f'Expected a boolean resolved result in {directory}')
        result.write_text(json.dumps(dict(resolved=resolved)) + '\n')
        return int(resolved)


def run(names=None, budget=4, max_workers=4,
        output_dir='data/swe_bench_lite', num_questions=None):
    missing = [name for name in ('minisweagent', 'swebench') if find_spec(name) is None]
    if missing:
        raise RuntimeError(
            f'Missing dependencies in {sys.executable}: {", ".join(missing)}. '
            f'From the repository root, install with: {sys.executable} -m pip install '
            '-r requirements.txt')
    from datasets import load_dataset
    from .model import models

    selected = {name: models[name] for name in (models if names is None else names)}
    questions = sorted(load_dataset(dataset, split='test')['instance_id'])
    if num_questions is not None:
        if type(num_questions) is not int or not 1 <= num_questions <= len(questions):
            raise ValueError(f'num_questions must be between 1 and {len(questions)}')
        questions = questions[:num_questions]
    output_dir = Path(output_dir)
    sampler = swe_bench_sampler(selected, max_workers=max_workers,
                                trajectory_path=output_dir / 'trajectories')
    return evaluate(
        questions=questions, models=list(selected), sampler=sampler,
        solver=mmna_solver(rng=42), budget=budget,
        save_history_to=output_dir / 'histories.json',
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', help='Model aliases from model.py (default: all)')
    parser.add_argument('--budget', type=int, default=4, help='Trials per task on average')
    parser.add_argument('--num-questions', type=int, help='First N tasks sorted by instance ID')
    parser.add_argument('--max-workers', type=int, default=4)
    parser.add_argument('--output-dir', default='data/swe_bench_lite')
    args = parser.parse_args()
    result = run(args.models, args.budget, args.max_workers, args.output_dir, args.num_questions)
    for model, score in result.models.items():
        print(f'{model}: mean={score.mean:.4f}, ci_radius={score.ci_radius:.4f}, '
              f'total_samples={score.total_samples}')
