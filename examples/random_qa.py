"""Run without an API: python -m examples.random_qa."""
from pathlib import Path
from random import random

from efficient_eval import evaluate, mmna_solver, uniform_solver, qa_sampler


def load_questions(n: int = 200):
    assert isinstance(n, int) and not isinstance(n, bool) and n > 0, 'n must be a positive integer'
    return {
        i: (f'Random QA question {i} of {n}: pass probability {(i + .5) / n}.',
            lambda answer, p=(i + .5) / n: random() < p)
        for i in range(n)
    }


def run(n: int = 200, budget: int = 8,
        output_dir: str | Path = Path(__file__).resolve().parents[1] / 'data' / 'random_qa'):
    output_dir = Path(output_dir)
    questions = load_questions(n)
    models = {f'random{i}': {} for i in range(8)}
    sampler = qa_sampler(questions, models, max_tokens=0,
                         trajectory_path=output_dir / 'trajectories')
    return evaluate(
        questions=list(questions), models=list(models), sampler=sampler,
        # solver=uniform_solver(),
        solver=mmna_solver(rng=42),
        budget=budget,
        save_history_to=output_dir / 'histories.json',
    )


if __name__ == '__main__':
    result = run()
    for key in result.keys():
        score = result[key]
        print(f'mean={score.mean:.4f}, true_mean=0.5000, '
            f'ci_radius={score.ci_radius:.4f}, total_samples={score.total_samples}')
