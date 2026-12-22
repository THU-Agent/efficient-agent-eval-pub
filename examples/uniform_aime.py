"""Run from the repository root: python -m examples.uniform_aime."""
from pathlib import Path
import re

from efficient_eval import evaluate, qa_sampler, uniform_solver, mmna_solver

from .api import models


dataset_id = 'HuggingFaceH4/aime_2024'
dataset_revision = 'e6cf0cd64082ada1c025717826bd40e155b1ec81'


def load_questions(exam: str = 'I', first: int = 8, last: int = 12):
    from datasets import load_dataset

    assert exam in ('I', 'II') and 1 <= first <= last <= 15, 'Select AIME I/II problems numbered 1 through 15'
    cache_dir = Path(__file__).resolve().parents[1] / 'data' / 'aime_2024'
    dataset = load_dataset(dataset_id, revision=dataset_revision, split='train',
                           cache_dir=str(cache_dir), token=False)
    selected = {}
    for row in dataset:
        match = re.search(r'/2024_AIME_(I|II)_Problems/Problem_([0-9]+)$', row['url'])
        if match and match[1] == exam and first <= int(match[2]) <= last:
            number = int(match[2])
            assert number not in selected, 'Duplicate AIME problem number'
            selected[number] = row
    assert set(selected) == set(range(first, last + 1)), 'Requested AIME problems are missing'
    questions = {}
    for number, row in sorted(selected.items()):
        prompt = (f'AIME 2024 {exam}, Problem {number}\n\n{row["problem"]}\n\n'
                  r'Solve the problem. Give your final integer answer in \boxed{...}.')
        answer = str(int(row['answer']))
        answer = rf'0{{0,{3-len(answer)}}}{answer}'
        checker = rf'(?s)(?:\A\s*{answer}\s*\Z|\\boxed\s*\{{\s*{answer}\s*\}}(?!.*\\boxed))'
        questions[f'2024_AIME_{exam}_{number}'] = (prompt, checker)
    return questions


def run(output_dir: str | Path = Path(__file__).resolve().parents[1] / 'data' / 'uniform_aime_2024' / '2'):
    output_dir = Path(output_dir)
    questions = load_questions(exam='I', first=8, last=12)
    sampler = qa_sampler(questions, models, max_workers=8, max_tokens=2**13,
                         trajectory_path=output_dir / 'trajectories')
    return evaluate(
        questions=list(questions),
        models=list(models),
        sampler=sampler,
        solver=uniform_solver(),
        # solver=mmna_solver(),
        budget=5,  # 5 AIME questions x 5 new draws = 25 draws per model.
        save_history_to=output_dir / 'histories.json',
    )


if __name__ == '__main__':
    result = run()
    for model, score in result.models.items():
        print(f'{model}: mean={score.mean:.4f}, ci_radius={score.ci_radius:.4f}, '
              f'total_samples={score.total_samples}')
