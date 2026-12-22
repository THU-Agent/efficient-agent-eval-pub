"""Shared evaluation types and the public entry point."""
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import json
from numbers import Integral
from pathlib import Path
from tempfile import NamedTemporaryFile

history_record = tuple[str, str | int, int, int]  # model, question, total, passed
sample_task = tuple[str, str | int, int]         # model, question, count


def _question_string(question: str | int) -> str:
    assert isinstance(question, (str, Integral)) and not isinstance(question, bool), 'question must be a string or integer'
    question = str(question)
    assert question, 'question must be nonempty'
    return question


@dataclass
class model_result:
    """One model's score and additional sampling cost for this invocation.

    ci_radius=-1 means a confidence interval is unavailable.
    allocations and total_samples exclude pre-existing histories.
    """
    mean: float
    ci_radius: float
    total_samples: int
    allocations: dict[str, int]


@dataclass
class eval_result:
    models: dict[str, model_result]
    histories: list[history_record]

    def keys(self): return self.models.keys()
    def __getitem__(self, model: str) -> model_result:
        return self.models[model]

from .sampler import base_sampler
from .solver import base_solver


def evaluate(
    questions: Sequence[str | int],
    models: Sequence[str],
    sampler: base_sampler,
    *,
    budget: int,
    histories: Iterable[history_record] | str | Path | None = None,
    save_history_to: str | Path | None = None,
    solver: base_solver | None = None,
    params: object = None,
) -> eval_result:
    """Evaluate models using sampler and solver instances.

    budget is the positive integer number of new samples per question on average;
    each model uses budget * len(questions) new samples. Uniform samples exactly
    budget times per question; MMNA allocates this total adaptively.
    histories accepts records or a UTF-8 JSON file path. Both solvers merge
    historical and new counts; uniform uses only new samples for its score and CI.
    save_history_to writes the histories returned by the solver after success;
    it can be the same path as histories. None disables saving.
    params is passed to the selected solver for this call;
    mmna_solver accepts (k0, k1) or (k0, k1, min_c), with min_c defaulting to 1.
    None uses the solver's configured defaults.
    MMNA's history_models and history_models_temp constructor settings control
    the other models used per target, including concurrently evaluated models.
    Integer question IDs are converted to strings before use.
    Confidence intervals depend on the solver; uniform_solver returns a 95% radius
    when every question has at least two new samples. mmna_solver uses the
    toolkit.tex variance estimate. Both use the same 95% normal quantile.
    """
    if not isinstance(sampler, base_sampler):
        raise TypeError('sampler must be a base_sampler instance')
    if not isinstance(solver, base_solver):
        raise TypeError('solver must be a base_solver instance')
    if isinstance(questions, (str, bytes)):
        raise TypeError('questions must be a sequence of string or integer identifiers')
    questions = [_question_string(q) for q in questions]
    if isinstance(histories, (str, Path)):
        histories = json.loads(Path(histories).read_text(encoding='utf-8'))
        assert isinstance(histories, list), 'History files must contain a JSON array of records'
    result = solver.solve(questions, models, sampler, budget=budget, histories=histories, params=params)
    if save_history_to is not None:
        content = json.dumps(result.histories, ensure_ascii=False, indent=2) + '\n'
        path = Path(save_history_to)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                    prefix=f'.{path.name}.', suffix='.tmp', delete=False) as file:
                temporary = Path(file.name)
                file.write(content)
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return result
