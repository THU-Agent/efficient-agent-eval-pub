"""Uniform sampling with an equal-question mean."""
from collections.abc import Iterable, Sequence
from math import fsum, sqrt
from statistics import NormalDist

from ..core import eval_result, history_record, model_result
from ..sampler import base_sampler
from .base import base_solver
from ._utils import _integer, _identifiers, _merge_histories, _MAX_COUNT


class uniform_solver(base_solver):
    def solve(self, questions: Sequence[str | int], models: Sequence[str],
              sampler: base_sampler, *, budget: int,
              histories: Iterable[history_record] | None = None,
              params: object = None) -> eval_result:
        """Draw exactly budget new samples for every model/question pair.

        Score only new responses, averaging question pass rates equally.
        Use unbiased per-question sample variances for a 95% normal CI radius;
        return -1 if any question has fewer than two new samples.
        Merge histories without using them for allocation, scoring or CI.
        No solver params are required.
        """
        questions = _identifiers(questions, 'questions')
        models = _identifiers(models, 'models')
        if not isinstance(sampler, base_sampler):
            raise TypeError('sampler must be a base_sampler instance')
        assert params is None, 'uniform_solver does not accept params'
        n = len(questions)
        b = _integer(budget, 'budget', 1)
        assert b*n <= _MAX_COUNT, 'budget exceeds the exact float64 integer range'
        merged = _merge_histories(histories)
        tasks = [(model, question, b) for model in models for question in questions]
        for model, question, count in tasks:
            old_total, _ = merged.get((model, question), (0, 0))
            assert old_total + count <= _MAX_COUNT, (
                'Historical plus new counts exceed the exact float64 integer range'
            )
        passed = list(sampler.sample_batch(tasks))
        assert len(passed) == len(tasks), 'sample_batch must return one success count per task'
        for i, (_, _, count) in enumerate(tasks):
            passed[i] = _integer(passed[i], 'sample_batch success count')
            assert passed[i] <= count, 'sample_batch success count exceeds the requested count'
        results = {}
        for i, model in enumerate(models):
            successes = passed[i*n:(i+1)*n]
            mean = fsum(value / b for value in successes) / n
            ci_radius = -1.
            if b >= 2:
                # s_q^2 / count = passed * (count-passed) / (count^2 * (count-1)).
                variance = fsum(value * (b-value) / (b**2 * (b-1))
                                for value in successes) / n**2
                ci_radius = NormalDist().inv_cdf(.975) * sqrt(variance)
            results[model] = model_result(mean, ci_radius, b*n, dict.fromkeys(questions, b))
            for question, value in zip(questions, successes):
                old_total, old_passed = merged.get((model, question), (0, 0))
                merged[model, question] = (old_total + b, old_passed + value)
        return eval_result(results, [(m, q, total, passed)
                                    for (m, q), (total, passed) in merged.items()])
