"""Common interface for evaluation algorithms."""
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence

from ..core import eval_result, history_record
from ..sampler import base_sampler


class base_solver(ABC):
    @abstractmethod
    def solve(
        self,
        questions: Sequence[str | int],
        models: Sequence[str],
        sampler: base_sampler,
        *,
        budget: int,
        histories: Iterable[history_record] | None = None,
        params: object = None,
    ) -> eval_result:
        """Use budget new samples per question on average, per model.

        Return new-sample scores and merged histories; interpret params per solver.
        """
        raise NotImplementedError
