"""Override sample_single or sample_batch to connect an evaluation environment."""
from concurrent.futures import ThreadPoolExecutor
from numbers import Integral
from pathlib import Path
from threading import Lock

from ..core import sample_task, _question_string


class base_sampler:
    def __init__(self, max_workers: int = 8, trajectory_path: str | Path = './trajectories'):
        assert (
            not isinstance(max_workers, bool)
            and isinstance(max_workers, Integral)
            and max_workers >= 1
        ), 'max_workers must be a positive integer'
        self.max_workers = int(max_workers)
        self.trajectory_path = Path(trajectory_path)
        self.sample_counts: dict[tuple[str, str], int] = {}
        self._count_lock = Lock()

    def next_sample_id(self, model: str, question: str | int) -> int:
        """Reserve the next zero-based ID for this pair, including pending draws."""
        question = _question_string(question)
        with self._count_lock:
            key = (model, question)
            id = self.sample_counts.get(key, 0)
            self.sample_counts[key] = id + 1
            return id

    def sample_single(self, model: str, question: str | int, id: int) -> int:
        """Return 0 or 1 for this trajectory ID; reuse its completed result if saved.

        Implement trajectory lookup and persistence in the override, using
        self.trajectory_path and (model, question, id) as the trajectory identity.
        """
        raise NotImplementedError('Override sample_single or sample_batch')

    def sample_batch(self, tasks: list[sample_task]) -> list[int]:
        """Return one success count per task, preserving duplicates and order.

        Each sample_single call is submitted separately, including repeated
        draws of the same task. Results are summed by the original task index.
        IDs are allocated in task order before workers start. Counts persist
        across batches on this instance; a new instance restarts IDs at zero.
        Override this method to use your own batch API. No trajectories are
        saved automatically.
        """
        tasks = list(tasks)

        assert all(isinstance(task, (tuple, list)) and len(task) == 3 for task in tasks), 'Each task must be (model, question, count)'
        tasks = [(model, _question_string(question), count) for model, question, count in tasks]
        assert all(isinstance(m, str) and m and isinstance(q, str) and q for m, q, _ in tasks), 'Model and question identifiers must be nonempty strings'
        assert all(isinstance(n, Integral) and not isinstance(n, bool) and n >= 0 for _, _, n in tasks), 'Task count must be a nonnegative integer'
        
        samples = [(model, q, self.next_sample_id(model, q)) for model, q, count in tasks for _ in range(count)]
        if not samples: return [0]*len(tasks)
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            results = list(pool.map(self.sample_single, *zip(*samples)))
        
        assert all(isinstance(value, Integral) and value in (0, 1) for value in results), 'sample_single must return a binary outcome (0 or 1)'
        results = iter(results)
        return [sum(int(next(results)) for _ in range(count)) for _, _, count in tasks]
