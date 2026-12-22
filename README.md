# Efficient Agent Eval

English | [中文](README_zh.md)

Fixed-budget adaptive evaluation library for models and agents (`import efficient_eval`), supporting MMNA (`mmna_solver`) and uniform sampling (`uniform_solver`).

## Install

```sh
pip install -e .                 # Core library only (Python 3.10+)
pip install -r requirements.txt  # With all example dependencies (Python 3.12+)
```

## Usage

Subclass `base_sampler` and implement `sample_single(model, question, id) -> 0 | 1` (or override `sample_batch`), then pass it to `evaluate`:

```python
from efficient_eval import base_sampler, mmna_solver, evaluate

class my_sampler(base_sampler):
    def sample_single(self, model, question, id):
        return run_model_once(model, question, id, self.trajectory_path)

sampler = my_sampler(max_workers=8, trajectory_path="./trajectories")

result = evaluate(
    questions=["q1", "q2", "q3"],
    models=["deepseek-chat", "glm-5.4"],
    sampler=sampler,
    solver=mmna_solver(rng=42),        # Use uniform_solver() for uniform sampling
    budget=24,                         # Average new samples per question per model
    # histories="histories.json",      # Optional: load prior [[model, question, total, passed], ...]
    save_history_to="histories.json",  # Optional: save merged histories
)

print(result["deepseek-chat"])  # mean, ci_radius, total_samples, allocations
```

When implementing `sample_single`, it is best to support resuming from cached runs yourself: `base_sampler` does not save trajectories automatically, though it assigns each `(model, question)` a 0-based increasing `id`. If you cache results under `self.trajectory_path` keyed by `(model, question, id)`, an interrupted run can resume simply by rerunning with the same `trajectory_path` and `rng`.

For standard QA, use the built-in `qa_sampler` (Chat Completions API). Set `base_url` for each model. Local simulations with `max_tokens=0` can omit it.

```python
from efficient_eval import qa_sampler, mmna_solver, evaluate

questions = {
    "q1": ("1 + 1 = ?", r"^\s*2\s*$"),
    "q2": ("Capital of France?", lambda ans: "paris" in ans.lower()),
}
models = {
    "deepseek-chat": {
        "model": "deepseek-chat",
        "base_url": "https://api.deepseek.com/v1",
        "api_key": "YOUR_API_KEY",
    },
}

sampler = qa_sampler(questions, models, max_workers=8, trajectory_path="./qa-run")
result = evaluate(list(questions), list(models), sampler, solver=mmna_solver(rng=42), budget=8)
```

See [examples/README.md](examples/README.md) for full examples (Terminal-Bench 4.1, SWE-bench Lite, AIME 2024, and local simulation).
