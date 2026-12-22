# Efficient Agent Eval

[English](README.md) | 中文

固定预算下的模型 / Agent 自适应评测库（`import efficient_eval`），支持 MMNA（`mmna_solver`）和均匀采样（`uniform_solver`）。

## 安装

```sh
pip install -e .                 # 仅核心库（Python 3.10+）
pip install -r requirements.txt  # 含全部示例依赖（Python 3.12+）
```

## 用法

继承 `base_sampler` 实现 `sample_single(model, question, id) -> 0 | 1`（或覆写 `sample_batch`），传给 `evaluate` 即可：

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
    solver=mmna_solver(rng=42),        # 均匀采样请换用 uniform_solver()
    budget=24,                         # 每个模型平均每题新增采样次数
    # histories="histories.json",      # 可选：加载历史 [[model, question, total, passed], ...]
    save_history_to="histories.json",  # 可选：保存合并后的历史
)

print(result["deepseek-chat"])  # mean, ci_radius, total_samples, allocations
```

实现 `sample_single` 时最好自行支持断点续跑：`base_sampler` 不会自动缓存轨迹，但会为每个 `(model, question)` 从 `0` 递增分配 `id`；按 `(model, question, id)` 在 `self.trajectory_path` 下缓存结果，中断后保持相同的 `trajectory_path` 和 `rng` 重跑即可继续。

普通问答可直接用内置的 `qa_sampler`（Chat Completions 兼容接口）。每个模型都需显式配置 `base_url`，本地模拟（`max_tokens=0`）可省略。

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

更多完整示例（Terminal-Bench 4.1、SWE-bench Lite、AIME 2024、本地模拟）见 [examples/README_zh.md](examples/README_zh.md)。
