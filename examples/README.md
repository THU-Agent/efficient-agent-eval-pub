# Examples

English | [中文](README_zh.md)

Run all commands from the repository root after installing dependencies: `pip install -r requirements.txt` (Python 3.12+). Outputs are saved under `data/` by default. Rerunning with the same config reuses cached trajectories; pass `--output-dir` for a fresh run or after changing configs.

## Local Simulation (No API Required)

```sh
python -m examples.random_qa
```

## AIME 2024

```sh
cp examples/api.example.py examples/api.py
# Fill in model, base_url, and api_key in examples/api.py
python -m examples.uniform_aime
```

## Terminal-Bench 4.1

Both benchmarks below also support `--models glm-5.4` with `OPENROUTER_API_KEY`.

Optionally generate anonymous histories for up to 30 models from the public Harbor leaderboard. MMNA loads the local `assets/histories.json` when present and runs without prior data otherwise.

```sh
python -m examples.terminal_bench_v4_1.generate_histories
```

```sh
cp examples/terminal_bench_v4_1/model.sample.py examples/terminal_bench_v4_1/model.py
modal setup
export DEEPSEEK_API_KEY="YOUR_KEY"
python -m examples.terminal_bench_v4_1.sampler --models deepseek-chat --budget 4
```

Common flags: `--num-questions N`, `--environment docker`, `--max-workers`, `--output-dir` (see [model.sample.py](terminal_bench_v4_1/model.sample.py) for available models and API key env vars). When running locally with Docker in mainland China, prefix the command with `bash examples/terminal_bench_v4_1/docker_with_tuna.sh` to use TUNA mirrors.

## SWE-bench Lite (Requires Local Docker)

```sh
cp examples/swe_bench_lite/model.sample.py examples/swe_bench_lite/model.py
# Fill in API config in examples/swe_bench_lite/model.py or set the corresponding env vars
export DEEPSEEK_API_KEY="YOUR_KEY"
python -m examples.swe_bench_lite.sampler --models deepseek-chat --num-questions 1 --budget 1
```

Drop `--num-questions` to evaluate all 300 instances. Supports `--models`, `--budget`, `--max-workers`, and `--output-dir`.
