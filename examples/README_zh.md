# 示例

[English](README.md) | 中文

所有命令在仓库根目录运行，先安装依赖：`pip install -r requirements.txt`（Python 3.12+）。结果默认保存在 `data/` 下，重跑同配置会复用缓存，改配置或重测请用 `--output-dir` 换目录。

## 本地随机模拟（无需 API）

```sh
python -m examples.random_qa
```

## AIME 2024

```sh
cp examples/api.example.py examples/api.py
# 在 api.py 中填写 model、base_url 和 api_key
python -m examples.uniform_aime
```

## Terminal-Bench 4.1

以下两个基准均可用 `--models glm-5.4`，需设置 `OPENROUTER_API_KEY`。

可选步骤：从 Harbor 公开榜单生成最多 30 个模型的匿名历史，保存到本地 `assets/histories.json`。MMNA 会自动加载该文件，缺失时从零开始。

```sh
python -m examples.terminal_bench_v4_1.generate_histories
```

```sh
cp examples/terminal_bench_v4_1/model.sample.py examples/terminal_bench_v4_1/model.py
modal setup
export DEEPSEEK_API_KEY="YOUR_KEY"
python -m examples.terminal_bench_v4_1.sampler --models deepseek-chat --budget 4
```

可选参数：`--num-questions N`、`--environment docker`、`--max-workers`、`--output-dir`（可用模型及对应环境变量见 [model.sample.py](terminal_bench_v4_1/model.sample.py)）。使用本地 Docker 且需清华源时，在命令前加 `bash examples/terminal_bench_v4_1/docker_with_tuna.sh`。

## SWE-bench Lite（需本地 Docker）

```sh
cp examples/swe_bench_lite/model.sample.py examples/swe_bench_lite/model.py
# 在 model.py 中填写 API 配置或设置对应环境变量
export DEEPSEEK_API_KEY="YOUR_KEY"
python -m examples.swe_bench_lite.sampler --models deepseek-chat --num-questions 1 --budget 1
```

去掉 `--num-questions` 评测全部 300 题，同样支持 `--models`、`--budget`、`--max-workers`、`--output-dir`。
