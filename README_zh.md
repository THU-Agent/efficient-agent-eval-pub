# MMNA 论文复现

*Variance Reduction in LLM Evaluation via Unbiased Adaptive Allocation*

使用 Python 3.11 和 CPU。仓库已附 8 个数据集、9 个模型、1,563 道题的通过计数与平均 token 数，无需调用模型 API。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

bash scripts/frozen.sh --smoke
```

| 复现方式 | 运行主表 |
| --- | --- |
| 直接使用论文参数 | `bash scripts/frozen.sh` |
| 重新搜参后评测 | `bash scripts/search.sh` |

读代码可从 [MMNA 算法](src/irt.py) 和 [主表评测](src/repro/evaluation.py) 开始。重新搜参见 [search.py](src/repro/search.py)，等误差成本见 [costs.py](src/repro/costs.py)。

默认使用 4 个进程，预算为 8、16、32、64、128。全量搜参和评测耗时较长。可用 `--workers 8` 控制并行度，或用 `--budgets 8` 只评测主表第一档。正式搜参始终覆盖五档预算。`--smoke` 缩小数据、搜索空间和重复次数，仅用于检查流程。

## 选择实验

两个脚本都支持 `--studies`，可同时指定多项，例如 `bash scripts/frozen.sh --studies main cold stages`。`--studies all` 运行下表全部实验。

| 论文 | 参数 | 结果文件 |
| --- | --- | --- |
| 表 1、10 | `main` | `main.csv` |
| 表 2、11、15 | `cost` | `cost.csv`、`cost_profiles.csv` |
| 表 3、12 | `cold` | `cold.csv` |
| 表 4、13 | `stages` | `stages.csv` |
| 表 5、14 | `posterior` | `posterior.csv` |
| 表 6、7 | `stats`（仅固定版，可单独运行） | `mean_pass_rates.csv`、`mean_item_variances.csv` |
| 表 16、17 | `breakdown` | `by_dataset.csv`、`by_model.csv` |
| 表 18 | `coverage` | `coverage.csv` |
| 图 1 | `dimension` | `dimension.csv` |

## 结果与复用

结果在 `data/results/<run-id>/`，含 CSV、`parameters.json`、运行记录和断点缓存。指定相同的 `--run-id` 和配置可续跑。`--confirmation` 增加独立复验。成本实验始终使用独立搜索与复验轨迹。

```bash
bash scripts/search.sh --search-only --run-id tune
bash scripts/frozen.sh --parameters data/results/tune/parameters.json --studies all
```