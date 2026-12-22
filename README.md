# Reproducing MMNA

*Variance Reduction in LLM Evaluation via Unbiased Adaptive Allocation* · [Chinese README](README_zh.md)

The experiments run on a CPU with Python 3.11. The repository includes pass counts and mean token counts for 1,563 items across 8 datasets and 9 models. No model API calls are required.

## Quick start

Run these commands from the repository root to install the dependencies and check the setup on a small sample.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

bash scripts/frozen.sh --smoke
```

| Reproduce the main table | Command |
| --- | --- |
| Use the paper's parameters | `bash scripts/frozen.sh` |
| Search for parameters, then evaluate | `bash scripts/search.sh` |

Both scripts default to 4 workers and budgets of 8, 16, 32, 64, and 128 queries per item. Full runs can take a long time. Use `--workers 8` to increase parallelism or `--budgets 8` to evaluate only the first budget. Parameter search still covers all five budgets. The `--smoke` flag reduces the data, search space, and number of simulations for a quick check.

To explore the code, start with the [MMNA estimator](src/irt.py) and [main evaluation](src/repro/evaluation.py). See [parameter search](src/repro/search.py) and [token costs at equal MSE](src/repro/costs.py) for the other experiments.

## Choose experiments

Both scripts accept multiple studies, as in `bash scripts/frozen.sh --studies main cold stages`. Use `--studies all` to run everything below.

| Paper | Study | Output |
| --- | --- | --- |
| Tables 1 and 10 | `main` | `main.csv` |
| Tables 2, 11, and 15 | `cost` | `cost.csv`, `cost_profiles.csv` |
| Tables 3 and 12 | `cold` | `cold.csv` |
| Tables 4 and 13 | `stages` | `stages.csv` |
| Tables 5 and 14 | `posterior` | `posterior.csv` |
| Tables 6 and 7 | `stats` (use `frozen.sh` to run separately) | `mean_pass_rates.csv`, `mean_item_variances.csv` |
| Tables 16 and 17 | `breakdown` | `by_dataset.csv`, `by_model.csv` |
| Table 18 | `coverage` | `coverage.csv` |
| Figure 1 | `dimension` | `dimension.csv` |

## Save and reuse results

Each run writes CSV tables, `parameters.json`, a run log, and a checkpoint database to `data/results/<run-id>/`. To resume, repeat the command with the same `--run-id` and settings. Add `--confirmation` to repeat evaluation on independent simulation paths. The cost study always uses separate paths for budget search and confirmation.

To search once and reuse the selected parameters across all studies, run

```bash
bash scripts/search.sh --search-only --run-id tune
bash scripts/frozen.sh --parameters data/results/tune/parameters.json --studies all
```