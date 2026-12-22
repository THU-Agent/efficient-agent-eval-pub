"""Exact statistics for Tables 6 and 7 using empirical probabilities."""
import numpy as np


def dataset_statistics(tasks, models):
    """Equal item weights within each dataset; variance is mean_i[p_i(1-p_i)]."""
    rates, variances = [], []
    for task in tasks:
        if task.successes.shape[0] != len(models) or np.any(task.totals <= 0):
            raise ValueError('Need matching model columns and positive observation counts')
        p = task.successes/task.totals
        mean_p = p.mean(axis=1)
        mean_v = (p*(1-p)).mean(axis=1)
        # Separates within-item Bernoulli variance from between-item difficulty.
        np.testing.assert_allclose(mean_v+p.var(axis=1), mean_p*(1-mean_p), rtol=0, atol=1e-14)
        identity = dict(task=task.name, n_items=task.n_items)
        rates.append({**identity, **dict(zip(models, map(float, mean_p)))})
        variances.append({**identity, **dict(zip(models, map(float, mean_v)))})
    return rates, variances
