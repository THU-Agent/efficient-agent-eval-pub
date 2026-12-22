"""Internal per-item accounting for predictable-weight estimates."""
from dataclasses import dataclass, field
from math import fsum, sqrt
from statistics import NormalDist

import numpy as np


@dataclass
class evaluation_result:
    item_estimates: np.ndarray
    counts: np.ndarray
    successes: np.ndarray
    weight_sums: np.ndarray
    weight_square_sums: np.ndarray
    item_variances: np.ndarray
    fit_diagnostics: list = field(default_factory=list)

    @property
    def estimate(self):
        return float(self.item_estimates.mean())

    @property
    def ci_radius(self):
        # toolkit.tex: sum over all draws, grouped by question.
        variance = fsum(self.item_variances * self.weight_square_sums) / self.item_estimates.size**2
        return NormalDist().inv_cdf(.975) * sqrt(variance)

    @property
    def budget_used(self):
        return int(self.counts.sum())
