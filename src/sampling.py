"""Empirical and Beta-smoothed Bernoulli environments with explicit resets."""
import numpy as np
from scipy.stats import beta as beta_distribution

from .allocation import _integer


class _BernoulliSampler:
    """One model's item response streams; each reset starts an environment."""

    def __init__(self, successes, totals, *, smooth, seed):
        s = np.array(successes, dtype=np.float64, copy=True)
        t = np.array(totals, dtype=np.float64, copy=True)
        if (s.ndim != 1 or not s.size or s.shape != t.shape
                or not np.isfinite(s).all() or not np.isfinite(t).all()
                or np.any(s < 0) or np.any(t < s)
                or np.any(s != np.floor(s)) or np.any(t != np.floor(t))):
            raise ValueError('Expected nonempty count vectors with integer 0 <= successes <= totals')
        if not smooth and np.any(t == 0):
            raise ValueError('Empirical sampling requires a positive total for every item')
        self._successes = s
        self._totals = t
        self._smooth = smooth
        self._environment_rng = None
        self.reset(seed=seed)

    @property
    def n_items(self):
        return len(self._successes)

    @property
    def probabilities(self):
        """A copy of the current true probabilities, for simulation/scoring only."""
        return self._probabilities.copy()

    def reset(self, seed=None):
        """Start a new environment and fresh per-item response streams.

        Without a seed, advance independent environment/response random streams.
        With an integer seed, restart both so probabilities and each item's
        response sequence replay. Smooth p is redrawn once here; empirical p
        remains successes/totals. Returns self for reuse as a sampling callback.
        """
        if seed is not None:
            seed = _integer(seed, 'seed')
        if seed is not None or self._environment_rng is None:
            environment_seed, response_seed = np.random.SeedSequence(seed).spawn(2)
            self._environment_rng = np.random.default_rng(environment_seed)
            self._response_seed = response_seed
        if self._smooth:
            # Preserve the reference simulator's quantile construction and bounds.
            quantiles = self._environment_rng.uniform(1e-10, 1-1e-10, self.n_items)
            self._probabilities = beta_distribution.ppf(
                quantiles, self._successes+1, self._totals-self._successes+1)
        else:
            self._probabilities = self._successes/self._totals
        return self.reset_responses()

    def reset_responses(self, seed=None):
        """Refresh only response streams, keeping the current probabilities.

        Use this for multiple response repeats within one smooth environment.
        An integer seed replays per-item responses conditional on the current p.
        """
        if seed is not None:
            self._response_seed = np.random.SeedSequence(_integer(seed, 'seed'))
        # An item's kth response is independent of calls made to other items.
        self._response_rngs = [np.random.default_rng(child)
                               for child in self._response_seed.spawn(self.n_items)]
        return self

    def __call__(self, item: int):
        """Obtain one new binary response while keeping the environment fixed."""
        item = _integer(item, 'item')
        if item >= self.n_items:
            raise IndexError('item is outside the sampler')
        return int(self._response_rngs[item].random() < self._probabilities[item])

    def draw_counts(self, counts):
        """Draw independent responses in batches, preserving scalar RNG order."""
        c = np.asarray(counts)
        if (c.shape != (self.n_items,) or not np.isfinite(c).all()
                or np.any(c < 0) or np.any(c != np.floor(c))):
            raise ValueError('counts must contain one nonnegative integer per item')
        return np.array([np.count_nonzero(rng.random(int(k)) < p)
                         for rng, k, p in zip(self._response_rngs, c, self._probabilities)],
                        dtype=np.int64)


def sample(successes, totals, *, seed=None):
    """Build a callable empirical sampler with fixed p=successes/totals.

    Inputs are one model's per-item count vectors, with positive totals.
    Use sampler(i) for responses and sampler.reset(seed=...) for replay.
    """
    return _BernoulliSampler(successes, totals, smooth=False, seed=seed)


def sample_smooth(successes, totals, *, seed=None):
    """Build a callable sampler with p ~ Beta(successes+1, failures+1).

    Draw p once on construction and again on each reset(), holding it fixed
    between resets. A zero-total item uses the Beta(1,1) prior. Input vectors
    contain one model's raw counts; true p is never passed to the IRT fitter.
    """
    return _BernoulliSampler(successes, totals, smooth=True, seed=seed)
