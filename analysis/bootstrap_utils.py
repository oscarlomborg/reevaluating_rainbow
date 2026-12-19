"""Two-sided percentile intervals for performance plots."""

import numpy as np

from config import BOOTSTRAP_RESAMPLES, CI_LEVEL

def bootstrap_means(scores, rng):
    """Resample whole runs to preserve dependence between checkpoints."""
    n = len(scores)
    # Each weight counts how often a run appears in a resample.
    weights = rng.multinomial(n, np.full(n, 1 / n), size=BOOTSTRAP_RESAMPLES)
    return (weights @ scores) / n

def percentile_interval(values):
    tail = (1 - CI_LEVEL) / 2
    return np.quantile(values, [tail, 1 - tail], axis=0)

def bootstrap_mean_ci(scores, rng):
    return percentile_interval(bootstrap_means(scores, rng))

def relative_difference(rainbow, compared):
    """Positive percentages favor the comparison."""
    return 100 * (compared - rainbow) / rainbow

def bootstrap_relative_ci(rainbow, compared, rng):
    # Resample both configurations independently, including the denominator.
    mean_r = bootstrap_means(rainbow, rng)
    mean_c = bootstrap_means(compared, rng)
    return percentile_interval(relative_difference(mean_r, mean_c))
