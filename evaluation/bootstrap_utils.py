"""Bootstrap calculations used by the different figures."""

import numpy as np

def bootstrap_mean_ci(scores, resamples, rng):
    """95% confidence interval for a mean, resampling complete training runs."""
    scores = np.asarray(scores, dtype=float)
    single_frame = scores.ndim == 1
    if single_frame:
        scores = scores[:, None]

    n = len(scores)
    # One weight per seed preserves the dependence between evaluation frames.
    weights = rng.multinomial(n, np.full(n, 1 / n), size=resamples)
    means = (weights @ scores) / n
    lower, upper = np.quantile(means, [0.025, 0.975], axis=0)
    return (float(lower[0]), float(upper[0])) if single_frame else (lower, upper)

def bootstrap_relative_ci(rainbow, compared, resamples, rng):
    """95% CI for the percentage difference in mean returns vs Rainbow."""
    n_r, n_c = len(rainbow), len(compared)
    weights_r = rng.multinomial(n_r, np.full(n_r, 1 / n_r), size=resamples)
    weights_c = rng.multinomial(n_c, np.full(n_c, 1 / n_c), size=resamples)
    mean_r = (weights_r @ rainbow) / n_r
    mean_c = (weights_c @ compared) / n_c
    percentages = 100 * (mean_c - mean_r) / mean_r
    lower, upper = np.quantile(percentages, [0.025, 0.975])
    return float(lower), float(upper)
