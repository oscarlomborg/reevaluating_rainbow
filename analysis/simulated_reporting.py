"""Simulate reporting when the true number of beneficial games is known"""

import numpy as np

from config import ALPHA, GAME_ORDER, RANDOM_SEED, REPORTING_REPEATS, SAMPLE_SIZES
from reporting_utils import reporting_counts, plot_reporting, plot_expectations
from utils import welch

def simulated_counts(n, d, true_counts, rng):
    """Each column represents a different true count, from zero to all games"""
    games = len(GAME_ORDER)
    repeats = REPORTING_REPEATS
    first = np.zeros((repeats, len(true_counts)), dtype=int)
    second = np.zeros_like(first)

    # Equal repetitions give each possible true count equal weight
    for j in true_counts:
        shift = np.zeros((repeats, games, 1))
        for row in range(repeats):
            beneficial = rng.choice(games, size=j, replace=False)
            shift[row, beneficial, 0] = d

        # The two attempts share both the beneficial games and the baseline sample
        shape = (repeats, games, n)
        baseline = rng.normal(size=shape)
        attempt_a = rng.normal(size=shape) + shift
        attempt_b = rng.normal(size=shape) + shift

        # Count significant improvements across games before selecting an attempt
        first[:, j] = (welch(attempt_a, baseline) < ALPHA).sum(axis=1)
        second[:, j] = (welch(attempt_b, baseline) < ALPHA).sum(axis=1)

    return reporting_counts(first, second)

def plot_simulated_reporting(out, d):
    out = out / f"d{d}"
    true_counts = np.arange(len(GAME_ORDER) + 1)
    label = "True success count (T)"
    subtitle = fr"Normal populations | d = {d:g} | $\alpha$ = {ALPHA:g}"
    expectations = []

    for n in SAMPLE_SIZES:
        # Reuse the same underlying draws across d to isolate the effect of the shift
        rng = np.random.default_rng([RANDOM_SEED, 5, n])
        reports = simulated_counts(n, d, true_counts, rng)
        means = plot_reporting(reports, true_counts, n, out, label, subtitle)
        expectations.append(means)

    plot_expectations(expectations, out, label, subtitle)
