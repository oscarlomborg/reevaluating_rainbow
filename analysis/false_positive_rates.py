"""Estimate false-positive rates by comparing two groups of Rainbow runs."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from utils import pretty_game, save_plot, welch, sorted_games, final_scores
from config import ALPHA, FALSE_POSITIVE_REPEATS, FALSE_POSITIVE_RESAMPLES, RANDOM_SEED


def bootstrap_false_positives(group_a, group_b, resamples, rng):
    """Estimate the false-positive rate using bootstrap confidence intervals."""
    repeats, k = group_a.shape
    detections = 0

    for i in range(repeats):

        # Resample both groups with replacement
        a = rng.choice(group_a[i], size=(resamples, k), replace=True)
        b = rng.choice(group_b[i], size=(resamples, k), replace=True)

        # Calculate the difference in bootstrap means
        differences = a.mean(axis=1) - b.mean(axis=1)

        # Calculate the one-sided lower confidence bound
        lower = np.quantile(differences, ALPHA)

        # A significant improvement is a false positive
        if lower > 0:
            detections += 1

    return 100 * detections / repeats


def false_positive_rates(scores, k, repeats, resamples, outer_rng, bootstrap_rng):
    """Apply both tests to the same random splits of Rainbow runs."""
    # Draw 2k runs without replacement so the two groups never overlap.
    samples = np.array([outer_rng.choice(scores, 2 * k, replace=False)
                        for _ in range(repeats)])
    group_a = samples[:, :k]
    group_b = samples[:, k:]

    welch_rate = 100 * np.mean(welch(group_a, group_b) < ALPHA)
    bootstrap_rate = bootstrap_false_positives(group_a, group_b, resamples, bootstrap_rng)
    return welch_rate, bootstrap_rate

def plot_false_positive_rates(results, output):
    """Plot false-positive rates against the number of runs per group."""
    # Changing the bootstrap sample count should not change the random splits.
    outer_rng = np.random.default_rng([RANDOM_SEED, 8])
    bootstrap_rng = np.random.default_rng([RANDOM_SEED, 9])
    repeats = FALSE_POSITIVE_REPEATS
    resamples = FALSE_POSITIVE_RESAMPLES
    fig, ax = plt.subplots(figsize=(10.5, 6))

    for game in sorted_games(results["environment"].unique()):
        scores = final_scores(results, game, "rainbow")

        # With 20 runs, two disjoint groups can each contain at most 10 runs.
        sizes = range(2, len(scores) // 2 + 1)
        welch_rates = []
        bootstrap_rates = []

        for k in sizes:
            welch, bootstrap = false_positive_rates(
                scores, k, repeats, resamples, outer_rng, bootstrap_rng
            )
            welch_rates.append(welch)
            bootstrap_rates.append(bootstrap)

        # Use one color per game and one line style per test.
        line, = ax.plot(sizes, welch_rates, "o-", label=pretty_game(game), markersize=4)
        ax.plot(sizes, bootstrap_rates, "--", color=line.get_color())

    ax.axhline(100 * ALPHA, color="black", linestyle=":")
    ax.set_xticks(sizes)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Training runs per group")
    ax.set_ylabel("False-positive rate (%)")
    ax.grid(alpha=0.2)

    # Add the test names below the game labels.
    lines = ax.get_legend_handles_labels()[0]
    lines.append(Line2D([], [], color="black", label="One-sided Welch test"))
    lines.append(Line2D([], [], color="black", linestyle="--", label="Bootstrap lower bound"))
    lines.append(Line2D([], [], color="black", linestyle=":", label=f"Nominal rate ({ALPHA:.0%})"))
    ax.legend(handles=lines, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout()
    save_plot(fig, output)
