"""Compare small samples with the empirical full-run reference"""

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

from config import (ALPHA, COMPARISONS, LABELS, SAMPLE_SIZES, RANDOM_SEED,
                    REFERENCE_SEEDS, REPORTING_REPEATS)
from reporting_utils import reporting_counts, plot_reporting, plot_expectations
from utils import final_scores, pretty_game, save_plot, sorted_games, welch

def reported_counts(group, games, n, repetitions, alpha, rng):
    """Count significant improvements across games for each attempt."""
    # Each row is a repetition. Each column is a comparison with Rainbow.
    first = np.zeros((repetitions, len(COMPARISONS)), dtype=int)
    second = np.zeros_like(first)

    for game in games:
        rainbow = final_scores(group, game, "rainbow")

        # Shuffle the runs once per repetition to form two disjoint groups.
        order = np.array([rng.permutation(len(rainbow)) for _ in range(repetitions)])
        rainbow_a = rainbow[order[:, :n]]
        rainbow_b = rainbow[order[:, n:2*n]]

        for col, experiment in enumerate(COMPARISONS):
            scores = final_scores(group, game, experiment)

            # Both attempts use the same sample of the comparison method.
            indices = np.array([rng.permutation(len(scores))[:n] for _ in range(repetitions)])
            compared = scores[indices]

            first[:, col] += welch(rainbow_a, compared) < alpha
            second[:, col] += welch(rainbow_b, compared) < alpha

    # Choose the higher total only after counting all five games.
    return reporting_counts(first, second)


def plot_reference(p_values, games, alpha, reference_seeds, out):
    """Display the full-sample p-values and return one count per comparison."""
    significant = p_values < alpha
    reference = significant.sum(axis=1)
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ListedColormap(["#eeeeee", "#abd5bf"])
    ax.imshow(significant, cmap=colors, vmin=0, vmax=1, aspect="auto")

    labels = []
    for row, experiment in enumerate(COMPARISONS):
        label = LABELS[experiment]
        labels.append(f"{label} ({reference[row]}/{len(games)})")
        for col in range(len(games)):
            p = p_values[row, col]
            text = f"{p:.3g}" if np.isfinite(p) else "N/A"
            ax.text(col, row, text, ha="center", va="center")

    ax.set_xticks(range(len(games)), [pretty_game(game) for game in games])
    ax.set_yticks(range(len(labels)), labels)
    ax.axhline(len(labels) - 1.5, color="black", linewidth=1)
    fig.tight_layout()
    save_plot(fig, out / "reference_pvalues.png")
    return reference


def plot_empirical_reporting(group, out):
    """Each comparison has one fixed reference count across all repetitions."""
    games = sorted_games(group["environment"].unique())
    p_values = np.zeros((len(COMPARISONS), len(games)))
    for col, game in enumerate(games):
        rainbow = final_scores(group, game, "rainbow")
        for row, experiment in enumerate(COMPARISONS):
            scores = final_scores(group, game, experiment)
            p_values[row, col] = welch(rainbow, scores)

    reference = plot_reference(p_values, games, ALPHA, REFERENCE_SEEDS, out)
    label = "Reference success count (A*)"
    subtitle = f"Empirical reference | {REFERENCE_SEEDS} seeds | α = {ALPHA:g}"
    expectations = []

    for n in SAMPLE_SIZES:
        rng = np.random.default_rng([RANDOM_SEED, 6, n])
        reports = reported_counts(group, games, n, REPORTING_REPEATS, ALPHA, rng)
        means = plot_reporting(reports, reference, n, out, label, subtitle)
        expectations.append(means)

    plot_expectations(expectations, out, label, subtitle)
