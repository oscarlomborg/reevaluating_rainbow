"""Empirical one-sided Welch detection-rate heatmaps for Section 4.2."""

import warnings
import numpy as np
from scipy.stats import ttest_ind

from config import COMPARISONS, GAME_ORDER
from utils import (group_by_setup, final_scores, pretty_game, sorted_games,
                   keyed_rng, safe_name, save_plot)
import matplotlib.pyplot as plt


def detection_rates(rainbow, compared, n, repeats, alpha, rng):
    """Estimate the detection rate from repeated random groups of n runs."""
    x = np.array([rng.choice(rainbow, n, replace=False) for _ in range(repeats)])
    y = np.array([rng.choice(compared, n, replace=False) for _ in range(repeats)])

    # H1: mean(Rainbow) > mean(comparison).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        p = ttest_ind(x, y, axis=1, equal_var=False, alternative="greater").pvalue

    # A test with zero estimated standard error is undefined.
    valid = np.isfinite(p) & ((x.var(axis=1, ddof=1) + y.var(axis=1, ddof=1)) > 0)
    return 100 * np.mean(valid & (p < alpha))


def plot_heatmap(matrix, games, n, repeats, alpha, path, dpi):
    fig, ax = plt.subplots(figsize=(11.2, 5.3))
    image = ax.imshow(matrix, vmin=0, vmax=100, cmap="YlGnBu", aspect="auto")

    ax.set_xticks(range(len(games)), [pretty_game(g) for g in games],
                  rotation=15, ha="right")
    ax.set_yticks(range(len(COMPARISONS)), [label for _, label, _ in COMPARISONS])

    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = matrix[row, col]
            ax.text(col, row, f"{value:.0f}%", ha="center", va="center",
                    color="white" if value > 55 else "black")

    ax.axhline(len(COMPARISONS) - 1.5, color="black", linewidth=1)
    ax.set_title(f"{n} independent runs per algorithm\n"
                 f"One-sided Welch: Rainbow > comparison, {repeats:,} selections "
                 f"(α = {alpha:g})")
    fig.colorbar(image, ax=ax, shrink=0.85, label="Significant comparisons (%)")
    fig.tight_layout()
    save_plot(fig, path, dpi)


def plot_detection_rates(data, final_frames, output, repeats, seed, dpi,
                         sample_sizes=(3, 5, 10), alpha=0.05, reference_seeds=20):
    """Generate heatmaps using the final checkpoints set by run_evaluation."""
    if repeats < 1 or not 0 < alpha < 1:
        raise ValueError("Use positive repetitions and 0 < alpha < 1.")
    if any(n < 2 or n > reference_seeds for n in sample_sizes):
        raise ValueError("Sample sizes must be between 2 and the reference seed count.")

    for (kind, setup), models in group_by_setup(data).items():
        games = sorted_games({game for _, game in models})
        if [pretty_game(g) for g in games] != GAME_ORDER:
            raise ValueError(f"{kind}/{setup}: expected the five MinAtar environments.")

        # Use the same seed-level final results as the performance analysis.
        scores = {}
        for game in games:
            frame = final_frames.get((kind, game))
            if frame is None:
                raise ValueError(f"{game}: no common evaluation checkpoint.")

            for experiment in ["rainbow", *[name for name, _, _ in COMPARISONS]]:
                seeds = models.get((experiment, game), {})
                if len(seeds) != reference_seeds:
                    raise ValueError(f"{game}/{experiment}: expected {reference_seeds} runs.")
                scores[experiment, game] = final_scores(seeds, frame)

        for n in sample_sizes:
            matrix = np.zeros((len(COMPARISONS), len(games)))
            for col, game in enumerate(games):
                for row, (experiment, _, _) in enumerate(COMPARISONS):
                    rng = keyed_rng(seed, (game, experiment, n, "detection"))
                    matrix[row, col] = detection_rates(
                        scores["rainbow", game], scores[experiment, game],
                        n, repeats, alpha, rng
                    )

            folder = output / "detection_rates" / safe_name(f"{kind}_{setup}")
            path = folder / f"random_{n}_significant_rate.png"
            plot_heatmap(matrix, games, n, repeats, alpha, path, dpi)
