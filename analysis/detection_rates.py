"""Estimate how often Rainbow significantly outperforms each comparison."""

import matplotlib.pyplot as plt
import numpy as np

from config import COMPARISONS, LABELS, ALPHA, SAMPLE_SIZES, DETECTION_REPEATS, RANDOM_SEED
from utils import final_scores, pretty_game, welch, save_plot, sorted_games


def detection_rates(rainbow, compared, n, repeats, alpha, rng):
    """Return the percentage of repetitions with a significant improvement."""
    # Each row contains n distinct runs. Runs can reappear in later rows
    x = np.array([rng.choice(rainbow, n, replace=False) for _ in range(repeats)])
    y = np.array([rng.choice(compared, n, replace=False) for _ in range(repeats)])

    # Run a one-sided Welch test for each row, testing whether Rainbow scores higher
    detected = welch(x, y) < alpha
    return 100 * detected.mean()


def plot_heatmap(matrix, games, n, repeats, alpha, path):
    """Show detection rates for one sample size."""
    fig, ax = plt.subplots(figsize=(11.2, 5.3))

    # Use the same color scale for all sample sizes
    image = ax.imshow(matrix, vmin=0, vmax=100, cmap="YlGnBu", aspect="auto")
    labels = [LABELS[exp] for exp in COMPARISONS]
    ax.set_xticks(range(len(games)), [pretty_game(game) for game in games],
                  rotation=15, ha="right")
    ax.set_yticks(range(len(labels)), labels)

    # Use white text on darker cells
    for row in range(len(labels)):
        for col in range(len(games)):
            rate = matrix[row, col]
            color = "white" if rate > 55 else "black"
            ax.text(col, row, f"{rate:.0f}%", ha="center", va="center", color=color)

    # Separate DQN from the six ablations
    ax.axhline(len(labels) - 1.5, color="black", linewidth=1)
    fig.colorbar(image, ax=ax, shrink=0.85, label="Significant comparisons (%)")
    fig.tight_layout()
    save_plot(fig, path)

def plot_detection_rates(final, folder):
    """Create one heatmap for each number of training runs."""
    games = sorted_games(final["environment"].unique())
    for n in SAMPLE_SIZES:
        rng = np.random.default_rng([RANDOM_SEED, 4, n])
        # Rows are comparisons and columns are games
        matrix = np.zeros((len(COMPARISONS), len(games)))

        for col, game in enumerate(games):
            rainbow = final_scores(final, game, "rainbow")

            for row, experiment in enumerate(COMPARISONS):
                compared = final_scores(final, game, experiment)
                matrix[row, col] = detection_rates(rainbow, compared, n, DETECTION_REPEATS, ALPHA, rng)

        path = folder / f"random_{n}_significant_rate.png"
        plot_heatmap(matrix, games, n, DETECTION_REPEATS, ALPHA, path)
