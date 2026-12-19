"""Compare the final returns of DQN and the six ablations with Rainbow."""

import matplotlib.pyplot as plt
import numpy as np

from bootstrap_utils import bootstrap_relative_ci, relative_difference
from config import COLORS, COMPARISONS, LABELS, RANDOM_SEED, CI_LEVEL
from utils import final_scores, pretty_game, save_plot, sorted_games


def draw_effect_heatmap(kind, setup, games, effects, lower, upper, path):
    """Show relative differences and their bootstrap intervals."""
    fig, ax = plt.subplots(figsize=(13.5, 7.2))

    # A symmetric scale puts zero at the center of the color map
    limit = max(1, np.max(np.abs([effects, lower, upper])))
    image = ax.imshow(effects, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")

    # Show the estimated difference above its confidence interval
    for row in range(len(COMPARISONS)):
        for col in range(len(games)):
            effect = effects[row, col]
            interval = f"({lower[row, col]:+.1f}%, {upper[row, col]:+.1f}%)"
            color = "white" if abs(effect) >= 0.6 * limit else "black"
            ax.text(col, row - 0.14, f"{effect:+.1f}%", ha="center", va="center",
                    color=color, fontweight="bold")
            ax.text(col, row + 0.18, interval, ha="center", va="center",
                    color=color, fontsize=12)

    # Separate the DQN baseline from the six ablations
    ax.axhline(len(COMPARISONS) - 1.5, color="black", linewidth=2)
    labels = [LABELS[exp] for exp in COMPARISONS]
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xticks(range(len(games)), [pretty_game(game) for game in games])
    ax.set_xlabel("MinAtar environment")
    fig.colorbar(image, ax=ax, label="Relative difference in mean final return (%)")
    fig.tight_layout()
    save_plot(fig, path)


def draw_normalized_comparison_bars(kind, setup, games, values, lower, upper, path):
    """Show each mean return as a percentage of Rainbow's mean return."""
    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(games))
    width = 0.84 / len(COMPARISONS)

    for row, experiment in enumerate(COMPARISONS):
        # Center the seven bars around each game's tick mark
        offset = (row - (len(COMPARISONS) - 1) / 2) * width
        positions = x + offset

        # Bars extend up or down from Rainbow's score of 100%
        ax.bar(positions, values[row] - 100, bottom=100, width=0.92 * width,
               color=COLORS[experiment], label=LABELS[experiment], edgecolor="#353535", linewidth=0.7)

        # Draw the bootstrap endpoints directly since intervals can be asymmetric
        ax.vlines(positions, lower[row], upper[row], color="black", linewidth=1.1)
        ax.plot(positions, lower[row], "k_")
        ax.plot(positions, upper[row], "k_")

        # Place each percentage just beyond its interval
        for col, position in enumerate(positions):
            value = values[row, col]
            if value >= 100:
                edge = max(value, upper[row, col])
                gap, alignment = 4, "bottom"
            else:
                edge = min(value, lower[row, col])
                gap, alignment = -4, "top"

            ax.annotate(f"{value:.1f}%", (position, edge), xytext=(0, gap),
                        textcoords="offset points", ha="center", va=alignment,
                        fontsize=12, rotation=90)

    # Separate the games and leave room for the percentage labels
    for boundary in x[:-1] + 0.5:
        ax.axvline(boundary, color="gray", alpha=0.6)
    ax.axhline(100, color="black", linewidth=1.3)
    ax.margins(y=0.2)
    ax.set_xticks(x, [pretty_game(game) for game in games])
    ax.set_xlabel("MinAtar environment")
    ax.set_ylabel("Mean final return (% of Rainbow)")
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.17)
    fig.legend(loc="lower center", ncol=7, frameon=False, columnspacing=1.2, handlelength=1.6)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save_plot(fig, path)


def plot_relative_performance(final, output, name):
    """Calculate each comparison once and use it in both figures."""
    rng = np.random.default_rng([RANDOM_SEED, 3])
    kind = final["env_type"].iloc[0]
    setup = final["setup"].iloc[0]
    games = sorted_games(final["environment"].unique())

    # Each row represents a comparison and each column a game.
    shape = (len(COMPARISONS), len(games))
    effects = np.zeros(shape)
    lower = np.zeros(shape)
    upper = np.zeros(shape)

    for col, game in enumerate(games):
        rainbow = final_scores(final, game, "rainbow")
        baseline = rainbow.mean()

        for row, experiment in enumerate(COMPARISONS):
            scores = final_scores(final, game, experiment)

            # A positive difference means the comparison scored higher.
            effects[row, col] = relative_difference(baseline, scores.mean())
            lower[row, col], upper[row, col] = bootstrap_relative_ci(rainbow, scores, rng)

    heatmap = output / "rainbow_effect_heatmaps" / f"{name}.png"
    bars = output / "normalized_comparison_bars" / f"{name}_all_environments.png"

    # A difference of -10% in the heatmap corresponds to 90% in the bar plot.
    draw_effect_heatmap(kind, setup, games, effects, lower, upper, heatmap)
    draw_normalized_comparison_bars(kind, setup, games, 100 + effects, 100 + lower, 100 + upper, bars)
