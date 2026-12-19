"""Learning curves and final returns for the five MinAtar games"""

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from bootstrap_utils import bootstrap_mean_ci
from config import COLORS, LABELS, MARKERS, RANDOM_SEED, CI_LEVEL, EXPERIMENTS
from utils import pretty_game, save_plot, sorted_games

def game_panels():
    """Arrange the five games in three rows, with the last game centered."""
    fig = plt.figure(figsize=(8, 8))
    grid = fig.add_gridspec(3, 4, left=0.095, right=0.99, top=0.98,
                            bottom=0.19, wspace=0.55, hspace=0.46)

    # Each panel spans two columns. Shift the last one by one column.
    panels = [
        fig.add_subplot(grid[0, 0:2]),
        fig.add_subplot(grid[0, 2:4]),
        fig.add_subplot(grid[1, 0:2]),
        fig.add_subplot(grid[1, 2:4]),
        fig.add_subplot(grid[2, 1:3]),
    ]
    return fig, panels

def draw_violin(ax, x, values, color, lower, upper, jitter, small=False):
    """Draw one configuration and its individual training runs"""
    violin = ax.violinplot(values, positions=[x], widths=0.75, showextrema=False)
    body = violin["bodies"][0]
    body.set_facecolor(color)
    body.set_edgecolor("#444444")
    body.set_alpha(0.45)

    # Spread the points horizontally so overlapping runs are easier to see
    ax.scatter(x + jitter, values, color=color, edgecolor="#333333",
               linewidth=0.25 if small else 0.45, s=6 if small else 26, zorder=3, label="Individual seeds")

    # The horizontal line marks the median across runs
    ax.hlines(np.median(values), x - 0.25, x + 0.25, color="black", linewidth=1.4 if small else 2, zorder=4, label="Median")

    # The diamond marks the mean and the vertical line shows the interval
    ax.vlines(x, lower, upper, color="#ba2525", linewidth=1.2 if small else 1.7, zorder=5)
    ax.plot([x, x], [lower, upper], "_", markersize=4 if small else 6, color="#ba2525", zorder=5)
    ax.plot(x, values.mean(), "D", color="#ba2525", markersize=3 if small else 5,
            zorder=6, label=f"Mean ({CI_LEVEL:.0%} bootstrap CI)")

def plot_performance(data, final, output):
    """Save learning curves and violin plots, then return one summary row per model and game"""
    summary = []

    # All runs share the final checkpoint
    frame = int(final["frame"].iloc[0])
    games = sorted_games(data["environment"].unique())
    rng = np.random.default_rng([RANDOM_SEED, 1])
    # Moving the points must never change a confidence interval
    jitter_rng = np.random.default_rng([RANDOM_SEED, 2])

    combined, panels = game_panels()
    violins, violin_panels = game_panels()

    for j, game in enumerate(games):
        runs = data[data["environment"] == game]
        kind = runs["env_type"].iloc[0]
        setup = runs["setup"].iloc[0]
        title = f"{pretty_game(game)} ({kind})"
        filename = f"{pretty_game(game)}" + ".png"

        # Create separate learning curve and violin figures for this game
        curve_fig, curve = plt.subplots(figsize=(10, 5.5))
        violin_fig, violin = plt.subplots(figsize=(11.6, 6))
        panel = panels[j]
        small_violin = violin_panels[j]
        labels = []

        # Process Rainbow, DQN and each ablation separately
        for i, experiment in enumerate(EXPERIMENTS):
            group = runs[runs["experiment"] == experiment]
            color = COLORS[experiment]
            label = LABELS[experiment]
            labels.append(label)

            # Each row is a complete training run, each column a checkpoint
            table = group.pivot(index="seed", columns="frame", values="mean_return")

            # Express training steps in millions for the x-axis
            steps = table.columns.to_numpy() / 1e6
            scores = table.to_numpy()

            # Average down each column to get one mean per checkpoint
            means = scores.mean(axis=0)

            # Resample entire runs to estimate an interval at each checkpoint
            lower, upper = bootstrap_mean_ci(scores, rng)

            # Use the same estimates in both learning curve figures
            for ax in (curve, panel):
                ax.fill_between(steps, lower, upper, color=color, alpha=0.16, linewidth=0)
                ax.plot(steps, means, label=label, color=color, marker=MARKERS[i],
                        markersize=2.6 if ax is panel else 4,
                        linewidth=1.1 if ax is panel else 1.5)

            # Reuse the final checkpoint interval for the violin and CSV
            values = table[frame].to_numpy()

            k = table.columns.get_loc(frame)
            # Use the same horizontal offsets in both violin figures.
            jitter = jitter_rng.uniform(-0.15, 0.15, len(values))
            draw_violin(violin, i + 1, values, color, lower[k], upper[k], jitter)
            draw_violin(small_violin, i + 1, values, color, lower[k], upper[k], jitter, small=True)

            # Store one row per game and configuration for final_summary.csv
            summary.append({
                "env_type": kind, "setup": setup, "experiment": experiment,
                "environment": game, "frame": frame, "n_seeds": len(values),
                "mean": values.mean(), "std": values.std(ddof=1),
                "median": np.median(values),
                f"mean_ci{CI_LEVEL * 100:g}_lower": lower[k],
                f"mean_ci{CI_LEVEL * 100:g}_upper": upper[k],
            })

        for ax in (curve, panel):
            ax.grid(alpha=0.18)
        curve.set_xlabel("Training steps (millions)")
        curve.set_ylabel("Return")
        curve.set_title(f"{title}: mean return across seeds ({CI_LEVEL:.0%} bootstrap CI)")
        curve.legend(ncol=2)
        # Put the game name below each panel, like a LaTeX subcaption.
        game_name = pretty_game(game).replace("SpaceInvaders", "Space Invaders")
        for ax in (panel, small_violin):
            ax.set_xlabel(f"({'abcde'[j]}) {game_name}", fontsize=11, fontweight="bold")
            ax.tick_params(labelsize=9.5, length=3)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_axisbelow(True)

        panel.set_xticks([2, 4, 6, 8, 10])
        small_violin.set_xticks(range(1, len(EXPERIMENTS) + 1))
        small_violin.grid(axis="y", alpha=0.2)
        save_plot(curve_fig, output / "learning_curves" / f"learning_{filename}")

        # Violin positions start at 1, so the labels do too
        violin.set_xticks(range(1, len(labels) + 1), labels, rotation=35, ha="right")
        violin.set_ylabel("Final mean evaluation return")
        violin.set_xlabel("Configuration")
        violin.set_title(f"{title} at {frame:,} training steps")
        violin.grid(axis="y", alpha=0.2)
        violin.set_axisbelow(True)

        # One set of legend entries covers all configurations.
        handles, names = violin.get_legend_handles_labels()
        violin.legend(handles[:3], names[:3], loc="upper left", bbox_to_anchor=(1.02, 1))
        save_plot(violin_fig, output / "violin_plots" / f"violin_{filename}")

    # One legend and one pair of axis labels for all five games.
    combined.supylabel("Mean evaluation return", x=0.005, y=0.585, fontsize=11)
    combined.supxlabel("Training steps (millions)", y=0.087, fontsize=11)
    handles, labels = panels[0].get_legend_handles_labels()
    combined.legend(handles, labels, loc="lower center", ncol=4, fontsize=10,
                    frameon=False, columnspacing=1.6, handletextpad=0.5)
    save_plot(combined, output / "learning_all_environments.png")

    # Number the configurations to avoid repeating eight long names under every panel.
    violins.supylabel("Final mean evaluation return", x=0.005, y=0.585, fontsize=11)
    keys = []
    for number, experiment in enumerate(EXPERIMENTS, start=1):
        keys.append(Patch(color=COLORS[experiment], label=f"{number}  {LABELS[experiment]}"))

    violins.legend(handles=keys, loc="lower center", bbox_to_anchor=(0.5, 0.045),
                   ncol=4, fontsize=10, frameon=False, handlelength=1, columnspacing=1.5)
    handles, names = violin_panels[0].get_legend_handles_labels()
    violins.legend(handles[:3], names[:3], loc="lower center", ncol=3, fontsize=10,
                   frameon=False, markerscale=1.4)
    save_plot(violins, output / "violin_all_environments.png")
    return summary
