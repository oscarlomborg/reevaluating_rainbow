"""How the estimated Rainbow effect changes with the number of runs."""

import matplotlib.pyplot as plt
import numpy as np

from config import COLORS, COMPARISONS, SEED_COUNTS
from utils import (final_scores, group_by_game_and_setup, keyed_rng,
                   pretty_game, safe_name, save_plot)


def draw_seed_count_forest_plot(kind, setup, game, summary_rows, out_path, dpi):
    """Forest plot: one point and horizontal 90% range per N and comparison."""
    fig, ax = plt.subplots(figsize=(11.5, 6.6))
    present = [item for item in COMPARISONS
               if any(r["compared_experiment"] == item[0] for r in summary_rows)]
    if not present:
        plt.close(fig)
        return

    present_counts = [n for n in SEED_COUNTS
                      if any(r["n_seeds_per_group"] == n for r in summary_rows)]
    ybase = np.arange(len(present_counts), 0, -1, dtype=float)
    offsets = (np.linspace(-0.28, 0.28, len(present))
               if len(present) > 1 else np.array([0.0]))

    for boundary in np.arange(1.5, len(present_counts), 1.0):
        ax.axhline(boundary, color="#777777", linewidth=0.9, alpha=0.55, zorder=0)
    ax.axhline(0.5, color="#777777", linewidth=0.9, alpha=0.55, zorder=0)
    ax.axvline(0, color="#333333", ls="--", lw=1.0, alpha=0.75, zorder=0)

    for offset, (experiment, label, _) in zip(offsets, present):
        rows = {r["n_seeds_per_group"]: r for r in summary_rows
                if r["compared_experiment"] == experiment}
        color = COLORS.get(experiment, "#4477AA")
        first = True
        for y, n in zip(ybase, present_counts):
            rec = rows.get(n)
            if rec is None:
                continue
            center = rec["bootstrap_mean_effect"]
            lo, hi = rec["ci90_lower"], rec["ci90_upper"]
            yy = y + offset
            ax.hlines(yy, lo, hi, color=color, linewidth=1.8, zorder=2)
            ax.vlines([lo, hi], yy - 0.047, yy + 0.047,
                      color=color, linewidth=1.8, zorder=2)
            ax.scatter(center, yy, color=color, s=32, zorder=3,
                       label=label if first else None)
            first = False

    ax.set_yticks(ybase)
    ax.set_yticklabels([f"{n} runs" for n in present_counts])
    ax.set_xlabel("Rainbow - comparison: mean-return difference")
    ax.set_ylabel("Runs sampled per configuration (N)")
    ax.set_title(
        f"{pretty_game(game)} ({kind}, {setup})\n"
        "Expected N-run effects and 90% bootstrap percentile ranges"
    )
    ax.grid(axis="x", alpha=0.18)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=9, frameon=True)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save_plot(fig, out_path, dpi)


def bootstrap_n_run_effects(rainbow, compared, n, resamples, rng):
    """Simulate N-run experiments and find the central 90% effect range."""
    effects = np.empty(resamples)
    # Batches avoid holding all 100,000 resamples in memory at once.
    for start in range(0, resamples, 10_000):
        end = min(start + 10_000, resamples)
        count = end - start
        ix = rng.integers(0, len(rainbow), size=(count, n))
        iy = rng.integers(0, len(compared), size=(count, n))
        effects[start:end] = rainbow[ix].mean(axis=1) - compared[iy].mean(axis=1)

    low, high = np.quantile(effects, [0.05, 0.95])
    return float(effects.mean()), float(low), float(high)


def plot_seed_count_forest(data, final_frames, output, resamples, seed, dpi):
    """Make a forest plot for each environment and setup."""
    for (kind, setup, game), models in group_by_game_and_setup(data).items():
        frame = final_frames.get((kind, game))
        if frame is None or "rainbow" not in models:
            continue

        rainbow = final_scores(models["rainbow"], frame)
        rows = []
        for exp, label, _ in COMPARISONS:
            if exp not in models:
                continue
            compared = final_scores(models[exp], frame)

            # Only show seed counts available in both training configurations.
            for n in SEED_COUNTS:
                if n > min(len(rainbow), len(compared)):
                    continue
                rng = keyed_rng(seed, (kind, setup, game, exp, n, "n_run_bootstrap"))
                mean, lower, upper = bootstrap_n_run_effects(
                    rainbow, compared, n, resamples, rng
                )
                rows.append({
                    "compared_experiment": exp,
                    "n_seeds_per_group": n,
                    "bootstrap_mean_effect": mean,
                    "ci90_lower": lower,
                    "ci90_upper": upper,
                })

        if rows:
            filename = safe_name(f"{kind}_{setup}_{pretty_game(game)}") + ".png"
            draw_seed_count_forest_plot(
                kind, setup, game, rows,
                output / "seed_count_bootstrap_forest" / filename, dpi
            )
