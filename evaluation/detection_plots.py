"""Detection-rate plots based on simulated studies with replacement."""

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
from scipy.stats import ttest_ind

from config import COLORS, COMPARISONS
from utils import (final_scores, group_by_game_and_setup, keyed_rng,
                   pretty_game, safe_name, save_plot)


def draw_detection_method_plot(kind, setup, game, summary_rows,
                               metric, title, out_path, dpi):
    """Separate detection-frequency plot for one statistical method."""
    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    plotted = False
    max_k = 2

    for exp, label, _ in COMPARISONS:
        rows = sorted(
            (r for r in summary_rows if r["compared_experiment"] == exp),
            key=lambda r: r["n_seeds_per_group"]
        )
        if not rows:
            continue
        ks = [r["n_seeds_per_group"] for r in rows]
        percentages = [r[metric] for r in rows]
        ax.plot(ks, percentages, "o-", linewidth=2.0, markersize=4,
                label=label, color=COLORS.get(exp, "#4477AA"))
        max_k = max(max_k, max(ks))
        plotted = True

    if not plotted:
        plt.close(fig)
        return

    ax.set_xticks(np.arange(2, max_k + 1))
    ax.set_xlim(1.7, max_k + 0.35)
    ax.set_ylim(0, 100)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_xlabel("Simulated runs per algorithm (k)")
    ax.set_ylabel("Outer samples detecting an effect (%)")
    ax.set_title(f"{pretty_game(game)} ({kind})\n{title}")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1),
              frameon=True, fontsize=9)
    fig.tight_layout()
    save_plot(fig, out_path, dpi)


def detection_rates(rainbow, compared, k, repeats, resamples, rng):
    """Percentage detected by a Welch test and a 90% bootstrap interval.

    Both tests use the same randomly simulated k-run studies.
    """
    # First simulate independent training runs for each algorithm.
    xs = np.empty((repeats, k))
    ys = np.empty((repeats, k))
    for i in range(repeats):
        xs[i] = rainbow[rng.choice(len(rainbow), size=k, replace=True)]
        ys[i] = compared[rng.choice(len(compared), size=k, replace=True)]

    # A zero standard error should not count as a statistically detected effect.
    se2 = xs.var(axis=1, ddof=1) / k + ys.var(axis=1, ddof=1) / k
    valid = np.isfinite(se2) & (se2 > 1e-24)
    welch_detected = np.zeros(repeats, dtype=bool)
    if valid.any():
        p = ttest_ind(xs[valid], ys[valid], axis=1,
                      equal_var=False, alternative="greater").pvalue
        welch_detected[valid] = np.isfinite(p) & (p < 0.05)

    ci_detected = np.zeros(repeats, dtype=bool)
    for start in range(0, repeats, 8):
        end = min(start + 8, repeats)
        count = end - start
        ix = rng.integers(k, size=(count, resamples, k))
        iy = rng.integers(k, size=(count, resamples, k))
        boot_x = np.take_along_axis(xs[start:end, None, :], ix, axis=2).mean(axis=2)
        boot_y = np.take_along_axis(ys[start:end, None, :], iy, axis=2).mean(axis=2)
        low, high = np.quantile(boot_x - boot_y, [0.05, 0.95], axis=1)
        ci_detected[start:end] = (low > 0) | (high < 0)

    return 100 * welch_detected.mean(), 100 * ci_detected.mean()


def plot_detection_rates(data, final_frames, output, repeats, resamples, seed, dpi):
    """Save separate plots for the Welch test and bootstrap detection rates."""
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
            # Use all possible sample counts from k=2 up to the smaller group.
            for k in range(2, min(len(rainbow), len(compared)) + 1):
                rng = keyed_rng(seed, (kind, setup, game, exp, k, "detection"))
                welch, ci = detection_rates(rainbow, compared, k, repeats, resamples, rng)
                rows.append({
                    "compared_experiment": exp,
                    "n_seeds_per_group": k,
                    "welch_detection_rate_percent": welch,
                    "bootstrap_ci_detection_rate_percent": ci,
                })

        if rows:
            filename = safe_name(f"{kind}_{setup}_{pretty_game(game)}") + ".png"
            draw_detection_method_plot(
                kind, setup, game, rows, "welch_detection_rate_percent",
                "One-sided Welch t-test: Rainbow > comparison (p < 0.05)",
                output / "seed_count_welch_ttest" / filename, dpi
            )
            draw_detection_method_plot(
                kind, setup, game, rows, "bootstrap_ci_detection_rate_percent",
                "90% bootstrap CI excludes zero (either direction)",
                output / "seed_count_bootstrap_ci_detection" / filename, dpi
            )
