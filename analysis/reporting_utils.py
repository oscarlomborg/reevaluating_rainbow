"""Conditional results and figures shared by the two reporting studies."""

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from config import REPORT_LABELS, REPORT_COLORS, SAMPLE_SIZES, GAME_ORDER
from utils import save_plot


def reporting_counts(first, second):
    """Select the more favorable total only after counting across games."""
    return first, np.maximum(first, second)

def conditional_results(reports, reference, game_count):
    """Estimate the distribution of reference or true counts for each reported count."""
    x = np.arange(game_count + 1)
    totals = np.zeros((2, len(x)), dtype=int)
    probabilities = np.full((2, len(x), len(x)), np.nan)
    expectations = np.full((2, len(x)), np.nan)

    for p, reported in enumerate(reports):
        for k in x:
            # Columns are comparisons in the data and true counts in the simulation.
            # Count how often each column reported k successes.
            frequencies = (reported == k).sum(axis=0)
            totals[p, k] = frequencies.sum()

            # An unobserved count has no conditional distribution.
            if totals[p, k] == 0:
                continue

            for j in x:
                matches = frequencies[reference == j].sum()
                probabilities[p, k, j] = matches / totals[p, k]

            expectations[p, k] = np.sum(x * probabilities[p, k])

    return totals, probabilities, expectations

def plot_histograms(probs, totals, n, out, count_label, subtitle):
    """Compare the two reporting procedures for each possible count."""
    x = np.arange(probs.shape[1])
    rows = (len(x) + 2) // 3
    fig, axes = plt.subplots(rows, 3, figsize=(12, 3.5 * rows), sharey=True, squeeze=False)
    for ax in axes.flat[len(x):]:
        ax.set_visible(False)
    for k, ax in zip(x, axes.flat):
        for p, offset in enumerate([-0.18, 0.18]):
            ax.bar(x + offset, probs[p, k], width=0.36, color=REPORT_COLORS[p], label=REPORT_LABELS[p])

        # The dashed line marks agreement with the reported count.
        ax.axvline(k, color="gray", linestyle="--")
        ax.set_title(f"Reported {k}/{x[-1]}\nN = {totals[0,k]:,} / {totals[1,k]:,}")
        ax.set_xticks(x)
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=0.2)

    axes[0, 0].legend()
    fig.supxlabel(count_label)
    fig.supylabel("Conditional frequency")
    fig.suptitle(f"{n} seeds per group (N: non-selective / selective)\n{subtitle}")
    fig.tight_layout()
    save_plot(fig, out / f"histograms_n{n}.png")

def plot_matrices(probs, totals, n, out, count_label, subtitle):
    """Each observed row gives a distribution over reference or true counts."""
    x = np.arange(probs.shape[1])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#eeeeee")

    for p, ax in enumerate(axes):
        ax.imshow(probs[p], cmap=cmap, vmin=0, vmax=1)
        for k in x:
            for j in x:
                value = probs[p, k, j]
                label = "-" if np.isnan(value) else f"{value:.0%}"
                color = "white" if value > 0.55 else "black"
                ax.text(j, k, label, ha="center", va="center", color=color)

            # Outline the cells where reported and reference or true counts agree.
            ax.add_patch(plt.Rectangle((k - 0.5, k - 0.5), 1, 1, fill=False, edgecolor="tab:orange"))

        ax.set_title(REPORT_LABELS[p])
        ax.set_xticks(x)
        ax.set_yticks(x, [f"{k} (N={totals[p,k]:,})" for k in x])
        ax.set_xlabel(count_label)
        ax.set_ylabel("Reported count (A)")

    fig.suptitle(f"Conditional probabilities | {n} seeds per group\n{subtitle}")
    fig.tight_layout()
    save_plot(fig, out / f"conditional_matrices_n{n}.png")

def plot_expectations(expectations, out, count_label, subtitle):
    """Show the conditional mean for each reported count."""
    sizes = SAMPLE_SIZES
    fig, axes = plt.subplots(1, len(sizes), figsize=(5 * len(sizes), 5), squeeze=False)
    for ax, means, n in zip(axes.flat, expectations, sizes):
        x = np.arange(means.shape[1])
        ax.plot(x, x, "--", color="gray", label="Perfect agreement")
        for p in range(2):
            ax.plot(x, means[p], "o-", color=REPORT_COLORS[p], label=REPORT_LABELS[p])
        ax.set_title(f"{n} seeds")
        ax.set_xlabel("Reported success count")
        ax.set_xticks(x)
        ax.set_yticks(x)
        ax.set_aspect("equal")
        ax.grid(alpha=0.2)

    axes[0, 0].set_ylabel("Expected " + count_label[0].lower() + count_label[1:])
    axes[0, 0].legend()
    fig.suptitle(f"Calibration of reported success counts\n{subtitle}")
    fig.tight_layout()
    save_plot(fig, out / "conditional_expectation_curves.png")

def plot_reporting(reports, reference, n, out, count_label, subtitle):
    """Pool the rows, draw both conditional plots and return their means."""
    totals, probs, means = conditional_results(reports, reference, len(GAME_ORDER))
    plot_histograms(probs, totals, n, out, count_label, subtitle)
    plot_matrices(probs, totals, n, out, count_label, subtitle)
    return means
