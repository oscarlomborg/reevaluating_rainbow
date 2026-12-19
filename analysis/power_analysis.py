"""Estimate the power of a one-sided Welch test using simulated returns."""

import matplotlib.pyplot as plt
import numpy as np

from config import (ALPHA, POWER_REPEATS, POWER_SAMPLE_SIZES, RANDOM_SEED,
                    POWER_MAX_D, POWER_POINTS, TARGET_POWER)
from utils import save_plot, welch


def plot_power_analysis(output):
    rng = np.random.default_rng([RANDOM_SEED, 7])

    # Include d = 0 to measure the null rejection rate.
    effect_sizes = np.linspace(0, POWER_MAX_D, POWER_POINTS)
    fig, ax = plt.subplots(figsize=(8, 5))

    # Each curve represents n independent runs per algorithm.
    for n in POWER_SAMPLE_SIZES:
        power = []

        for d in effect_sizes:
            # Each row is one experiment. Both populations have standard deviation 1.
            rainbow = rng.normal(d, 1, size=(POWER_REPEATS, n))
            ablation = rng.normal(0, 1, size=(POWER_REPEATS, n))

            # Test whether Rainbow has a higher mean in each experiment.
            p_values = welch(rainbow, ablation)

            # At d = 0 the rejection rate estimates the false-positive rate.
            # At d > 0 it estimates statistical power.
            power.append(np.mean(p_values < ALPHA))

        ax.plot(effect_sizes, power, label=f"n = {n}")

    # Show the target power and the nominal significance level.
    ax.axhline(TARGET_POWER, color="gray", linestyle="--", label=f"{TARGET_POWER:.0%} power")
    ax.axhline(ALPHA, color="gray", linestyle=":", label=f"Nominal level ({ALPHA:g})")
    ax.set_xlabel("Standardized effect size (d)")
    ax.set_ylabel("Probability of rejecting the null hypothesis")
    ax.set_title("Statistical power as a function of effect size")
    ax.set_xlim(effect_sizes[0], effect_sizes[-1])
    ax.set_ylim(0, 1.02)
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    save_plot(fig, output / "power_analysis.png")
