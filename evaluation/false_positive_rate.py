"""Rainbow vs Rainbow false-positive rates for Welch and bootstrap tests."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np
from scipy.stats import ttest_ind


ALPHA = 0.05

def bootstrap_false_positives(group_a, group_b, resamples, rng):
    """Use a 90% percentile CI to test the one-sided hypothesis A > B.

    The inner bootstrap resamples each group with replacement. A significant
    improvement is found when the lower 5% percentile of A - B exceeds zero.
    """
    repeats, k = group_a.shape
    detected = np.zeros(repeats, dtype=bool)

    # Batches avoid storing all inner bootstrap samples in memory at once.
    for start in range(0, repeats, 32):
        end = min(start + 32, repeats)
        batch = end - start

        a_indices = rng.integers(k, size=(batch, resamples, k))
        b_indices = rng.integers(k, size=(batch, resamples, k))

        mean_a = np.take_along_axis(
            group_a[start:end, None, :], a_indices, axis=2
        ).mean(axis=2)
        mean_b = np.take_along_axis(
            group_b[start:end, None, :], b_indices, axis=2
        ).mean(axis=2)

        # A 90% two-sided CI has a 5% lower tail, matching the one-sided test.
        lower_bound = np.quantile(mean_a - mean_b, ALPHA, axis=1)
        detected[start:end] = lower_bound > 0

    return 100 * detected.mean()


def false_positive_rates(scores, k, repeats, resamples, outer_rng, bootstrap_rng):
    """Run both methods on exactly the same sampled groups."""
    # The 2k selected seeds are distinct; A and B never overlap.
    samples = np.array([
        outer_rng.choice(scores, size=2 * k, replace=False)
        for _ in range(repeats)
    ])
    group_a = samples[:, :k]
    group_b = samples[:, k:]

    # Welch's one-sided t-test: H1 = mean(A) > mean(B).
    se_squared = group_a.var(axis=1, ddof=1) / k + group_b.var(axis=1, ddof=1) / k
    valid = se_squared > 1e-24
    welch_detected = np.zeros(repeats, dtype=bool)

    if valid.any():
        p_values = ttest_ind(
            group_a[valid], group_b[valid],
            axis=1, equal_var=False, alternative="greater"
        ).pvalue
        welch_detected[valid] = np.isfinite(p_values) & (p_values < ALPHA)

    # Bootstrap confidence interval test on those same outer samples.
    bootstrap_rate = bootstrap_false_positives(
        group_a, group_b, resamples, bootstrap_rng
    )
    return 100 * welch_detected.mean(), bootstrap_rate


def make_plot(results, output, repeats, resamples, seed, dpi):
    outer_rng = np.random.default_rng(seed)
    bootstrap_rng = np.random.default_rng(seed + 1)
    fig, ax = plt.subplots(figsize=(10.5, 6))
    largest_k = 0
    highest_rate = 0
    environment_lines = []

    for (kind, setup, game), scores in results.items():
        # Non-overlapping groups require at least 2k observed Rainbow runs.
        ks = list(range(2, len(scores) // 2 + 1))
        if not ks:
            continue

        rates = [
            false_positive_rates(scores, k, repeats, resamples, outer_rng, bootstrap_rng)
            for k in ks
        ]
        welch_rates, bootstrap_rates = zip(*rates)
        game_name = game.replace("MinAtar_", "").replace("-v0", "").replace("-v1", "")

        # Both methods have the same environment color but different line styles.
        line, = ax.plot(
            ks, welch_rates, "o-", linewidth=2, markersize=4,
            label=f"{game_name} ({kind}, {setup})"
        )
        ax.plot(ks, bootstrap_rates, "--", linewidth=2, color=line.get_color())
        environment_lines.append(line)

        largest_k = max(largest_k, ks[-1])
        highest_rate = max(highest_rate, max(welch_rates), max(bootstrap_rates))

    if largest_k == 0:
        plt.close(fig)
        print("Not enough Rainbow runs: each game needs at least 4 seeds at a shared frame.")
        return

    # Dotted black line is distinct from the dashed bootstrap curves.
    ax.axhline(5, color="#333333", linestyle=":", linewidth=1.7)
    ax.set_xticks(np.arange(2, largest_k + 1))
    ax.set_xlim(1.7, largest_k + 0.35)
    ax.set_ylim(0, min(100, max(15, highest_rate + 5)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.0f}%"))
    ax.set_xlabel("Runs per group (k)")
    ax.set_ylabel("False-positive rate (%)")
    ax.set_title("Rainbow vs Rainbow: false-positive rates (one-sided, α = 0.05)\n"
                 f"{repeats:,} random splits per k; no overlap between groups")
    ax.grid(alpha=0.2)

    # Explain colors and line styles separately without doubling the legend size.
    method_lines = [
        Line2D([0], [0], color="#333333", lw=2, linestyle="-", label="Welch t-test"),
        Line2D([0], [0], color="#333333", lw=2, linestyle="--", label="Bootstrap 90% CI"),
        Line2D([0], [0], color="#333333", lw=1.7, linestyle=":", label="Nominal 5%"),
    ]
    ax.legend(handles=environment_lines + method_lines,
              loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=9)
    fig.tight_layout()

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {output}")
