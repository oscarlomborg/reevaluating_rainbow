"""Compare Rainbow against Rainbow using Welch and bootstrap CI tests.

Both tests use the same pairs of non-overlapping Rainbow seed groups.
The output is one PNG with no extra CSV files.

Example:
    python rainbow_vs_rainbow.py --csv experiments/minatar/base20/mean_returns.csv
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np
from scipy.stats import ttest_ind


ALPHA = 0.05

def load_rainbow_scores(csv_path, env_type=None, setups=None):
    """Use Rainbow scores at the last evaluation frame shared by all runs."""
    frames = defaultdict(lambda: defaultdict(set))
    rainbow = defaultdict(lambda: defaultdict(dict))

    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            kind = row["env_type"].strip()
            setup = row["setup"].strip()
            if env_type and kind != env_type:
                continue
            if setups and setup not in setups:
                continue

            game = row["environment"].strip()
            experiment = row["experiment"].strip()
            seed = int(row["seed"])
            frame = int(row["frame"])

            frames[(kind, game)][(setup, experiment, seed)].add(frame)
            if experiment == "rainbow":
                rainbow[(kind, setup, game)][seed][frame] = float(row["mean_return"])

    results = {}
    for (kind, setup, game), seeds in sorted(rainbow.items()):
        shared_frames = set.intersection(*frames[(kind, game)].values())
        if shared_frames:
            last_frame = max(shared_frames)
            results[(kind, setup, game)] = np.array(
                [run[last_frame] for _, run in sorted(seeds.items())], dtype=float
            )
    return results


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
        print(f"{game_name}: Welch {welch_rates[-1]:.1f}%, bootstrap {bootstrap_rates[-1]:.1f}% at k={ks[-1]}")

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True, help="Input mean_returns.csv")
    parser.add_argument("--output", type=Path,
                        default=Path("rainbow_vs_rainbow_false_positive_rate.png"))
    parser.add_argument("--repeats", type=int, default=5000,
                        help="Number of random Rainbow splits per k")
    parser.add_argument("--bootstrap-resamples", type=int, default=2000,
                        help="Inner bootstrap samples for each split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--env-type", help="Optional filter, e.g. minatar")
    parser.add_argument("--setup", action="append", help="Optional setup filter")
    args = parser.parse_args()

    scores = load_rainbow_scores(args.csv, args.env_type, args.setup)
    make_plot(scores, args.output, args.repeats, args.bootstrap_resamples,
              args.seed, args.dpi)


if __name__ == "__main__":
    main()
