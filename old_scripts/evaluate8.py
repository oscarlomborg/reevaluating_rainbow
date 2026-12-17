"""Plot MinAtar learning curves, Rainbow effects, ablation ratios, and seed-count sensitivity.

Detection-rate curves use every k in range(2, m + 1), where m is the minimum
available run count for a Rainbow/comparison pair. For each k, draw 200 hypothetical k-run experiments from the observed seed
scores WITH replacement, independently for Rainbow and each comparison.
Within each experiment, calculate a 90% percentile CI for the difference of
means using 2,000 bootstrap replicates WITH replacement. Plot the proportion
of those CIs that exclude zero. Additionally, compare one-sided Welch\nt-test (p < 0.05) to 90% percentile bootstrap CI (lower bound > 0)\nusing identical outer samples. This approximates the effect-detection rate
under the empirical run-score distributions; it is not guaranteed to equal
population power, particularly when there are few observed runs.

Normalized ablation plots show 100 * (mean ablation return / mean Rainbow return)
for each environment using the shared final evaluation frame. Bars start at 100%.

Required CSV columns:
    env_type,setup,experiment,environment,seed,frame,mean_return

Examples:
    python evaluate_detection_rate_power_bootstrap.py --csv experiments/minatar/setup1/mean_returns.csv
    python evaluate_detection_rate_power_bootstrap.py --csv combined_mean_returns.csv --output minatar_evaluation
"""
from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path
import hashlib

import matplotlib
matplotlib.use("Agg")  # Safe for scripts on headless servers and HPC clusters.
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from matplotlib.colors import TwoSlopeNorm
import numpy as np
from scipy.stats import ttest_ind

REQUIRED_COLUMNS = {
    "env_type", "setup", "experiment", "environment", "seed", "frame", "mean_return"
}

# Matches the palette used by your previous evaluate.py.
COLORS = {
    "dqn": "#F77189", "rainbow": "#CE9032",
    "no_nstep": "#97A431", "no_noisy": "#32B166",
    "no_dueling": "#36ADA4", "no_double": "#39A7D0",
    "no_per": "#A48CF4", "no_distrib": "#F561DD",
}
LABELS = {
    "dqn": "DQN", "rainbow": "Rainbow",
    "no_nstep": "No Multi-step", "no_noisy": "No Noisy",
    "no_dueling": "No Dueling", "no_double": "No Double",
    "no_per": "No Prioritized", "no_distrib": "No Distributional",
}
MARKERS = ["o", "X", "s", "P", "D", "d", "^", "x", "v", "h"]
CI_LEVEL = 0.90
DEFAULT_BOOTSTRAP_RESAMPLES = 10_000
DEFAULT_BOOTSTRAP_SEED = 42

# Explicit order makes the plots comparable between architecture setups.
EFFECT_COMPARISONS = [
    ("no_double", "No Double", "ablation"),
    ("no_per", "No PER", "ablation"),
    ("no_dueling", "No Dueling", "ablation"),
    ("no_nstep", "No Multi-step", "ablation"),
    ("no_distrib", "No Distributional", "ablation"),
    ("no_noisy", "No Noisy", "ablation"),
    ("dqn", "DQN (overall)", "overall"),
]
GAME_ORDER = ["Asterix", "Breakout", "Freeway", "Seaquest", "SpaceInvaders"]


def keyed_rng(base_seed, key):
    """Reproducible independent RNG for each model/plot regardless of plot order."""
    digest = hashlib.blake2b(repr(key).encode("utf-8"), digest_size=8).digest()
    derived_seed = (int.from_bytes(digest, "little") + base_seed) % (2**64)
    return np.random.default_rng(derived_seed)


def bootstrap_mean_ci(scores, resamples=DEFAULT_BOOTSTRAP_RESAMPLES, rng=None):
    """Pointwise 90% percentile bootstrap CI for seed-level means.

    `scores` has shape (n_seeds,) or (n_seeds, n_frames). One set of
    seed-resampling weights is applied to the entire time series within
    each replicate, preserving the dependence across evaluation frames.
    """
    arr = np.asarray(scores, dtype=float)
    is_vector = arr.ndim == 1
    if is_vector:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError("Bootstrap CIs require at least two independent seed-level runs")
    if resamples < 100:
        raise ValueError("Use at least 100 bootstrap resamples")
    if rng is None:
        rng = np.random.default_rng(DEFAULT_BOOTSTRAP_SEED)

    n = arr.shape[0]
    # Multinomial weights are exactly equivalent to resampling n seeds
    # with replacement and then averaging. They avoid huge index arrays.
    weights = rng.multinomial(n, np.full(n, 1.0 / n), size=resamples)
    boot_means = (weights @ arr) / n
    alpha = (1.0 - CI_LEVEL) / 2.0
    low, high = np.quantile(boot_means, [alpha, 1.0 - alpha], axis=0)
    if is_vector:
        return float(low[0]), float(high[0])
    return low, high



def bootstrap_difference_ci(x, y, resamples=DEFAULT_BOOTSTRAP_RESAMPLES, rng=None):
    """90% percentile bootstrap CI for mean(x) - mean(y).

    Independently resamples training runs within each configuration.
    In particular, identical numerical seed labels are NOT assumed paired.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or len(x) < 2 or len(y) < 2:
        raise ValueError("Bootstrap differences require at least 2 seeds per group")
    if rng is None:
        rng = np.random.default_rng(DEFAULT_BOOTSTRAP_SEED)
    wx = rng.multinomial(len(x), np.full(len(x), 1 / len(x)), size=resamples)
    wy = rng.multinomial(len(y), np.full(len(y), 1 / len(y)), size=resamples)
    boot_diff = (wx @ x) / len(x) - (wy @ y) / len(y)
    alpha = (1 - CI_LEVEL) / 2
    low, high = np.quantile(boot_diff, [alpha, 1 - alpha])
    return float(low), float(high)


def bootstrap_relative_difference_ci(rainbow_scores, comparison_scores,
                                   resamples=DEFAULT_BOOTSTRAP_RESAMPLES, rng=None):
    """90% percentile bootstrap CI for 100 * (comparison - rainbow) / rainbow.

    The statistic is the relative mean-performance difference, expressed as a
    percentage of Rainbow's mean performance. Values above zero indicate the
    comparison outperforms Rainbow; values below zero indicate underperformance.
    """
    x = np.asarray(rainbow_scores, dtype=float)
    y = np.asarray(comparison_scores, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or len(x) < 2 or len(y) < 2:
        raise ValueError("Relative bootstrap differences require at least 2 seeds per group")
    if rng is None:
        rng = np.random.default_rng(DEFAULT_BOOTSTRAP_SEED)
    wx = rng.multinomial(len(x), np.full(len(x), 1 / len(x)), size=resamples)
    wy = rng.multinomial(len(y), np.full(len(y), 1 / len(y)), size=resamples)
    boot_r = (wx @ x) / len(x)
    boot_c = (wy @ y) / len(y)
    tiny = 1e-12
    if np.any(np.isclose(boot_r, 0.0, rtol=0, atol=tiny)):
        raise ValueError("Rainbow bootstrap mean reached zero; relative effect undefined")
    boot_rel = 100.0 * (boot_c - boot_r) / boot_r
    alpha = (1 - CI_LEVEL) / 2
    low, high = np.quantile(boot_rel, [alpha, 1 - alpha])
    return float(low), float(high)


def save_csv_rows(path, rows, columns):
    """Write a regular long-format CSV, including its header if rows are empty."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[saved] {path}")


def draw_effect_heatmap(kind, setup, games, values, ci_lowers, ci_uppers,
                        output_path, dpi):
    """Comparison-vs-Rainbow relative-performance heatmap with 90% bootstrap CIs.

    Each cell shows the relative difference in mean final return,
    100 * (comparison - Rainbow) / Rainbow, together with a bootstrap percentile
    interval on the same percentage scale.
    """
    if not np.any(np.isfinite(values)):
        print(f"[skip heatmap] {(kind, setup)}: no complete comparisons")
        return

    fig, ax = plt.subplots(figsize=(max(12.5, len(games) * 2.7), 7.2))
    vmax = float(np.nanmax(np.abs(values)))
    ci_vmax = float(np.nanmax(np.abs(np.concatenate([
        ci_lowers[np.isfinite(ci_lowers)], ci_uppers[np.isfinite(ci_uppers)]
    ])))) if np.any(np.isfinite(ci_lowers)) or np.any(np.isfinite(ci_uppers)) else 0.0
    vmax = max(vmax, ci_vmax, 1.0)
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad("#eeeeee")
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    heatmap = ax.imshow(np.ma.masked_invalid(values), cmap=cmap,
                        norm=norm, aspect="auto", interpolation="nearest")

    ax.set_xticks(np.arange(len(games)))
    ax.set_xticklabels([pretty_game(g) for g in games], rotation=12, ha="right")
    ax.set_yticks(np.arange(len(EFFECT_COMPARISONS)))
    ax.set_yticklabels([label for _, label, _ in EFFECT_COMPARISONS])
    ax.set_xlabel("MinAtar environment")
    ax.set_ylabel("Compared with Rainbow")
    ax.set_title(f"Comparison relative to Rainbow | {setup} ({kind})\n"
                 "Relative difference in mean final return (%) with 90% bootstrap CI")
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            v = values[row, col]
            if np.isfinite(v):
                color = "white" if abs(v) >= 0.60 * vmax else "#181818"
                ax.text(col, row - 0.14, f"{v:+,.1f}%",
                        ha="center", va="center", fontsize=10,
                        color=color, fontweight="bold")
                lo, hi = ci_lowers[row, col], ci_uppers[row, col]
                ci_text = (f"({lo:+,.1f}%, {hi:+,.1f}%)"
                           if np.isfinite(lo) and np.isfinite(hi)
                           else "CI unavailable")
                ax.text(col, row + 0.18, ci_text,
                        ha="center", va="center", fontsize=7.7, color=color)
            else:
                ax.text(col, row, "N/A", ha="center", va="center",
                        fontsize=9, color="#666666")

    # DQN is an overall baseline, not a single-component ablation.
    ax.axhline(5.5, color="#222222", lw=2)
    ax.set_xticks(np.arange(-0.5, len(games), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(EFFECT_COMPARISONS), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)
    bar = fig.colorbar(heatmap, ax=ax, fraction=0.033, pad=0.035)
    bar.set_label("Relative difference in mean final return (% of Rainbow)")
    fig.text(0.5, 0.015,
             "Positive values mean the comparison outperforms Rainbow; negative values mean it underperforms.",
             ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save_plot(fig, output_path, dpi)

def export_rainbow_effects(data, frames_by_game, output, bootstrap_resamples,
                           bootstrap_seed, dpi):
    """Heatmaps per (env_type, setup), plus numeric and CI data in CSV form.

    The final frame for each environment is the latest one shared by all
    selected configurations/seeds (same convention as final violin plots).
    Effects are expressed as 100 * (comparison - Rainbow) / Rainbow.
    """
    buckets = defaultdict(dict)
    for key, seeds in data.items():
        kind, setup, exp, game = key
        buckets[(kind, setup)][(exp, game)] = seeds

    columns = [
        "env_type", "setup", "environment", "comparison", "comparison_type",
        "compared_experiment", "frame", "rainbow_n_seeds", "comparison_n_seeds",
        "rainbow_mean_return", "comparison_mean_return",
        "relative_effect_percent", "ci90_lower_percent", "ci90_upper_percent", "status",
    ]
    all_rows = []
    for (kind, setup), models in sorted(buckets.items()):
        games = sorted({game for _, game in models},
                       key=lambda g: (GAME_ORDER.index(pretty_game(g))
                                      if pretty_game(g) in GAME_ORDER else len(GAME_ORDER),
                                      pretty_game(g)))
        matrix = np.full((len(EFFECT_COMPARISONS), len(games)), np.nan)
        ci_lowers = np.full_like(matrix, np.nan)
        ci_uppers = np.full_like(matrix, np.nan)
        rows = []
        for j, game in enumerate(games):
            frame = frames_by_game.get((kind, game))
            rainbow = models.get(("rainbow", game))
            for i, (exp, label, comp_type) in enumerate(EFFECT_COMPARISONS):
                compared = models.get((exp, game))
                row = {
                    "env_type": kind, "setup": setup, "environment": game,
                    "comparison": label, "comparison_type": comp_type,
                    "compared_experiment": exp, "frame": frame if frame is not None else "",
                    "rainbow_n_seeds": len(rainbow) if rainbow else 0,
                    "comparison_n_seeds": len(compared) if compared else 0,
                    "rainbow_mean_return": "", "comparison_mean_return": "",
                    "relative_effect_percent": "",
                    "ci90_lower_percent": "", "ci90_upper_percent": "", "status": "",
                }
                if frame is None:
                    row["status"] = "no_shared_frame"
                elif rainbow is None:
                    row["status"] = "missing_rainbow"
                elif compared is None:
                    row["status"] = "missing_comparison"
                else:
                    r_scores = np.asarray([v[frame] for _, v in sorted(rainbow.items())])
                    c_scores = np.asarray([v[frame] for _, v in sorted(compared.items())])
                    r_mean = float(r_scores.mean())
                    c_mean = float(c_scores.mean())
                    row.update({
                        "rainbow_mean_return": r_mean,
                        "comparison_mean_return": c_mean,
                    })
                    if np.isclose(r_mean, 0.0, rtol=0, atol=1e-12):
                        row["status"] = "zero_rainbow_mean"
                    else:
                        rel = float(100.0 * (c_mean - r_mean) / r_mean)
                        matrix[i, j] = rel
                        row.update({
                            "relative_effect_percent": rel,
                            "status": "ok" if min(len(r_scores), len(c_scores)) >= 2 else "insufficient_seeds_for_ci",
                        })
                        if min(len(r_scores), len(c_scores)) >= 2:
                            low, high = bootstrap_relative_difference_ci(
                                r_scores, c_scores, resamples=bootstrap_resamples,
                                rng=keyed_rng(bootstrap_seed,
                                              ((kind, setup, game, exp), "component_relative_effect")),
                            )
                            row.update({"ci90_lower_percent": low, "ci90_upper_percent": high})
                            ci_lowers[i, j] = low
                            ci_uppers[i, j] = high
                rows.append(row)
        all_rows.extend(rows)
        stem = safe_name(f"{kind}_{setup}")
        dirpath = output / "rainbow_effect_heatmaps"
        draw_effect_heatmap(kind, setup, games, matrix, ci_lowers, ci_uppers,
                            dirpath / f"{stem}.png", dpi)
        matrix_columns = ["comparison", "comparison_type"] + games
        matrix_rows = [
            {"comparison": label, "comparison_type": comp_type,
             **{game: float(matrix[i, j]) if np.isfinite(matrix[i, j]) else ""
                for j, game in enumerate(games)}}
            for i, (_, label, comp_type) in enumerate(EFFECT_COMPARISONS)
        ]
        save_csv_rows(dirpath / f"{stem}_matrix.csv", matrix_rows, matrix_columns)
    save_csv_rows(output / "rainbow_effects_detailed.csv", all_rows, columns)


# Seed-count sensitivity in the style of Figure 3: each replicate independently
# draws N runs WITH replacement from ALL available runs, once per configuration.
# Unlike Figure 3 we summarize the difference of group MEANS, not sample medians.
SEED_COUNTS = (3, 5, 10, 15, 20)
DEFAULT_SEED_COUNT_RESAMPLES = 100_000
DEFAULT_DETECTION_REPEATS = 200
DEFAULT_DETECTION_BOOTSTRAPS = 2_000


def bootstrap_n_run_effects(x, y, n, resamples, rng, batch_size=10_000):
    """Return the expected N-run effect and central 90% resampling range.

    Draw N seed scores with replacement from the full empirical distribution
    of each algorithm independently. The statistic is mean(Rainbow) -
    mean(comparison) on every draw; no preliminary subsampling stage.

    The 5th/95th percentiles describe variation between hypothetical N-run
    experiments, not a conventional 90% population-effect confidence interval.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or len(x) < 2 or len(y) < 2:
        raise ValueError("At least two runs are required per configuration")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("All run scores must be finite")
    if n < 2:
        raise ValueError("N must be at least two")
    if resamples < 100:
        raise ValueError("At least 100 resamples are required")
    if batch_size < 1:
        raise ValueError("Batch size must be positive")

    effects = np.empty(resamples, dtype=float)
    for start in range(0, resamples, batch_size):
        end = min(start + batch_size, resamples)
        batch = end - start
        ix = rng.integers(0, len(x), size=(batch, n))
        iy = rng.integers(0, len(y), size=(batch, n))
        effects[start:end] = x[ix].mean(axis=1) - y[iy].mean(axis=1)

    low, high = np.quantile(effects, [0.05, 0.95])
    return float(effects.mean()), float(low), float(high)


def draw_seed_count_forest_plot(kind, setup, game, summary_rows, out_path, dpi):
    """Forest plot: one point and horizontal 90% range per N and comparison."""
    fig, ax = plt.subplots(figsize=(11.5, 6.6))
    present = [item for item in EFFECT_COMPARISONS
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

def export_seed_count_bootstrap(data, frames_by_game, output,
                                resamples, bootstrap_seed, dpi):
    """One N-run resampling estimate per environment, comparison, and N."""
    buckets = defaultdict(dict)
    for (kind, setup, exp, game), seeds in data.items():
        buckets[(kind, setup, game)][exp] = seeds

    columns = [
        "env_type", "setup", "environment", "comparison", "comparison_type",
        "compared_experiment", "frame", "n_seeds_per_group",
        "rainbow_total_seeds", "comparison_total_seeds", "bootstrap_resamples",
        "sampling_method", "full_data_effect", "bootstrap_mean_effect",
        "ci90_lower", "ci90_upper", "ci90_width", "ci_excludes_zero",
    ]
    summary = []
    for (kind, setup, game), models in sorted(buckets.items()):
        frame = frames_by_game.get((kind, game))
        rainbow = models.get("rainbow")
        if frame is None or rainbow is None:
            continue
        x = np.asarray([scores[frame] for _, scores in sorted(rainbow.items())],
                       dtype=float)
        panels = {}
        for exp, label, ctype in EFFECT_COMPARISONS:
            other = models.get(exp)
            if other is None:
                continue
            y = np.asarray([scores[frame] for _, scores in sorted(other.items())],
                           dtype=float)
            if min(len(x), len(y)) < SEED_COUNTS[0]:
                continue
            full_effect = float(x.mean() - y.mean())
            rows = []
            for n in SEED_COUNTS:
                # Keep the analysis at seed counts actually supported by both
                # configurations; n-run sampling still uses replacement.
                if n > min(len(x), len(y)):
                    continue
                rng = keyed_rng(
                    bootstrap_seed,
                    (kind, setup, game, exp, n, "n_run_bootstrap"),
                )
                mean, low, high = bootstrap_n_run_effects(
                    x, y, n=n, resamples=resamples, rng=rng,
                )
                rec = {
                    "env_type": kind, "setup": setup, "environment": game,
                    "comparison": label, "comparison_type": ctype,
                    "compared_experiment": exp, "frame": frame,
                    "n_seeds_per_group": n,
                    "rainbow_total_seeds": len(x),
                    "comparison_total_seeds": len(y),
                    "bootstrap_resamples": resamples,
                    "sampling_method": "direct_with_replacement",
                    "full_data_effect": full_effect,
                    "bootstrap_mean_effect": mean,
                    "ci90_lower": low, "ci90_upper": high,
                    "ci90_width": high - low,
                    "ci_excludes_zero": int(low > 0 or high < 0),
                }
                rows.append(rec)
                summary.append(rec)
            if rows:
                panels[exp] = rows

        if panels:
            fname = safe_name(f"{kind}_{setup}_{pretty_game(game)}") + ".png"
            draw_seed_count_forest_plot(kind, setup, game,
                                        [r for group in panels.values() for r in group],
                                        output / "seed_count_bootstrap_forest" / fname,
                                        dpi)

    save_csv_rows(output / "seed_count_bootstrap_effects.csv", summary, columns)


def bootstrap_detection_rate(x, y, k, repeats, resamples, rng, batch_size=8):
    """Empirical bootstrap estimate of effect detection in future k-run studies.

    Outer stage: independently sample k runs WITH replacement from the observed
    run-score distribution of each algorithm, for every simulated study.
    Inner stage: independently bootstrap k values WITH replacement from each
    simulated study and calculate a 90% percentile interval for the mean
    difference (Rainbow minus comparison). Detection means the interval
    excludes zero. This is a conditional, empirical approximation to power.

    Returns one row per simulated study with columns:
      empirical_effect, bootstrap_mean_effect, ci90_lower, ci90_upper,
      detected_positive, detected_negative.

    At k >= the number of originally observed runs, simulated k-run studies
    still vary because the outer samples are drawn WITH replacement. For very
    small k, repeated observations can produce zero-width intervals and an
    overly optimistic detection rate; interpret these results cautiously.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("Expected finite 1-D arrays of run scores")
    if k < 2 or k > min(len(x), len(y)):
        raise ValueError("k must be between 2 and the smaller number of available runs")
    if repeats < 1 or resamples < 100 or batch_size < 1:
        raise ValueError("repeats and batch_size must be positive; resamples >= 100")

    actual_repeats = repeats
    xs = np.empty((actual_repeats, k), dtype=float)
    ys = np.empty((actual_repeats, k), dtype=float)
    for i in range(actual_repeats):
        xs[i] = x[rng.choice(len(x), size=k, replace=True)]
        ys[i] = y[rng.choice(len(y), size=k, replace=True)]

    # Columns 0:6 keep the original bootstrap CI output.
    # 6: one-sided Welch p-value, 7: Welch detection, 8: positive CI detection,
    # 9: valid estimated standard error for the two one-sided tests.
    rows = np.full((actual_repeats, 10), np.nan, dtype=float)
    rows[:, 0] = xs.mean(axis=1) - ys.mean(axis=1)

    # Both methods use exactly the same simulated k-run experiments.
    # A zero standard error is uninformative, not evidence of an effect.
    se2 = xs.var(axis=1, ddof=1) / k + ys.var(axis=1, ddof=1) / k
    valid = np.isfinite(se2) & (se2 > 1e-24)
    rows[:, 9] = valid.astype(float)
    rows[:, 7] = 0.0
    rows[:, 8] = 0.0

    if np.any(valid):
        welch_p = ttest_ind(
            xs[valid], ys[valid], axis=1,
            equal_var=False, alternative="greater"
        ).pvalue
        rows[valid, 6] = welch_p
        rows[valid, 7] = (np.isfinite(welch_p) & (welch_p < 0.05))

    for start in range(0, actual_repeats, batch_size):
        end = min(start + batch_size, actual_repeats)
        batch = end - start
        bx = rng.integers(k, size=(batch, resamples, k))
        by = rng.integers(k, size=(batch, resamples, k))
        diff = (np.take_along_axis(xs[start:end, None, :], bx, axis=2).mean(axis=2)
                - np.take_along_axis(ys[start:end, None, :], by, axis=2).mean(axis=2))
        lo, hi = np.quantile(diff, [0.05, 0.95], axis=1)
        rows[start:end, 1] = diff.mean(axis=1)
        rows[start:end, 2] = lo
        rows[start:end, 3] = hi
        rows[start:end, 4] = lo > 0
        rows[start:end, 5] = hi < 0
        # Same two-sided 90% percentile CI as the original analysis, but
        # require a *positive* difference to match H1: Rainbow > comparison.
        # Its 5th-percentile lower bound corresponds to one-sided alpha=0.05.
        rows[start:end, 8] = (lo > 0) & valid[start:end]
    return rows


def draw_detection_rate_plot(kind, setup, game, summary_rows, out_path, dpi):
    """Empirical-bootstrap detection percentage for k=2,...,m."""
    fig, ax = plt.subplots(figsize=(10.5, 6))
    plotted = False
    max_k = 2
    for experiment, label, _ in EFFECT_COMPARISONS:
        records = sorted((r for r in summary_rows
                          if r["compared_experiment"] == experiment),
                         key=lambda r: r["n_seeds_per_group"])
        if not records:
            continue
        ns = [r["n_seeds_per_group"] for r in records]
        rates = [r["detection_rate_percent"] for r in records]
        max_k = max(max_k, max(ns))
        ax.plot(ns, rates, "o-", label=label, color=COLORS.get(experiment, "#4477AA"),
                linewidth=2, markersize=4)
        plotted = True
    if not plotted:
        plt.close(fig)
        return
    # The smaller original group determines m; outer resampling draws with
    # replacement even at k=m. Each comparison may have a different m.
    ax.set_xticks(np.arange(2, max_k + 1))
    ax.set_xlim(1.7, max_k + 0.35)
    ax.set_ylim(0, 100)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_xlabel("Simulated runs per configuration (k)")
    ax.set_ylabel("Simulated studies detecting an effect (%)")
    ax.set_title(f"{pretty_game(game)} ({kind}, {setup})\n"
                 "Empirical-bootstrap detection rate (90% percentile CI)")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=True, fontsize=9)
    fig.tight_layout()
    save_plot(fig, out_path, dpi)

def draw_detection_method_comparison(kind, setup, game, summary_rows,
                                     out_path, dpi):
    """Compare one-sided Welch and bootstrap-CI detection using matched studies."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharex=True, sharey=True)

    panels = [
        ("welch_detection_rate_percent",
         "One-sided Welch t-test (p < 0.05)"),
        ("bootstrap_ci_positive_detection_rate_percent",
         "90% bootstrap CI (lower bound > 0)"),
    ]
    max_k = 2
    plotted = False
    for ax, (field, title) in zip(axes, panels):
        for exp, label, _ in EFFECT_COMPARISONS:
            records = sorted(
                (r for r in summary_rows if r["compared_experiment"] == exp),
                key=lambda r: r["n_seeds_per_group"]
            )
            if not records:
                continue
            ks = [r["n_seeds_per_group"] for r in records]
            ys = [r[field] for r in records]
            ax.plot(ks, ys, "o-", linewidth=1.8, markersize=3.5,
                    color=COLORS.get(exp, "#4477AA"), label=label)
            max_k = max(max_k, max(ks))
            plotted = True
        ax.set_title(title)
        ax.set_ylim(0, 100)
        ax.set_yticks(np.arange(0, 101, 20))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
        ax.set_xlabel("Simulated runs per algorithm (k)")
        ax.grid(alpha=0.2)

    if not plotted:
        plt.close(fig)
        return

    axes[0].set_ylabel("Simulated studies detecting a positive effect (%)")
    for ax in axes:
        ax.set_xticks(np.arange(2, max_k + 1))
        ax.set_xlim(1.7, max_k + 0.35)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center left",
               bbox_to_anchor=(0.84, 0.5), fontsize=9, frameon=True)
    fig.suptitle(f"{pretty_game(game)} ({kind}, {setup}) | Rainbow > comparison",
                 fontsize=14)
    fig.tight_layout(rect=(0, 0, 0.83, 0.94))
    save_plot(fig, out_path, dpi)


def export_detection_rate(data, frames_by_game, output, repeats,
                          resamples, bootstrap_seed, dpi):
    """Export empirical-bootstrap detection rates and per-study results."""
    buckets = defaultdict(dict)
    for (kind, setup, exp, game), seeds in data.items():
        buckets[(kind, setup, game)][exp] = seeds

    columns = [
        "env_type", "setup", "environment", "comparison", "comparison_type",
        "compared_experiment", "frame", "n_seeds_per_group",
        "rainbow_total_seeds", "comparison_total_seeds", "subset_repeats_requested",
        "n_subsets_evaluated", "bootstrap_resamples", "n_detected",
        "n_detected_positive", "n_detected_negative", "detection_rate_percent",
        "positive_detection_rate_percent", "negative_detection_rate_percent",
        "sampling_method", "decision_rule", "full_data_effect",
    ]
    detail_columns = [
        "env_type", "setup", "environment", "compared_experiment", "frame",
        "n_seeds_per_group", "subset_id", "empirical_mean_effect",
        "bootstrap_mean_effect", "ci90_lower", "ci90_upper", "ci_excludes_zero",
        "detected_positive", "detected_negative",
        "welch_p_value", "welch_detected", "bootstrap_ci_positive_detected",
        "valid_standard_error",
    ]
    summary, detail, method_comparison = [], [], []
    method_columns = [
        "env_type", "setup", "environment", "compared_experiment",
        "comparison", "frame", "n_seeds_per_group", "outer_repeats",
        "inner_bootstrap_resamples", "n_valid_standard_error",
        "n_welch_detected", "n_bootstrap_ci_detected",
        "welch_detection_rate_percent",
        "bootstrap_ci_positive_detection_rate_percent",
        "test_alternative", "test_alpha",
    ]
    for (kind, setup, game), models in sorted(buckets.items()):
        frame = frames_by_game.get((kind, game))
        rainbow = models.get("rainbow")
        if frame is None or rainbow is None:
            continue
        x = np.asarray([scores[frame] for _, scores in sorted(rainbow.items())], dtype=float)
        plot_rows = []
        matched_method_rows = []
        for exp, label, ctype in EFFECT_COMPARISONS:
            other = models.get(exp)
            if other is None:
                continue
            y = np.asarray([scores[frame] for _, scores in sorted(other.items())], dtype=float)
            m = min(len(x), len(y))
            if m < 2:
                continue
            # Evaluate every k=2,...,m; outer sampling includes replacement
            # even for k=m, so there are multiple simulated k-run datasets.
            for k in range(2, m + 1):
                rng = keyed_rng(bootstrap_seed, (kind, setup, game, exp, k, "detection"))
                result = bootstrap_detection_rate(x, y, k, repeats, resamples, rng)
                positive = result[:, 4].astype(bool)
                negative = result[:, 5].astype(bool)
                detected = positive | negative
                r = len(result)

                # Two one-sided tests on the SAME r simulated k-run datasets:
                # H1: mean(Rainbow) > mean(comparison).
                valid_se = result[:, 9].astype(bool)
                welch_detected = result[:, 7].astype(bool)
                ci_positive_detected = result[:, 8].astype(bool)
                method_row = {
                    "env_type": kind, "setup": setup, "environment": game,
                    "compared_experiment": exp, "comparison": label,
                    "frame": frame, "n_seeds_per_group": k,
                    "outer_repeats": r,
                    "inner_bootstrap_resamples": resamples,
                    "n_valid_standard_error": int(valid_se.sum()),
                    "n_welch_detected": int(welch_detected.sum()),
                    "n_bootstrap_ci_detected": int(ci_positive_detected.sum()),
                    "welch_detection_rate_percent": 100.0 * welch_detected.mean(),
                    "bootstrap_ci_positive_detection_rate_percent":
                        100.0 * ci_positive_detected.mean(),
                    "test_alternative": "Rainbow > comparison",
                    "test_alpha": 0.05,
                }
                method_comparison.append(method_row)
                matched_method_rows.append(method_row)

                rec = {
                    "env_type": kind, "setup": setup, "environment": game,
                    "comparison": label, "comparison_type": ctype,
                    "compared_experiment": exp, "frame": frame,
                    "n_seeds_per_group": k, "rainbow_total_seeds": len(x),
                    "comparison_total_seeds": len(y),
                    "subset_repeats_requested": repeats,
                    "n_subsets_evaluated": r, "bootstrap_resamples": resamples,
                    "n_detected": int(detected.sum()),
                    "n_detected_positive": int(positive.sum()),
                    "n_detected_negative": int(negative.sum()),
                    "detection_rate_percent": 100.0 * detected.mean(),
                    "positive_detection_rate_percent": 100.0 * positive.mean(),
                    "negative_detection_rate_percent": 100.0 * negative.mean(),
                    "sampling_method": "outer_with_replacement;inner_with_replacement",
                    "decision_rule": "90% percentile CI excludes zero",
                    "full_data_effect": float(x.mean() - y.mean()),
                }
                summary.append(rec)
                plot_rows.append(rec)
                for subset_id, row_values in enumerate(result, 1):
                    effect, boot_mean, low, high, pos, neg = row_values[:6]
                    detail.append({
                        "env_type": kind, "setup": setup, "environment": game,
                        "compared_experiment": exp, "frame": frame,
                        "n_seeds_per_group": k, "subset_id": subset_id,
                        "empirical_mean_effect": effect, "bootstrap_mean_effect": boot_mean,
                        "ci90_lower": low, "ci90_upper": high,
                        "ci_excludes_zero": int(bool(pos or neg)),
                        "detected_positive": int(pos), "detected_negative": int(neg),
                        "welch_p_value": float(row_values[6])
                            if np.isfinite(row_values[6]) else "",
                        "welch_detected": int(row_values[7]),
                        "bootstrap_ci_positive_detected": int(row_values[8]),
                        "valid_standard_error": int(row_values[9]),
                    })
        if plot_rows:
            filename = safe_name(f"{kind}_{setup}_{pretty_game(game)}") + ".png"
            draw_detection_rate_plot(kind, setup, game, plot_rows,
                                     output / "seed_count_detection_rate" / filename, dpi)
        if matched_method_rows:
            filename = safe_name(f"{kind}_{setup}_{pretty_game(game)}") + ".png"
            draw_detection_method_comparison(
                kind, setup, game, matched_method_rows,
                output / "seed_count_method_comparison" / filename, dpi
            )
    save_csv_rows(output / "seed_count_detection_rate.csv", summary, columns)
    save_csv_rows(output / "seed_count_detection_detailed.csv", detail, detail_columns)
    save_csv_rows(output / "seed_count_method_comparison.csv",
                  method_comparison, method_columns)



def draw_normalized_comparison_bars(kind, setup, rows, out_path, dpi):
    """Combined grouped bar chart across environments, normalized to Rainbow=100%."""
    if not rows:
        return

    comparisons = [exp for exp, _, _ in EFFECT_COMPARISONS]
    comp_labels = {exp: label for exp, label, _ in EFFECT_COMPARISONS}
    games = sorted({r["environment"] for r in rows},
                   key=lambda g: (GAME_ORDER.index(pretty_game(g))
                                  if pretty_game(g) in GAME_ORDER else len(GAME_ORDER),
                                  pretty_game(g)))
    game_to_idx = {g: i for i, g in enumerate(games)}
    comp_to_idx = {exp: i for i, exp in enumerate(comparisons)}

    values = np.full((len(comparisons), len(games)), np.nan, dtype=float)
    for r in rows:
        values[comp_to_idx[r["experiment"]], game_to_idx[r["environment"]]] = r["normalized_mean_percent"]

    fig_width = max(11.5, len(games) * 2.35 + len(comparisons) * 0.42)
    fig, ax = plt.subplots(figsize=(fig_width, 6.4))

    x = np.arange(len(games), dtype=float)
    n_comp = len(comparisons)
    group_width = 0.84
    bar_width = group_width / n_comp
    offsets = (np.arange(n_comp) - (n_comp - 1) / 2.0) * bar_width

    finite = np.isfinite(values)
    if not np.any(finite):
        plt.close(fig)
        return
    max_dev = max(10.0, float(np.nanmax(np.abs(values[finite] - 100.0))))
    plot_range = max_dev * 1.22

    for j, exp in enumerate(comparisons):
        color = COLORS.get(exp, '#4477AA')
        label = comp_labels[exp]
        xpos = x + offsets[j]
        heights = values[j] - 100.0
        mask = np.isfinite(heights)
        if not np.any(mask):
            continue
        ax.bar(xpos[mask], heights[mask], bottom=100.0, width=bar_width * 0.92,
               color=color, edgecolor='#353535', linewidth=0.7, zorder=3, label=label)
        label_gap = plot_range * 0.045
        for xi, pct in zip(xpos[mask], values[j, mask]):
            above = pct >= 100.0
            ax.text(xi, pct + (label_gap if above else -label_gap), f'{pct:.1f}%',
                    ha='center', va='bottom' if above else 'top', fontsize=8,
                    rotation=90)

    # Vertical separators halfway between adjacent environment groups.
    for boundary in x[:-1] + 0.5:
        ax.axvline(boundary, color='#555555', linewidth=1.2,
                   alpha=0.55, zorder=1)

    ax.axhline(100.0, color='#242424', linewidth=1.3, linestyle='-', zorder=4)
    ax.set_ylim(100.0 - plot_range, 100.0 + plot_range)
    ax.set_xticks(x)
    ax.set_xticklabels([pretty_game(g) for g in games], rotation=15, ha='right')
    ax.set_ylabel('Mean final return (% of Rainbow)')
    ax.set_xlabel('MinAtar environment')
    ax.set_title(f'Normalized performance relative to Rainbow | {setup} ({kind})\n'
                 'Values above 100% exceed Rainbow; values below 100% underperform Rainbow')
    ax.grid(axis='y', alpha=0.17)
    ax.set_axisbelow(True)
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), frameon=True, fontsize=9)
    fig.tight_layout()
    save_plot(fig, out_path, dpi)



def export_normalized_comparison_bars(data, frames_by_game, output, dpi):
    """One combined grouped bar chart per (env_type, setup), including DQN.

    For each environment and comparison, normalize the mean across comparison
    seeds by the mean across Rainbow seeds at the shared final evaluation frame.
    """
    buckets = defaultdict(dict)
    for (kind, setup, exp, game), seeds in data.items():
        buckets[(kind, setup)][(exp, game)] = seeds

    columns = [
        'env_type', 'setup', 'environment', 'frame', 'comparison', 'comparison_type',
        'experiment', 'rainbow_n_seeds', 'comparison_n_seeds', 'rainbow_mean_return',
        'comparison_mean_return', 'normalized_mean_percent',
        'difference_from_rainbow_percentage_points', 'status',
    ]
    csv_rows = []
    for (kind, setup), models in sorted(buckets.items()):
        plot_rows = []
        games = sorted({game for _, game in models},
                       key=lambda g: (GAME_ORDER.index(pretty_game(g))
                                      if pretty_game(g) in GAME_ORDER else len(GAME_ORDER),
                                      pretty_game(g)))
        for game in games:
            frame = frames_by_game.get((kind, game))
            rainbow = models.get(('rainbow', game))
            rainbow_mean = None
            if frame is not None and rainbow is not None:
                r_scores = np.asarray([values[frame] for _, values in sorted(rainbow.items())], dtype=float)
                rainbow_mean = float(r_scores.mean())

            for exp, label, ctype in EFFECT_COMPARISONS:
                compared = models.get((exp, game))
                record = {
                    'env_type': kind, 'setup': setup, 'environment': game,
                    'frame': frame if frame is not None else '',
                    'comparison': label, 'comparison_type': ctype, 'experiment': exp,
                    'rainbow_n_seeds': len(rainbow) if rainbow is not None else 0,
                    'comparison_n_seeds': len(compared) if compared is not None else 0,
                    'rainbow_mean_return': '', 'comparison_mean_return': '',
                    'normalized_mean_percent': '',
                    'difference_from_rainbow_percentage_points': '',
                    'status': '',
                }
                if frame is None:
                    record['status'] = 'no_shared_frame'
                elif rainbow is None:
                    record['status'] = 'missing_rainbow'
                elif compared is None:
                    record['status'] = 'missing_comparison'
                elif np.isclose(rainbow_mean, 0.0, rtol=0, atol=1e-12):
                    record['status'] = 'zero_rainbow_mean'
                else:
                    c_scores = np.asarray([values[frame] for _, values in sorted(compared.items())], dtype=float)
                    c_mean = float(c_scores.mean())
                    pct = 100.0 * c_mean / rainbow_mean
                    record.update({
                        'rainbow_mean_return': rainbow_mean,
                        'comparison_mean_return': c_mean,
                        'normalized_mean_percent': float(pct),
                        'difference_from_rainbow_percentage_points': float(pct - 100.0),
                        'status': 'ok',
                    })
                    plot_rows.append(record)
                csv_rows.append(record)

        if plot_rows:
            filename = safe_name(f'{kind}_{setup}_all_environments') + '.png'
            draw_normalized_comparison_bars(
                kind, setup, plot_rows,
                output / 'normalized_comparison_bars' / filename, dpi,
            )

    save_csv_rows(output / 'normalized_comparison_performance.csv', csv_rows, columns)

def safe_name(s):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s).strip("_")


def pretty_game(name):
    return name.replace("MinAtar_", "").replace("-v0", "").replace("-v1", "")


def read_csv(path, env_type=None, setups=None):
    # data[(env_type, setup, experiment, environment)][seed][frame] = score
    data = defaultdict(lambda: defaultdict(dict))
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV missing columns: {', '.join(sorted(missing))}")
        for lineno, row in enumerate(reader, 2):
            try:
                kind = row["env_type"].strip()
                setup = row["setup"].strip()
                if env_type and kind != env_type:
                    continue
                if setups and setup not in setups:
                    continue
                experiment = row["experiment"].strip()
                game = row["environment"].strip()
                seed = int(row["seed"])
                frame = int(row["frame"])
                score = float(row["mean_return"])
                if not all((kind, setup, experiment, game)) or frame < 0 or not np.isfinite(score):
                    raise ValueError("empty category, negative frame or non-finite score")
                key = (kind, setup, experiment, game)
                if frame in data[key][seed]:
                    raise ValueError(f"duplicate result for {key}, seed={seed}, frame={frame}")
                data[key][seed][frame] = score
            except (ValueError, TypeError) as e:
                raise ValueError(f"Invalid CSV row {lineno}: {e}") from e
    if not data:
        raise ValueError("No evaluation rows found for the selected filters")
    return data


def experiment_label(key, duplicated_names):
    _, setup, experiment, _ = key
    name = LABELS.get(experiment, experiment.replace("_", " ").title())
    return f"{name} ({setup})" if experiment in duplicated_names else name


def group_by_environment(data):
    grouped = defaultdict(dict)
    for key, seeds in data.items():
        grouped[(key[0], key[3])][key] = seeds
    return dict(sorted(grouped.items()))


def palette_for(keys):
    extras = plt.get_cmap("tab20")
    unknown = sorted({key[2] for key in keys if key[2] not in COLORS})
    extra_colors = {name: extras(i % 20) for i, name in enumerate(unknown)}
    return {key: COLORS.get(key[2], extra_colors.get(key[2])) for key in keys}


def add_learning_curves(ax, models, color_map, bootstrap_resamples, bootstrap_seed):
    names = [key[2] for key in models]
    duplicated_names = {n for n in names if names.count(n) > 1}
    for idx, (key, seeds) in enumerate(sorted(models.items())):
        # Plot only the shared, observed frame range. No extrapolation.
        first = max(min(values) for values in seeds.values())
        last = min(max(values) for values in seeds.values())
        if first > last:
            print(f"[skip curve] {key}: seed evaluation ranges do not overlap")
            continue
        frames = sorted({frame for values in seeds.values() for frame in values if first <= frame <= last})
        if not frames:
            continue
        xframes = np.array(frames, dtype=np.float64)
        scores = np.array([
            np.interp(xframes, sorted(values), [values[f] for f in sorted(values)])
            for _, values in sorted(seeds.items())
        ])
        mean = scores.mean(axis=0)
        label = experiment_label(key, duplicated_names)
        color = color_map[key]
        if len(seeds) >= 2:
            lower, upper = bootstrap_mean_ci(
                scores,
                resamples=bootstrap_resamples,
                rng=keyed_rng(bootstrap_seed, (key, "learning_curve")),
            )
            ax.fill_between(xframes / 1e6, lower, upper,
                            color=color, alpha=0.16, linewidth=0)
        ax.plot(xframes / 1e6, mean, label=f"{label}",
                color=color, lw=1.8, marker=MARKERS[idx % len(MARKERS)],
                ms=4.5)
    ax.set_xlabel("Training steps (millions)")
    ax.set_ylabel("Mean evaluation return")
    ax.grid(alpha=0.18)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}M"))


def final_common_frame(models):
    """Latest frame that appears for every model AND every seed."""
    common = None
    for seeds in models.values():
        for values in seeds.values():
            frames = set(values)
            common = frames if common is None else common & frames
    return max(common) if common else None


def add_final_violinplots(ax, models, color_map, frame,
                          bootstrap_resamples, bootstrap_seed):
    """Final scores across seeds; violin KDE + raw seeds + mean 90% bootstrap CI."""
    keys = sorted(models)
    names = [key[2] for key in keys]
    duplicated_names = {n for n in names if names.count(n) > 1}
    groups = []
    labels = []
    for key in keys:
        vals = np.asarray([v[frame] for _, v in sorted(models[key].items())], dtype=float)
        groups.append(vals)
        labels.append(experiment_label(key, duplicated_names))

    positions = np.arange(1, len(groups) + 1)
    for i, (key, values) in enumerate(zip(keys, groups)):
        x = positions[i]
        color = color_map[key]

        # KDE cannot be estimated from a single observation or constant scores.
        if len(values) >= 2 and np.ptp(values) > 1e-12:
            violin = ax.violinplot(
                [values], positions=[x], widths=0.75,
                showmeans=False, showmedians=False, showextrema=False,
            )
            for body in violin["bodies"]:
                body.set_facecolor(color)
                body.set_edgecolor("#444444")
                body.set_linewidth(0.8)
                body.set_alpha(0.45)
        else:
            ax.hlines(values[0], x - 0.32, x + 0.32,
                      color=color, linewidth=5, alpha=0.45, zorder=2)

        # All individual runs remain visible; deterministic horizontal jitter.
        jitter_rng = keyed_rng(bootstrap_seed, (key, "jitter"))
        jitter = jitter_rng.uniform(-0.15, 0.15, size=len(values))
        ax.scatter(x + jitter, values, s=26, color=color,
                   edgecolor="#333333", linewidth=0.45, alpha=0.85, zorder=3)

        median = float(np.median(values))
        ax.hlines(median, x - 0.25, x + 0.25,
                  color="#222222", linewidth=2, zorder=5)

        mean = float(np.mean(values))
        if len(values) >= 2:
            lower, upper = bootstrap_mean_ci(
                values, resamples=bootstrap_resamples,
                rng=keyed_rng(bootstrap_seed, (key, "final_mean")),
            )
            ax.errorbar(x, mean, yerr=[[mean - lower], [upper - mean]],
                        fmt="D", markersize=4.5, color="#ba2525",
                        ecolor="#ba2525", elinewidth=1.7, capsize=4,
                        markeredgecolor="white", markeredgewidth=0.5, zorder=6)
        else:
            ax.plot(x, mean, "D", color="#ba2525", markersize=4.5, zorder=6)

    ax.legend(
        handles=[
            Line2D([0], [0], color="#ba2525", marker="D", markersize=5,
                   linewidth=1.7, label="Mean (90% bootstrap CI)"),
            Line2D([0], [0], color="#222222", linewidth=2, label="Median"),
            Line2D([0], [0], color="#666666", marker="o", markersize=5,
                   linestyle="None", label="Individual seeds"),
        ],
        loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=9, frameon=True,
    )
    ax.set_xticks(positions, labels=labels, rotation=35, ha="right")
    ax.set_ylabel("Final mean evaluation return")
    ax.set_xlabel("Configuration")
    ax.set_title(f"Final evaluation at {frame:,} training steps")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    return keys, groups


def save_plot(fig, destination, dpi):
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[saved] {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, default=Path("experiments/minatar/setup1/mean_returns.csv"),
                        help="Input CSV exported by to_csv.py")
    parser.add_argument("--output", type=Path, default=Path("minatar_evaluation/setup1"),
                        help="Directory for output plots and summary")
    parser.add_argument("--env-type", default=None, help="Optional filter, e.g. minatar")
    parser.add_argument("--setup", action="append", default=None,
                        help="Filter one or more setups; may be repeated")
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--bootstrap-resamples", type=int,
                        default=DEFAULT_BOOTSTRAP_RESAMPLES,
                        help="Number of bootstrap samples for 90%% percentile CIs (default: 10000)")
    parser.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED,
                        help="Base RNG seed for reproducible bootstrap resampling (default: 42)")
    parser.add_argument("--seed-count-resamples", "--subsample-bootstrap-resamples",
                        dest="seed_count_resamples", type=int,
                        default=DEFAULT_SEED_COUNT_RESAMPLES,
                        help="N-run bootstrap draws with replacement per seed count (default: 100000)")
    parser.add_argument("--detection-repeats", type=int,
                        default=DEFAULT_DETECTION_REPEATS,
                        help="Hypothetical k-run studies, sampled with replacement (default: 200)")
    parser.add_argument("--detection-bootstrap-resamples", type=int,
                        default=DEFAULT_DETECTION_BOOTSTRAPS,
                        help="Within-study bootstrap replicates for 90%% CIs (default: 2000)")
    parser.add_argument("--no-detection-analysis", action="store_true",
                        help="Skip detection-rate plots and CSVs")
    parser.add_argument("--no-seed-count-analysis", "--no-subsampling",
                        dest="no_seed_count_analysis", action="store_true",
                        help="Skip seed-count forest plots and their CSV")
    args = parser.parse_args()
    if args.bootstrap_resamples < 100:
        parser.error("--bootstrap-resamples must be at least 100")
    if args.seed_count_resamples < 100:
        parser.error("--seed-count-resamples must be at least 100")
    if args.detection_repeats < 1:
        parser.error("--detection-repeats must be positive")
    if args.detection_bootstrap_resamples < 100:
        parser.error("--detection-bootstrap-resamples must be at least 100")

    data = read_csv(args.csv, env_type=args.env_type, setups=set(args.setup or []))
    by_game = group_by_environment(data)
    colors = palette_for(data)
    args.output.mkdir(parents=True, exist_ok=True)
    all_summaries = []
    frames_by_game = {}

    for (kind, game), models in by_game.items():
        stem = safe_name(f"{kind}_{game}")
        title = f"{pretty_game(game)} ({kind})"

        fig, ax = plt.subplots(figsize=(10, 5.5))
        add_learning_curves(ax, models, colors,
                            args.bootstrap_resamples, args.bootstrap_seed)
        ax.set_title(f"{title}: mean return across seeds (90% bootstrap CI)")
        ax.legend(fontsize=8, ncol=2)
        save_plot(fig, args.output / "learning_curves" / f"{stem}.png", args.dpi)

        frame = final_common_frame(models)
        frames_by_game[(kind, game)] = frame
        if frame is None:
            print(f"[skip final] {title}: no evaluation frame shared by all seeds/experiments")
            continue
        fig, ax = plt.subplots(figsize=(max(8, 1.45 * len(models)), 6))
        keys, groups = add_final_violinplots(
            ax, models, colors, frame,
            args.bootstrap_resamples, args.bootstrap_seed,
        )
        fig.suptitle(title, fontsize=14)
        save_plot(fig, args.output / "final_violinplots" / f"{stem}.png", args.dpi)
        for key, values in zip(keys, groups):
            if len(values) >= 2:
                lower, upper = bootstrap_mean_ci(
                    values, resamples=args.bootstrap_resamples,
                    rng=keyed_rng(args.bootstrap_seed, (key, "final_mean")),
                )
            else:
                lower, upper = "", ""
            all_summaries.append({
                "env_type": kind, "setup": key[1], "experiment": key[2],
                "environment": game, "frame": frame, "n_seeds": len(values),
                "mean": float(values.mean()), "std": float(values.std(ddof=1)) if len(values) > 1 else "",
                "median": float(np.median(values)),
                "mean_ci90_lower": lower,
                "mean_ci90_upper": upper,
            })

    # Optional at-a-glance reference-style panel plot for all environments.
    if by_game:
        n = len(by_game)
        fig, axes = plt.subplots(1, n, figsize=(max(7.5, n * 4.2), 4.4), squeeze=False)
        for j, ((kind, game), models) in enumerate(by_game.items()):
            ax = axes[0, j]
            add_learning_curves(ax, models, colors,
                                args.bootstrap_resamples, args.bootstrap_seed)
            ax.set_title(pretty_game(game))
            ax.set_xlabel("Steps (millions)")
            if j != 0:
                ax.set_ylabel("")
            ax.tick_params(axis="both", labelsize=8)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="lower center", ncol=min(4, len(labels)), fontsize=9)
        fig.tight_layout(rect=(0, 0.12 if handles else 0, 1, 1))
        save_plot(fig, args.output / "learning_curves_all_environments.png", args.dpi)

    export_rainbow_effects(data, frames_by_game, args.output,
                           args.bootstrap_resamples, args.bootstrap_seed, args.dpi)
    export_normalized_comparison_bars(data, frames_by_game, args.output, args.dpi)
    if not args.no_seed_count_analysis:
        export_seed_count_bootstrap(
            data, frames_by_game, args.output,
            args.seed_count_resamples, args.bootstrap_seed, args.dpi,
        )

    if not args.no_detection_analysis:
        export_detection_rate(
            data, frames_by_game, args.output, args.detection_repeats,
            args.detection_bootstrap_resamples, args.bootstrap_seed, args.dpi,
        )

    if all_summaries:
        path = args.output / "final_summary.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_summaries[0]))
            writer.writeheader()
            writer.writerows(all_summaries)
        print(f"[saved] {path}")
    print(f"Done: {len(data)} experiment/environment combinations, {len(by_game)} environments")


if __name__ == "__main__":
    main()
