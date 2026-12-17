"""Compare Rainbow ablations under different RL evaluation choices.

Input CSV columns:
    env_type,setup,experiment,environment,seed,frame,
    mean_final_return,best_episode_return

Creates PNG figures only (no CSV files), including a cross-protocol detection
consistency table. Each t-test treats training runs
as independent observations, not the evaluation episodes within those runs.

Example:
    python minatar_evaluation_bias.py --csv final_evaluation.csv --setup base20
    python minatar_evaluation_bias.py --csv final_evaluation.csv --alternative two-sided
"""

import argparse
import csv
import warnings
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
from scipy.stats import ttest_ind


COMPARISONS = {
    "dqn": "DQN",
    "no_double": "No Double",
    "no_per": "No PER",
    "no_dueling": "No Dueling",
    "no_nstep": "No Multi-step",
    "no_distrib": "No Distributional",
    "no_noisy": "No Noisy",
}
GAME_ORDER = ["Asterix", "Breakout", "Freeway", "Seaquest", "SpaceInvaders"]
COLUMNS = {
    "env_type", "setup", "experiment", "environment", "seed", "frame",
    "mean_final_return", "best_episode_return",
}


def short_game(game):
    return game.replace("MinAtar_", "").replace("-v0", "").replace("-v1", "")


def read_scores(path, selected_setup=None, selected_type=None):
    """Collect evaluation results and identify the latest frame shared by all runs."""
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))

    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing = COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")

        for row in reader:
            kind, setup = row["env_type"].strip(), row["setup"].strip()
            if selected_setup and setup != selected_setup:
                continue
            if selected_type and kind != selected_type:
                continue

            game = row["environment"].strip()
            experiment = row["experiment"].strip()
            seed, frame = int(row["seed"]), int(row["frame"])
            scores = (float(row["mean_final_return"]),
                      float(row["best_episode_return"]))
            data[(kind, setup, game)][experiment][seed][frame] = scores

    prepared = {}
    for key, experiments in data.items():
        all_runs = [set(frames) for seeds in experiments.values()
                    for frames in seeds.values()]
        shared_frames = set.intersection(*all_runs)
        if not shared_frames:
            print(f"Skipping {key}: no common evaluation frame across runs")
            continue

        final_frame = max(shared_frames)
        values = {"final": {}, "best_episode": {}, "best_checkpoint": {}}

        for experiment, seeds in experiments.items():
            ordered_seeds = sorted(seeds)
            values["final"][experiment] = np.array(
                [seeds[s][final_frame][0] for s in ordered_seeds])
            values["best_episode"][experiment] = np.array(
                [seeds[s][final_frame][1] for s in ordered_seeds])
            # Select the best mean-return checkpoint separately for each seed.
            values["best_checkpoint"][experiment] = np.array(
                [max(seeds[s][f][0] for f in shared_frames) for s in ordered_seeds])

        prepared[key] = {
            "scores": values,
            "frame": final_frame,
            "has_checkpoints": len(shared_frames) > 1,
        }
    return prepared


def welch_p(x, y, alternative):
    """One p-value; NaN results are treated as non-significant."""
    if min(len(x), len(y)) < 2:
        return np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        p = ttest_ind(x, y, equal_var=False, alternative=alternative).pvalue
    return float(p) if np.isfinite(p) else 1.0


def sampled_pvalues(x, y, k, repeats, rng, alternative):
    """Repeat random seed selection without replacement within each algorithm."""
    if min(len(x), len(y)) < k:
        return None

    group_x = np.array([rng.choice(x, k, replace=False) for _ in range(repeats)])
    group_y = np.array([rng.choice(y, k, replace=False) for _ in range(repeats)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        p = ttest_ind(group_x, group_y, axis=1, equal_var=False,
                      alternative=alternative).pvalue
    return np.where(np.isfinite(p), p, 1.0)


def bootstrap_detects(x, y, alternative, alpha, resamples, rng):
    """Test a mean difference using a percentile bootstrap confidence bound."""
    if min(len(x), len(y)) < 2:
        return np.nan

    # Resample each algorithm's training seeds independently.
    mean_x = x[rng.integers(len(x), size=(resamples, len(x)))].mean(axis=1)
    mean_y = y[rng.integers(len(y), size=(resamples, len(y)))].mean(axis=1)
    differences = mean_x - mean_y

    if alternative == "greater":
        return float(np.quantile(differences, alpha) > 0)
    if alternative == "less":
        return float(np.quantile(differences, 1 - alpha) < 0)

    lower, upper = np.quantile(differences, [alpha / 2, 1 - alpha / 2])
    return float(lower > 0 or upper < 0)


def holm_adjust(matrix):
    """Holm-adjust p-values across all available comparisons in a setup."""
    adjusted = np.full_like(matrix, np.nan)
    valid = np.isfinite(matrix)
    p = matrix[valid]
    if not len(p):
        return adjusted
    order = np.argsort(p)
    ranked = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    result = np.empty_like(p)
    result[order] = np.minimum(ranked, 1)
    adjusted[valid] = result
    return adjusted


def iqm(numbers):
    """Interquartile mean: average of the central 50% of an empirical distribution."""
    values = np.sort(np.asarray(numbers, dtype=float))
    n = len(values)
    lower = np.arange(n) / n
    upper = (np.arange(n) + 1) / n
    weights = np.maximum(0, np.minimum(upper, .75) - np.maximum(lower, .25))
    return float(np.sum(weights * values) / .5)


def format_p(p):
    """Avoid displaying very small but nonzero p-values as 0.000."""
    if not np.isfinite(p):
        return "N/A"
    return "<.001" if p < .001 else f"{p:.3f}"


def save_plot(fig, path, dpi):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {path}")


def p_heatmap(matrix, games, title, path, alpha, dpi, note=""):
    """Show actual p-values, highlighting unadjusted/adjusted significance."""
    fig, ax = plt.subplots(figsize=(max(9, len(games) * 1.75 + 2.4), 5.3))
    valid = np.isfinite(matrix)
    categories = np.ma.masked_where(~valid, (matrix < alpha).astype(float))
    cmap = ListedColormap(["#e9edf1", "#b8decf"])
    cmap.set_bad("#f3f3f3")
    ax.imshow(categories, vmin=0, vmax=1, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(games)), [short_game(g) for g in games], rotation=15, ha="right")
    ax.set_yticks(range(len(COMPARISONS)), list(COMPARISONS.values()))
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            p = matrix[row, col]
            label = format_p(p)
            ax.text(col, row, label, ha="center", va="center", fontsize=10,
                    weight="bold" if np.isfinite(p) and p < alpha else "normal")
    ax.set_title(title, pad=13)
    ax.legend(handles=[Patch(color="#b8decf", label=f"p < {alpha:g}"),
                       Patch(color="#e9edf1", label=f"p ≥ {alpha:g}")],
              loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    if note:
        fig.text(.5, .005, note, ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, .05 if note else 0, .94, 1))
    save_plot(fig, path, dpi)


def percentage_heatmap(matrix, games, title, path, dpi, subtitle=""):
    """For repeated subsampling, display % of samples with significant results."""
    fig, ax = plt.subplots(figsize=(max(9, len(games) * 1.75 + 2.4), 5.3))
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad("#eeeeee")
    picture = ax.imshow(np.ma.masked_invalid(matrix), vmin=0, vmax=100,
                        cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(games)), [short_game(g) for g in games], rotation=15, ha="right")
    ax.set_yticks(range(len(COMPARISONS)), list(COMPARISONS.values()))
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = matrix[row, col]
            label = f"{value:.0f}%" if np.isfinite(value) else "N/A"
            ax.text(col, row, label, ha="center", va="center", fontsize=10,
                    color="white" if np.isfinite(value) and value > 55 else "black")
    ax.set_title(title, pad=13)
    fig.colorbar(picture, ax=ax, shrink=.85, label="Significant comparisons (%)")
    if subtitle:
        fig.text(.5, .005, subtitle, ha="center", color="#555555", fontsize=9)
    fig.tight_layout(rect=(0, .05 if subtitle else 0, 1, 1))
    save_plot(fig, path, dpi)


def method_heatmap(welch, bootstrap, games, title, path, dpi):
    """Compare the two decision rules without pretending a CI decision is a p-value."""
    both_valid = np.isfinite(welch) & np.isfinite(bootstrap)
    categories = (np.nan_to_num(welch).astype(int) +
                  2 * np.nan_to_num(bootstrap).astype(int)).astype(float)
    categories[~both_valid] = np.nan
    cmap = ListedColormap(["#e9edf1", "#e4c98c", "#e3aca6", "#add7c0"])
    cmap.set_bad("#f3f3f3")
    fig, ax = plt.subplots(figsize=(max(9, len(games) * 1.75 + 2.4), 5.3))
    ax.imshow(np.ma.masked_invalid(categories), cmap=cmap, vmin=0, vmax=3,
              aspect="auto")
    ax.set_xticks(range(len(games)), [short_game(g) for g in games], rotation=15, ha="right")
    ax.set_yticks(range(len(COMPARISONS)), list(COMPARISONS.values()))
    names = ["Neither", "Welch", "Bootstrap", "Both"]
    for i in range(categories.shape[0]):
        for j in range(categories.shape[1]):
            v = categories[i, j]
            ax.text(j, i, names[int(v)] if np.isfinite(v) else "N/A",
                    ha="center", va="center", fontsize=9)
    ax.set_title(title, pad=13)
    ax.legend(handles=[Patch(color=cmap(i), label=n) for i, n in enumerate(names)],
              loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    fig.tight_layout(rect=(0, 0, .94, 1))
    save_plot(fig, path, dpi)


def aggregate_plot(groups, games, path, dpi):
    """Compare cross-environment mean/median/IQM of normalized mean differences."""
    names = list(COMPARISONS)
    summary = np.full((len(names), 3), np.nan)
    for i, exp in enumerate(names):
        effects = []
        for game in games:
            if game is None:
                continue
            scores = groups[game]["scores"]["final"]
            if "rainbow" not in scores or exp not in scores:
                continue
            r, c = scores["rainbow"].mean(), scores[exp].mean()
            if abs(r) < 1e-12:
                continue
            effects.append(100 * (r - c) / abs(r))
        if effects:
            summary[i] = [np.mean(effects), np.median(effects), iqm(effects)]

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    x = np.arange(len(names))
    for j, (label, color) in enumerate(zip(["Mean", "Median", "IQM"],
                                          ["#4477aa", "#66aa88", "#bb88cc"])):
        ax.bar(x + (j - 1) * .25, summary[:, j], width=.24, label=label, color=color)
    ax.axhline(0, color="#222222", lw=1)
    ax.set_xticks(x, list(COMPARISONS.values()), rotation=25, ha="right")
    ax.set_ylabel("Rainbow minus comparison (% of |Rainbow mean|)")
    ax.set_title("Aggregation sensitivity across environments\n"
                 "Descriptive statistics, not Welch p-values")
    ax.legend()
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save_plot(fig, path, dpi)


def conclusion_change_plot(reference, results, bootstrap, sampled, alpha, path, dpi):
    """Summarize how often a protocol changes the significant/non-significant decision."""
    labels, rates = [], []
    baseline = np.isfinite(reference)
    baseline_sig = reference < alpha

    for key, label in [("best_both", "Best seeds (both)"),
                       ("best_rainbow", "Best Rainbow seeds"),
                       ("best_episode", "Best episode"),
                       ("checkpoint", "Best checkpoint")]:
        other = results[key]
        valid = baseline & np.isfinite(other)
        if valid.any():
            labels.append(label)
            rates.append(100 * np.mean((other[valid] < alpha) != baseline_sig[valid]))

    for k, item in sampled.items():
        valid = np.isfinite(item["changed"])
        if valid.any():
            labels.append(f"Random {k} seeds")
            rates.append(float(np.mean(item["changed"][valid])))

    valid = baseline & np.isfinite(bootstrap)
    if valid.any():
        labels.append("Bootstrap CI")
        rates.append(100 * np.mean(bootstrap[valid].astype(bool) != baseline_sig[valid]))

    if not labels:
        return
    fig, ax = plt.subplots(figsize=(10.2, max(4.7, len(labels) * .44 + 1.5)))
    y = np.arange(len(labels))
    ax.barh(y, rates, color="#5686aa")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, max(10, max(rates) * 1.2))
    ax.set_xlabel("Comparisons with a changed significance decision (%)")
    ax.set_title("Sensitivity relative to all-seed Welch results\n"
                 "Exploratory: different protocols do not have equally valid p-values")
    for i, rate in enumerate(rates):
        ax.text(rate + max(rates) * .015 + .2, i, f"{rate:.1f}%", va="center")
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save_plot(fig, path, dpi)


def detection_summary(results, sampled, boot, alpha, games, base, args):
    """Count environments with at least 80% detection for each evaluation protocol.

    Fixed protocols give a single test per environment (0% or 100%).
    Repeated random-seed protocols give empirical significance frequencies.
    This table measures detection consistency, not whether an effect exists.
    """
    protocol_rates = {
        "All seeds": 100 * (results["reference"] < alpha).astype(float),
        f"Best {args.best_n} (both)": 100 * (results["best_both"] < alpha).astype(float),
        f"Best {args.best_n} Rainbow": 100 * (results["best_rainbow"] < alpha).astype(float),
        "Best episode": 100 * (results["best_episode"] < alpha).astype(float),
    }
    for key, label in [("checkpoint", "Best checkpoint")]:
        if np.isfinite(results[key]).any():
            protocol_rates[label] = 100 * (results[key] < alpha).astype(float)
    for k in args.seed_counts:
        protocol_rates[f"Random {k}"] = sampled[k]["significant"]
    protocol_rates["Bootstrap CI"] = 100 * boot

    # Preserve missing values instead of classifying them as non-significant.
    keys = ["reference", "best_both", "best_rainbow", "best_episode"]
    labels = list(protocol_rates)
    raw_arrays = [results[key] for key in keys]
    if "Best checkpoint" in protocol_rates:
        raw_arrays.append(results["checkpoint"])
    raw_arrays += [sampled[k]["significant"] for k in args.seed_counts]
    raw_arrays.append(boot)
    for label, original in zip(labels, raw_arrays):
        protocol_rates[label] = np.where(np.isfinite(original), protocol_rates[label], np.nan)

    counts = np.full((len(COMPARISONS), len(labels)), np.nan)
    available = np.zeros_like(counts, dtype=int)
    for col, label in enumerate(labels):
        rates = protocol_rates[label]
        available[:, col] = np.isfinite(rates).sum(axis=1)
        counts[:, col] = np.sum(rates >= args.detection_threshold, axis=1)
        counts[available[:, col] < args.min_environments, col] = np.nan

    fig, ax = plt.subplots(figsize=(max(11, len(labels) * 1.42 + 2), 6.4))
    consistent = np.ma.masked_invalid((counts >= args.min_environments).astype(float))
    consistent.mask = ~np.isfinite(counts)
    cmap = ListedColormap(["#e8edf2", "#b8decf"])
    cmap.set_bad("#f0f0f0")
    ax.imshow(consistent, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(labels)), labels, rotation=28, ha="right")
    ax.set_yticks(range(len(COMPARISONS)), list(COMPARISONS.values()))
    for row in range(len(COMPARISONS)):
        for col in range(len(labels)):
            if not np.isfinite(counts[row, col]):
                cell = "N/A"
            else:
                n = int(counts[row, col])
                cell = f"{'✓ ' if n >= args.min_environments else ''}{n}/{available[row, col]}"
            ax.text(col, row, cell, ha="center", va="center", fontsize=9,
                    weight="bold" if np.isfinite(counts[row, col]) and counts[row, col] >= args.min_environments else "normal")
    ax.set_title(f"Detection consistency across evaluation protocols\n"
                 f"At least {args.min_environments} environments with detection rate ≥ {args.detection_threshold:g}%",
                 pad=15)
    ax.legend(handles=[Patch(color="#b8decf", label="Meets criterion"),
                       Patch(color="#e8edf2", label="Does not meet criterion"),
                       Patch(color="#f0f0f0", label="Insufficient data")],
              loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    fig.text(.5, .005, "Exploratory consistency measure, not evidence that an effect exists; fixed protocols use one decision per environment.",
             ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, .045, .92, 1))
    save_plot(fig, base / "detection_consistency_summary.png", args.dpi)


def make_figures(data, args):
    rng = np.random.default_rng(args.seed)
    settings = sorted({(kind, setup) for kind, setup, _ in data})
    if not settings:
        raise ValueError("No data matched the selected filters")

    for kind, setup in settings:
        entries = [(key, entry) for key, entry in data.items() if key[:2] == (kind, setup)]
        games = sorted((key[2] for key, _ in entries),
                       key=lambda g: (GAME_ORDER.index(short_game(g))
                                      if short_game(g) in GAME_ORDER else 99, short_game(g)))
        by_game = {key[2]: entry for key, entry in entries}
        base = args.output / f"{kind}_{setup}"
        shape = (len(COMPARISONS), len(games))
        results = {key: np.full(shape, np.nan) for key in
                   ("reference", "best_both", "best_rainbow", "best_episode", "checkpoint")}
        boot = np.full(shape, np.nan)
        sampled = {k: {"significant": np.full(shape, np.nan),
                       "changed": np.full(shape, np.nan)} for k in args.seed_counts}

        for col, game in enumerate(games):
            entry = by_game[game]
            current = entry["scores"]
            if "rainbow" not in current["final"]:
                continue
            for row, exp in enumerate(COMPARISONS):
                if exp not in current["final"]:
                    continue
                x, y = current["final"]["rainbow"], current["final"][exp]
                reference = welch_p(x, y, args.alternative)
                results["reference"][row, col] = reference

                # Biased selection: take highest-return training seeds.
                top_x = np.sort(x)[-args.best_n:]
                top_y = np.sort(y)[-args.best_n:]
                if min(len(x), len(y)) >= args.best_n:
                    results["best_both"][row, col] = welch_p(top_x, top_y, args.alternative)
                    results["best_rainbow"][row, col] = welch_p(top_x, y, args.alternative)

                # Best episode is already saved as one number per training seed.
                results["best_episode"][row, col] = welch_p(
                    current["best_episode"]["rainbow"], current["best_episode"][exp],
                    args.alternative)

                # Only available if the CSV contains several shared checkpoints.
                if entry["has_checkpoints"]:
                    results["checkpoint"][row, col] = welch_p(
                        current["best_checkpoint"]["rainbow"],
                        current["best_checkpoint"][exp], args.alternative)

                boot[row, col] = bootstrap_detects(
                    x, y, args.alternative, args.alpha, args.bootstrap_resamples, rng)

                for k in args.seed_counts:
                    samples = sampled_pvalues(x, y, k, args.repeats, rng, args.alternative)
                    if samples is None:
                        continue
                    sampled[k]["significant"][row, col] = 100 * np.mean(samples < args.alpha)
                    sampled[k]["changed"][row, col] = (
                        100 * np.mean((samples < args.alpha) != (reference < args.alpha))
                        if np.isfinite(reference) else np.nan)

        alt_label = {"greater": "Rainbow > comparison", "less": "Rainbow < comparison",
                     "two-sided": "Rainbow ≠ comparison"}[args.alternative]
        for name, text in [
            ("reference", "All seeds, fixed final checkpoint"),
            ("best_both", f"Best {args.best_n} seeds from each algorithm (selected)"),
            ("best_rainbow", f"Best {args.best_n} Rainbow seeds vs all comparison seeds (selected)"),
            ("best_episode", "Best observed episode per seed instead of mean return"),
            ("checkpoint", "Best mean-return checkpoint per seed"),
        ]:
            if name == "checkpoint" and not np.isfinite(results[name]).any():
                print(f"{kind}/{setup}: no multi-frame data, skipping checkpoint plot")
                continue
            p_heatmap(results[name], games,
                      f"{kind}, {setup} — {text}\nWelch p-values ({alt_label})",
                      base / f"{name}_welch_pvalues.png", args.alpha, args.dpi,
                      "Selected/evaluated on the same data: exploratory only" if name != "reference" else "")

        adjusted = holm_adjust(results["reference"])
        p_heatmap(adjusted, games,
                  f"{kind}, {setup} — All seeds, fixed final checkpoint\n"
                  f"Holm-adjusted Welch p-values ({alt_label})",
                  base / "reference_holm_pvalues.png", args.alpha, args.dpi)

        for k, matrices in sampled.items():
            percentage_heatmap(matrices["significant"], games,
                               f"{kind}, {setup} — {k} random seeds per algorithm\n"
                               f"Significant Welch tests over {args.repeats:,} random selections",
                               base / f"random_{k}_significant_rate.png", args.dpi)
            percentage_heatmap(matrices["changed"], games,
                               f"{kind}, {setup} — {k} random seeds per algorithm\n"
                               "Fraction of conclusions differing from the all-seed reference",
                               base / f"random_{k}_conclusion_change.png", args.dpi,
                               "Percentage of resamples that change significance status")

        # The bootstrap test produces a confidence-interval decision, not a p-value.
        welch = np.where(np.isfinite(results["reference"]),
                         (results["reference"] < args.alpha).astype(float), np.nan)
        method_heatmap(welch, boot, games,
                       f"{kind}, {setup} — Welch vs percentile bootstrap CI\n"
                       f"All seeds, nominal α = {args.alpha:g}",
                       base / "welch_vs_bootstrap_decisions.png", args.dpi)

        detection_summary(results, sampled, boot, args.alpha, games, base, args)
        # Remove median p-value figures from older runs in the same directory.
        for old_plot in base.glob("random_*_median_pvalues.png"):
            old_plot.unlink()

        conclusion_change_plot(results["reference"], results, boot, sampled,
                               args.alpha, base / "conclusion_change_summary.png", args.dpi)
        aggregate_plot(by_game, games, base / "aggregation_mean_median_iqm.png", args.dpi)

        print(f"\nFinished {kind}/{setup}. Only PNG files were created.")
        if np.isfinite(results["checkpoint"]).sum() == 0:
            print("Checkpoint comparison requires multiple evaluation frames per seed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("evaluation_bias_plots"))
    parser.add_argument("--setup", help="Optional setup filter, e.g. base20")
    parser.add_argument("--env-type", help="Optional environment type filter, e.g. minatar")
    parser.add_argument("--alternative", choices=["greater", "less", "two-sided"],
                        default="greater", help="Default tests Rainbow > comparison")
    parser.add_argument("--alpha", type=float, default=.05)
    parser.add_argument("--best-n", type=int, default=5)
    parser.add_argument("--seed-counts", nargs="+", type=int, default=[3, 5, 10, 20])
    parser.add_argument("--repeats", type=int, default=1000)
    parser.add_argument("--detection-threshold", type=float, default=80,
                        help="Detection rate required in each environment (default: 80%%)")
    parser.add_argument("--min-environments", type=int, default=3,
                        help="Minimum environments meeting threshold (default: 3)")
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dpi", type=int, default=180)
    args = parser.parse_args()
    if (not 0 < args.alpha < 1 or args.best_n < 2 or args.repeats < 1
            or args.bootstrap_resamples < 100 or any(k < 2 for k in args.seed_counts)
            or not 0 <= args.detection_threshold <= 100 or args.min_environments < 1):
        parser.error("Use 0 < alpha < 1, best-n >= 2, repeats >= 1, "
                     "bootstrap-resamples >= 100, seed-counts >= 2, "
                     "0 <= detection-threshold <= 100, min-environments >= 1")

    data = read_scores(args.csv, args.setup, args.env_type)
    make_figures(data, args)


if __name__ == "__main__":
    main()
