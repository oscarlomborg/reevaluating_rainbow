"""P(false negative) / sample-size analysis for Rainbow on MinAtar.

Based on Colas, Sigaud & Oudeyer (2018), Section 4.2.
Uses a shifted-t approximation for Welch's t-test, two-sided by default:
    H1: mean(Rainbow) != mean(comparison)

For each comparison, the main annotation and summary heatmaps use the
pilot-estimated effect magnitude |mean(Rainbow) - mean(comparison)|.
Effect labels express this difference as a percentage of |mean(Rainbow)|.
The probability calculations use the original score units (not the percentages).

Input CSV columns:
    env_type,setup,experiment,environment,seed,frame,mean_return

Example:
    python minatar_type_ii_colas.py --csv experiments/minatar/base20/mean_returns.csv

Output: PNG figures only. No CSV files.
"""

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.stats import t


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
EFFECT_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#17becf", "#8c564b"]


def short_game(name):
    return name.replace("MinAtar_", "").replace("-v0", "").replace("-v1", "")


def file_name(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")


def read_pilot_scores(path, env_type=None, setup=None):
    """Read seed-level scores at the final frame shared by all configurations."""
    runs = defaultdict(lambda: defaultdict(dict))
    with path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            kind = row["env_type"].strip()
            current_setup = row["setup"].strip()
            if env_type and kind != env_type:
                continue
            if setup and current_setup != setup:
                continue

            key = (kind, current_setup, row["experiment"].strip(), row["environment"].strip())
            runs[key][int(row["seed"])][int(row["frame"])] = float(row["mean_return"])

    # Same convention as the main evaluation: compare models at a shared frame.
    frame_sets = defaultdict(list)
    for (kind, current_setup, experiment, game), seeds in runs.items():
        frame_sets[(kind, game)].extend(set(frames) for frames in seeds.values())

    final_frames = {}
    for key, sets in frame_sets.items():
        common = set.intersection(*sets)
        if common:
            final_frames[key] = max(common)
        else:
            print(f"No shared evaluation frame for {key}; skipping.")

    groups = defaultdict(dict)
    for (kind, current_setup, experiment, game), seeds in runs.items():
        frame = final_frames.get((kind, game))
        if frame is not None:
            values = np.array([scores[frame] for _, scores in sorted(seeds.items())])
            groups[(kind, current_setup, game)][experiment] = values

    return groups


def welch_beta(n, effect, sd_rainbow, sd_other, alpha, alternative="two-sided"):
    """Approximate Type II error using the shifted-t approach in Colas et al."""
    n = np.asarray(n, dtype=float)
    var_r = sd_rainbow ** 2 / n
    var_c = sd_other ** 2 / n
    se = np.sqrt(var_r + var_c)

    # Welch-Satterthwaite degrees of freedom for equal group sizes.
    df = (var_r + var_c) ** 2 / ((var_r ** 2 + var_c ** 2) / (n - 1))
    effect_in_se = effect / se

    if alternative == "two-sided":
        # The test rejects in either tail, so the effect direction is irrelevant.
        cutoff = t.ppf(1 - alpha / 2, df)
        return t.cdf(cutoff - abs(effect_in_se), df) - t.cdf(-cutoff - abs(effect_in_se), df)

    cutoff = t.ppf(1 - alpha, df)
    return t.cdf(cutoff - effect_in_se, df)


def compare_models(rainbow, other, sizes, effects, alpha, target_beta,
                   max_seeds, alternative="two-sided"):
    """Calculate beta curves and the first N meeting the target for each effect."""
    if len(rainbow) < 2 or len(other) < 2:
        return None

    sd_r, sd_c = rainbow.std(ddof=1), other.std(ddof=1)
    if sd_r == 0 and sd_c == 0:
        return None

    rainbow_mean = float(rainbow.mean())
    other_mean = float(other.mean())

    # Express all relative effects as a percentage of Rainbow's pilot mean.
    baseline = abs(rainbow_mean)
    if baseline < 1e-12:
        return None  # A percentage of a zero Rainbow mean is undefined.

    curves = {}
    required = {}
    for fraction in effects:
        effect = fraction * baseline  # Assumed true advantage, not observed difference.
        beta = welch_beta(sizes, effect, sd_r, sd_c, alpha, alternative)
        curves[fraction] = beta
        meets_target = sizes[beta <= target_beta]
        required[fraction] = int(meets_target[0]) if len(meets_target) else None

    observed_diff = rainbow_mean - other_mean
    pilot_relative_pct = 100 * observed_diff / baseline
    # The signed percentage shows which model performed better.
    # For the two-sided power calculation, use the absolute difference in raw scores.
    pilot_effect = (abs(observed_diff) if alternative == "two-sided"
                    else observed_diff)
    observed_curve = None
    observed_required = None
    if pilot_effect > 0:
        observed_curve = welch_beta(sizes, pilot_effect, sd_r, sd_c, alpha, alternative)
        meets_target = sizes[observed_curve <= target_beta]
        observed_required = int(meets_target[0]) if len(meets_target) else None

    return {
        "curves": curves,
        "required": required,
        "pilot_n": (len(rainbow), len(other)),
        "pilot_sds": (sd_r, sd_c),
        "pilot_means": (rainbow_mean, other_mean),
        "current_n": min(len(rainbow), len(other)),
        "baseline": baseline,
        "observed_diff": observed_diff,
        "pilot_relative_pct": pilot_relative_pct,
        "pilot_effect": pilot_effect,
        "observed_curve": observed_curve,
        "observed_required": observed_required,
    }


def plot_beta(ax, title, result, sizes, effects, target_beta, max_seeds, compact=False, show_observed_diff=True):
    """Figure 5-style beta versus N plot, with effect size as separate curves."""
    if result is None:
        ax.set_axis_off()
        return

    for i, fraction in enumerate(effects):
        beta = result["curves"][fraction]
        label = f"ε = {fraction:.0%} of Rainbow mean"
        ax.plot(sizes, beta * 100, color=EFFECT_COLORS[i % len(EFFECT_COLORS)],
                linewidth=1.8, label=label)

    if show_observed_diff and result.get("observed_curve") is not None:
        ax.plot(sizes, result["observed_curve"] * 100, color="#111111", linewidth=2.0,
                linestyle="-.", label=f"ε = pilot |Δ| ({abs(result['pilot_relative_pct']):.1f}% of Rainbow)")

    # The paper's main rule: choose N where beta falls below the chosen target.
    ax.axhline(100 * target_beta, color="#262626", linewidth=1.3,
               linestyle="--", label=f"P(false negative) target = {target_beta:.0%}")
    ax.axvline(result["current_n"], color="#777777", linewidth=1.1,
               linestyle=":", label=f"Current N = {result['current_n']}")
    ax.set_xlim(2, max_seeds)
    ax.set_ylim(0, 100)
    ax.set_title(title, fontsize=10 if compact else 12)
    ax.set_xlabel("Seeds per algorithm (N)")
    ax.set_ylabel("P(false negative) (%)")
    ax.grid(alpha=0.2)


def environment_panels(kind, setup, game, results, sizes, args):
    """One readable figure containing Rainbow versus all seven comparisons."""
    fig, axes = plt.subplots(2, 4, figsize=(17, 9), sharex=True, sharey=True)
    for ax, (comparison, label) in zip(axes.flat, COMPARISONS.items()):
        result = results.get(comparison)
        if result:
            plot_beta(ax, f"Rainbow vs {label}", result, sizes, args.effects,
                      args.target_beta, args.max_seeds, compact=True,
                      show_observed_diff=args.show_observed_diff)
            if args.summary_effect_mode == "xdiff":
                needed = result["observed_required"]
                effect_label = f"pilot Δ = {result['pilot_relative_pct']:+.1f}% of Rainbow"
            else:
                needed = result["required"][args.highlight_effect]
                effect_label = f"{args.highlight_effect:.0%} of Rainbow mean"

            needed_text = str(needed) if needed is not None else (
                "N/A" if args.summary_effect_mode == "xdiff"
                and result["observed_curve"] is None else f">{args.max_seeds}"
            )
            power_target = 100 * (1 - args.target_beta)
            ax.text(0.98, 0.96,
                    f"N for {power_target:.0f}% power: {needed_text}\n"
                    f"at {effect_label}",
                    ha="right", va="top", transform=ax.transAxes, fontsize=8,
                    bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"))
        else:
            ax.set_title(f"Rainbow vs {label}\nNo usable pilot comparison", fontsize=10)
            ax.set_axis_off()

    axes.flat[-1].set_axis_off()
    legend_items = [Line2D([0], [0], color=EFFECT_COLORS[i % len(EFFECT_COLORS)], lw=2,
                           label=f"ε = {fraction:.0%} of Rainbow mean")
                    for i, fraction in enumerate(args.effects)]
    if args.show_observed_diff:
        legend_items.append(Line2D([0], [0], color="#111111", ls="-.", lw=2,
                                   label="ε = pilot |Δ| (% of Rainbow mean)"))
    legend_items += [Line2D([0], [0], color="#262626", ls="--", label=f"P(false negative) target {args.target_beta:.0%}"),
                     Line2D([0], [0], color="#777777", ls=":", label="Available seeds")]
    fig.legend(handles=legend_items, loc="lower center", ncol=min(len(legend_items), 6),
               bbox_to_anchor=(0.5, 0.015), fontsize=10)
    fig.suptitle(f"{short_game(game)} ({kind}, {setup}) — P(false negative) vs number of seeds\n"
                 f"{args.alternative.title()} Welch test, α={args.alpha:g}; pilot-based Colas et al. approximation",
                 fontsize=15)
    fig.tight_layout(rect=(0, 0.08, 1, 0.91), h_pad=2.0)
    out = args.output / "environment_panels" / f"{file_name(kind + '_' + setup + '_' + short_game(game))}.png"
    save_figure(fig, out, args.dpi)


def single_plot(kind, setup, game, comparison, result, sizes, args):
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    plot_beta(ax, f"{short_game(game)} — Rainbow vs {COMPARISONS[comparison]}\n"
              f"P(false negative) ({args.alternative} Welch, α={args.alpha:g})",
              result, sizes, args.effects, args.target_beta, args.max_seeds,
              show_observed_diff=args.show_observed_diff)
    ax.legend(fontsize=9, loc="upper right")
    fig.tight_layout()
    name = file_name(f"{kind}_{setup}_{short_game(game)}_rainbow_vs_{comparison}") + ".png"
    save_figure(fig, args.output / "individual_comparisons" / name, args.dpi)


def summary_heatmaps(kind, setup, all_results, args):
    """Show N required and beta at existing N for the chosen summary assumption."""
    games = sorted({game for (group_kind, group_setup, game) in all_results
                    if (group_kind, group_setup) == (kind, setup)},
                   key=lambda name: (GAME_ORDER.index(short_game(name))
                                     if short_game(name) in GAME_ORDER else 99, short_game(name)))
    comparisons = list(COMPARISONS)
    n_required = np.full((len(comparisons), len(games)), np.nan)
    beta_now = np.full_like(n_required, np.nan)
    for col, game in enumerate(games):
        for row, comparison in enumerate(comparisons):
            result = all_results[(kind, setup, game)].get(comparison)
            if result is None:
                continue
            if args.summary_effect_mode == "xdiff":
                if result.get("observed_curve") is None:
                    continue
                required = result["observed_required"]
                n_required[row, col] = required if required is not None else args.max_seeds + 1
                sd_r, sd_c = result["pilot_sds"]
                beta_now[row, col] = 100 * float(welch_beta(
                    result["current_n"], result["pilot_effect"], sd_r, sd_c,
                    args.alpha, args.alternative
                ))
            else:
                required = result["required"][args.highlight_effect]
                n_required[row, col] = required if required is not None else args.max_seeds + 1
                sd_r, sd_c = result["pilot_sds"]
                beta_now[row, col] = 100 * float(welch_beta(
                    result["current_n"], args.highlight_effect * result["baseline"],
                    sd_r, sd_c, args.alpha, args.alternative
                ))

    labels = [short_game(g) for g in games]
    row_labels = [COMPARISONS[name] for name in comparisons]
    base = args.output / "summaries"

    for key, array, title, colorbar_label in [
        ("required_seeds", n_required,
         f"Seeds per group required for P(false negative) ≤ {args.target_beta:.0%}",
         "Minimum planned seeds / algorithm"),
        ("beta_at_available_seeds", beta_now,
         "Estimated P(false negative) at available seed counts", "P(false negative) (%)"),
    ]:
        fig, ax = plt.subplots(figsize=(max(9, len(games) * 1.65 + 3), 6.3))
        masked = np.ma.masked_invalid(array)
        cmap = plt.get_cmap("viridis_r").copy()
        cmap.set_bad("#ededed")
        img = ax.imshow(masked, aspect="auto", cmap=cmap,
                        vmin=0, vmax=args.max_seeds if key == "required_seeds" else 100)
        ax.set_xticks(np.arange(len(games)), labels, rotation=15, ha="right")
        ax.set_yticks(np.arange(len(comparisons)), row_labels)
        for row in range(len(comparisons)):
            for col in range(len(games)):
                value = array[row, col]
                if np.isnan(value):
                    text_value = "N/A"
                elif key == "required_seeds" and value > args.max_seeds:
                    text_value = f">{args.max_seeds}"
                elif key == "required_seeds":
                    text_value = str(int(value))
                else:
                    text_value = f"{value:.0f}%"
                # Include the pilot difference in percent beneath each heatmap value.
                pilot = all_results[(kind, setup, games[col])].get(comparisons[row])
                if args.summary_effect_mode == "xdiff" and pilot is not None:
                    text_value += f"\nΔ={pilot['pilot_relative_pct']:+.1f}%"
                ax.text(col, row, text_value, ha="center", va="center",
                        fontsize=8.5, color="white" if np.isfinite(value)
                        and value > (args.max_seeds * .52 if key == "required_seeds" else 52)
                        else "black")
        fig.colorbar(img, ax=ax, shrink=0.85, label=colorbar_label)
        if args.summary_effect_mode == "xdiff":
            effect_note = "Assumed effect: pilot difference as % of Rainbow mean (signed % shown in each cell)"
        else:
            effect_note = f"Assumed effect: {args.highlight_effect:.0%} of Rainbow pilot mean"
        fig.suptitle(f"{kind}, {setup} — {title}\n{effect_note}", fontsize=13)
        fig.tight_layout()
        save_figure(fig, base / f"{file_name(kind + '_' + setup)}_{key}.png", args.dpi)


def save_figure(fig, filename, dpi):
    filename.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filename, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {filename}")


def run(args):
    groups = read_pilot_scores(args.csv, args.env_type, args.setup)
    sizes = np.arange(2, args.max_seeds + 1)
    results_by_group = {}
    usable = 0

    for (kind, setup, game), models in sorted(groups.items()):
        rainbow = models.get("rainbow")
        if rainbow is None:
            continue
        results = {}
        print(f"\n{short_game(game)} ({kind}, {setup}), Rainbow pilot seeds: {len(rainbow)}")
        for comparison, label in COMPARISONS.items():
            other = models.get(comparison)
            result = (compare_models(rainbow, other, sizes, args.effects,
                                     args.alpha, args.target_beta, args.max_seeds,
                                     alternative=args.alternative)
                      if other is not None else None)
            results[comparison] = result
            if result is None:
                print(f"  {label}: missing or unusable pilot data")
                continue
            usable += 1
            if args.summary_effect_mode == "xdiff":
                if result["observed_curve"] is not None:
                    n_needed = result["observed_required"]
                    needed_text = str(n_needed) if n_needed is not None else f">{args.max_seeds}"
                    sd_r, sd_c = result["pilot_sds"]
                    current_beta = float(welch_beta(
                        result["current_n"], result["pilot_effect"], sd_r, sd_c,
                        args.alpha, args.alternative
                    ))
                    effect_text = f"pilot Δ={result['pilot_relative_pct']:+.1f}% of Rainbow"
                else:
                    needed_text = "N/A"
                    current_beta = float("nan")
                    effect_text = (f"pilot Δ={result['pilot_relative_pct']:+.1f}% of Rainbow "
                                   "(no nonzero effect in tested direction)")
            else:
                n_needed = result["required"][args.highlight_effect]
                needed_text = str(n_needed) if n_needed is not None else f">{args.max_seeds}"
                sd_r, sd_c = result["pilot_sds"]
                current_beta = float(welch_beta(
                    result["current_n"], args.highlight_effect * result["baseline"],
                    sd_r, sd_c, args.alpha, args.alternative
                ))
                effect_text = f"effect={args.highlight_effect:.0%} of Rainbow mean"
            observed_text = ""
            if args.show_observed_diff and args.summary_effect_mode != "xdiff":
                if result["observed_curve"] is not None:
                    observed_needed = result["observed_required"]
                    observed_need_text = str(observed_needed) if observed_needed is not None else f">{args.max_seeds}"
                    observed_text = (f"; pilot Δ={result['pilot_relative_pct']:+.1f}% of Rainbow, "
                                     f"required N at pilot Δ: {observed_need_text}")
                else:
                    observed_text = (f"; pilot Δ={result['pilot_relative_pct']:+.1f}% of Rainbow "
                                     "(no pilot-effect curve)")
            beta_text = f"{current_beta:.1%}" if np.isfinite(current_beta) else "N/A"
            print(f"  {label:18} pilot N={result['pilot_n']} "
                  f"SD={tuple(round(float(s), 2) for s in result['pilot_sds'])} "
                  f"β at N={result['current_n']}: {beta_text}; "
                  f"required N: {needed_text} "
                  f"({effect_text})"
                  f"{observed_text}")
            if args.individual_plots:
                single_plot(kind, setup, game, comparison, result, sizes, args)

        if any(value is not None for value in results.values()):
            results_by_group[(kind, setup, game)] = results
            environment_panels(kind, setup, game, results, sizes, args)

    for kind, setup in sorted({(k, s) for k, s, _ in results_by_group}):
        summary_heatmaps(kind, setup, results_by_group, args)

    if not usable:
        print("No valid Rainbow comparisons found. Check the input CSV and filters.")
    else:
        print(f"\nFinished {usable} Rainbow comparisons; PNG plots only.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True, help="Input mean_returns.csv")
    parser.add_argument("--output", type=Path, default=Path("type_ii_colas"))
    parser.add_argument("--env-type", default="minatar")
    parser.add_argument("--setup", help="Optional setup filter (e.g. base20)")
    parser.add_argument("--effects", type=float, nargs="+", default=[0.10, 0.20, 0.30, 0.50],
                        help="Assumed differences as fractions of Rainbow pilot mean")
    parser.add_argument("--highlight-effect", type=float, default=0.20,
                        help="Only used when --summary-effect-mode=fraction")
    parser.add_argument("--summary-effect-mode", choices=["xdiff", "fraction"], default="xdiff",
                        help="Summary assumption: pilot mean difference (default) or fixed fraction of Rainbow mean")
    parser.add_argument("--alternative", choices=["two-sided", "greater"],
                        default="greater",
                        help="Welch alternative: default two-sided; greater reproduces original directional analysis")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--target-beta", type=float, default=0.20)
    parser.add_argument("--max-seeds", type=int, default=50)
    parser.add_argument("--individual-plots", action="store_true",
                        help="Also create a separate Figure 5-style plot per comparison")
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--hide-observed-diff", action="store_true",
                        help="Hide the pilot effect curve without changing the summary calculation")
    args = parser.parse_args()

    args.show_observed_diff = not args.hide_observed_diff

    # Include the chosen summary effect in the curves.
    if args.summary_effect_mode == "fraction" and args.highlight_effect not in args.effects:
        args.effects = sorted(set(args.effects + [args.highlight_effect]))
    if not 0 < args.alpha < 1 or not 0 < args.target_beta < 1 or args.max_seeds < 2:
        parser.error("Choose 0 < alpha, beta < 1 and at least 2 planned seeds")
    if any(effect <= 0 for effect in args.effects):
        parser.error("All assumed effect sizes must be positive")

    run(args)


if __name__ == "__main__":
    main()
