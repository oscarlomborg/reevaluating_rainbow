"""Plots comparing Rainbow with DQN and the ablation experiments."""

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

from bootstrap_utils import bootstrap_relative_ci
from config import COLORS, COMPARISONS
from utils import (final_scores, group_by_setup, keyed_rng, pretty_game,
                   safe_name, save_plot, sorted_games)


def draw_effect_heatmap(kind, setup, games, values, ci_lowers, ci_uppers,
                        output_path, dpi):
    """Plot percentage changes in mean return, with 90% bootstrap CIs."""
    if not np.any(np.isfinite(values)):
        print(f"[skip heatmap] {(kind, setup)}: no complete comparisons")
        return

    fig, ax = plt.subplots(figsize=(max(12.5, len(games) * 2.7), 7.2))
    vmax = float(np.nanmax(np.abs(values)))
    # Include the confidence intervals when choosing the color scale.
    ci_values = np.concatenate((ci_lowers[np.isfinite(ci_lowers)],
                                ci_uppers[np.isfinite(ci_uppers)]))
    ci_vmax = float(np.max(np.abs(ci_values))) if len(ci_values) else 0.0
    vmax = max(vmax, ci_vmax, 1.0)
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad("#eeeeee")
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    heatmap = ax.imshow(np.ma.masked_invalid(values), cmap=cmap,
                        norm=norm, aspect="auto", interpolation="nearest")

    ax.set_xticks(np.arange(len(games)))
    ax.set_xticklabels([pretty_game(g) for g in games], rotation=12, ha="right")
    ax.set_yticks(np.arange(len(COMPARISONS)))
    ax.set_yticklabels([label for _, label, _ in COMPARISONS])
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
    ax.set_yticks(np.arange(-0.5, len(COMPARISONS), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)
    bar = fig.colorbar(heatmap, ax=ax, fraction=0.033, pad=0.035)
    bar.set_label("Relative difference in mean final return (% of Rainbow)")
    fig.text(0.5, 0.015,
             "Positive values mean the comparison outperforms Rainbow; negative values mean it underperforms.",
             ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save_plot(fig, output_path, dpi)

def draw_normalized_comparison_bars(kind, setup, rows, out_path, dpi):
    """Combined grouped bar chart across environments, normalized to Rainbow=100%."""
    if not rows:
        return

    comparisons = [exp for exp, _, _ in COMPARISONS]
    comp_labels = {exp: label for exp, label, _ in COMPARISONS}
    games = sorted_games({r["environment"] for r in rows})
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


def plot_effect_heatmaps(data, final_frames, output, resamples, seed, dpi):
    """Show relative mean-return changes with their 90% bootstrap intervals."""
    for (kind, setup), models in group_by_setup(data).items():
        games = sorted_games({game for exp, game in models})
        shape = (len(COMPARISONS), len(games))
        effects = np.full(shape, np.nan)
        lower = np.full(shape, np.nan)
        upper = np.full(shape, np.nan)

        for col, game in enumerate(games):
            frame = final_frames.get((kind, game))
            rainbow = models.get(("rainbow", game))
            if frame is None or rainbow is None:
                continue

            rainbow_scores = final_scores(rainbow, frame)
            rainbow_mean = rainbow_scores.mean()
            if np.isclose(rainbow_mean, 0, atol=1e-12):
                continue  # Relative differences need a nonzero reference value.

            for row, (exp, label, _) in enumerate(COMPARISONS):
                compared = models.get((exp, game))
                if compared is None:
                    continue

                scores = final_scores(compared, frame)
                effects[row, col] = 100 * (scores.mean() - rainbow_mean) / rainbow_mean
                if min(len(rainbow_scores), len(scores)) >= 2:
                    rng = keyed_rng(seed, ((kind, setup, game, exp), "component_relative_effect"))
                    lower[row, col], upper[row, col] = bootstrap_relative_ci(
                        rainbow_scores, scores, resamples, rng
                    )

        filename = safe_name(f"{kind}_{setup}") + ".png"
        draw_effect_heatmap(kind, setup, games, effects, lower, upper,
                            output / "rainbow_effect_heatmaps" / filename, dpi)


def plot_normalized_bars(data, final_frames, output, dpi):
    """Plot ablation returns as percentages, with Rainbow set to 100%."""
    for (kind, setup), models in group_by_setup(data).items():
        rows = []
        for game in sorted_games({game for exp, game in models}):
            frame = final_frames.get((kind, game))
            rainbow = models.get(("rainbow", game))
            if frame is None or rainbow is None:
                continue

            rainbow_mean = final_scores(rainbow, frame).mean()
            if np.isclose(rainbow_mean, 0, atol=1e-12):
                continue

            for exp, label, _ in COMPARISONS:
                compared = models.get((exp, game))
                if compared is None:
                    continue
                mean = final_scores(compared, frame).mean()
                rows.append({
                    "environment": game,
                    "experiment": exp,
                    "normalized_mean_percent": 100 * mean / rainbow_mean,
                })

        if rows:
            filename = safe_name(f"{kind}_{setup}_all_environments") + ".png"
            draw_normalized_comparison_bars(
                kind, setup, rows, output / "normalized_comparison_bars" / filename, dpi
            )
