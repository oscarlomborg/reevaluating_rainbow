"""Learning curves and final-return violin plots."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np

from bootstrap_utils import bootstrap_mean_ci
from config import MARKERS
from utils import (experiment_label, final_common_frame, group_by_environment,
                   keyed_rng, palette_for, pretty_game, safe_name, save_plot)


def add_learning_curves(ax, models, color_map, bootstrap_resamples, bootstrap_seed):
    names = [key[2] for key in models]
    duplicated_names = {n for n in names if names.count(n) > 1}
    for idx, (key, seeds) in enumerate(sorted(models.items())):
        # Only plot frames covered by every seed.
        first = max(min(values) for values in seeds.values())
        last = min(max(values) for values in seeds.values())
        if first > last:
            print(f"[skip curve] {key}: seed evaluation ranges do not overlap")
            continue
        frames = sorted({frame for values in seeds.values() for frame in values
                         if first <= frame <= last})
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

        # Flat data cannot form a violin shape.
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

        # Add a little jitter so overlapping seeds stay visible.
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


def plot_learning_and_final(data, output, bootstrap_resamples, bootstrap_seed, dpi):
    """Save individual learning curves, violin plots, and final_summary.csv rows."""
    by_game = group_by_environment(data)
    colors = palette_for(data)
    summary = []
    final_frames = {}

    for (kind, game), models in by_game.items():
        title = f"{pretty_game(game)} ({kind})"
        filename = safe_name(f"{kind}_{game}") + ".png"

        fig, ax = plt.subplots(figsize=(10, 5.5))
        add_learning_curves(ax, models, colors, bootstrap_resamples, bootstrap_seed)
        ax.set_title(f"{title}: mean return across seeds (90% bootstrap CI)")
        ax.legend(fontsize=8, ncol=2)
        save_plot(fig, output / "learning_curves" / filename, dpi)

        frame = final_common_frame(models)
        final_frames[(kind, game)] = frame
        if frame is None:
            print(f"[skip final] {title}: no shared evaluation frame")
            continue

        fig, ax = plt.subplots(figsize=(max(8, 1.45 * len(models)), 6))
        keys, groups = add_final_violinplots(
            ax, models, colors, frame, bootstrap_resamples, bootstrap_seed
        )
        fig.suptitle(title, fontsize=14)
        save_plot(fig, output / "final_violinplots" / filename, dpi)

        # Keep the final result for every experiment in one small CSV file.
        for key, values in zip(keys, groups):
            if len(values) >= 2:
                lower, upper = bootstrap_mean_ci(
                    values, bootstrap_resamples, keyed_rng(bootstrap_seed, (key, "final_mean"))
                )
            else:
                lower, upper = "", ""
            summary.append({
                "env_type": kind, "setup": key[1], "experiment": key[2],
                "environment": game, "frame": frame, "n_seeds": len(values),
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if len(values) > 1 else "",
                "median": float(np.median(values)),
                "mean_ci90_lower": lower, "mean_ci90_upper": upper,
            })

    # One additional figure shows the learning curves next to each other.
    if by_game:
        n = len(by_game)
        fig, axes = plt.subplots(1, n, figsize=(max(7.5, n * 4.2), 4.4), squeeze=False)
        for j, ((kind, game), models) in enumerate(by_game.items()):
            ax = axes[0, j]
            add_learning_curves(ax, models, colors, bootstrap_resamples, bootstrap_seed)
            ax.set_title(pretty_game(game))
            ax.set_xlabel("Steps (millions)")
            if j != 0:
                ax.set_ylabel("")
            ax.tick_params(axis="both", labelsize=8)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="lower center", ncol=min(4, len(labels)), fontsize=9)
        fig.tight_layout(rect=(0, 0.12 if handles else 0, 1, 1))
        save_plot(fig, output / "learning_curves_all_environments.png", dpi)

    return final_frames, summary
