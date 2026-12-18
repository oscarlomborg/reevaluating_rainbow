"""Run the MinAtar analysis and save its figures and final summary.

Example:
    python evaluation/run_evaluation.py --csv experiments/minatar/setup1/mean_returns.csv \
        --output minatar_evaluation/setup1
"""

import argparse
import csv
from pathlib import Path

from detection_rates import plot_detection_rates
from effect_plots import plot_effect_heatmaps, plot_normalized_bars
from learning_plots import plot_learning_and_final
from utils import read_csv, final_scores, group_by_setup, safe_name
from false_positive_rate import make_plot as plot_false_positive_rates
from tabular_data import plot_tabular_data
from tabular_sim import plot_tabular_sim
from power_analysis import plot_power_analysis


def main():
    parser = argparse.ArgumentParser(description="Create MinAtar evaluation plots")
    parser.add_argument("--csv", type=Path,
                        default=Path("experiments/minatar/base/mean_returns.csv"))
    parser.add_argument("--output", type=Path, default=Path("minatar_evaluation/base"))
    parser.add_argument("--env-type", help="Optional environment-type filter")
    parser.add_argument("--setup", action="append", help="Optional setup filter (repeatable)")
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--detection-repeats", type=int, default=1_000)
    parser.add_argument("--detection-seed-counts", nargs="+", type=int, default=[3, 5, 10])
    parser.add_argument("--detection-reference-seeds", type=int, default=20)
    parser.add_argument("--no-detection-analysis", action="store_true")
    parser.add_argument("--effect-sizes", nargs="+", type=float, default=[1.0])
    args = parser.parse_args()

    data = read_csv(args.csv, args.env_type, set(args.setup or []))
    if not data:
        parser.error("No data matched your setup and environment filters.")
    args.output.mkdir(parents=True, exist_ok=True)

    # 4.1 Rainbow performance
    frames, summary = plot_learning_and_final(
        data, args.output, args.bootstrap_resamples, args.bootstrap_seed, args.dpi
    )
    plot_effect_heatmaps(
        data, frames, args.output, args.bootstrap_resamples, args.bootstrap_seed, args.dpi
    )
    plot_normalized_bars(data, frames, args.output, args.dpi)

    # 4.2 Individual comparisons
    if not args.no_detection_analysis:
        plot_detection_rates(
            data, frames, args.output,
            repeats=args.detection_repeats,
            seed=args.bootstrap_seed,
            dpi=args.dpi,
            sample_sizes=args.detection_seed_counts,
            reference_seeds=args.detection_reference_seeds
        )

    rainbow = {}
    for (kind, setup, experiment, game), runs in data.items():
        if experiment == "rainbow":
            rainbow[kind, setup, game] = final_scores(runs, frames[kind, game])

    plot_false_positive_rates(
        rainbow, args.output / "rainbow_vs_rainbow_false_positive_rate.png",
        repeats=5000, resamples=2000, seed=args.bootstrap_seed, dpi=args.dpi
    )

    # 4.3 Empirical reporting across environments
    for (kind, setup), models in group_by_setup(data).items():
        folder = args.output / "tabular_data" / safe_name(f"{kind}_{setup}")
        plot_tabular_data(models, frames, kind, folder, seed=args.bootstrap_seed,
                          reference_seeds=args.detection_reference_seeds)

    # 4.4 Controlled simulations
    plot_power_analysis(args.output, seed=args.bootstrap_seed)
    for d in args.effect_sizes:
        plot_tabular_sim(args.output / "tabular_sim", d, seed=args.bootstrap_seed)

    if summary:
        path = args.output / "final_summary.csv"
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
        print(f"[saved] {path}")
    print(f"Done: {len(data)} experiment/environment combinations")


if __name__ == "__main__":
    main()
