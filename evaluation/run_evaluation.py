"""Run the MinAtar analysis and save its figures and final summary.

Example:
    python evaluation/run_evaluation.py --csv experiments/minatar/setup1/mean_returns.csv \
        --output minatar_evaluation/setup1
"""

import argparse
import csv
from pathlib import Path

from detection_plots import plot_detection_rates
from effect_plots import plot_effect_heatmaps, plot_normalized_bars
from learning_plots import plot_learning_and_final
from seed_count_plots import plot_seed_count_forest
from utils import read_csv


def main():
    parser = argparse.ArgumentParser(description="Create MinAtar evaluation plots")
    parser.add_argument("--csv", type=Path,
                        default=Path("experiments/minatar/setup1/mean_returns.csv"))
    parser.add_argument("--output", type=Path, default=Path("minatar_evaluation/setup1"))
    parser.add_argument("--env-type", help="Optional environment-type filter")
    parser.add_argument("--setup", action="append", help="Optional setup filter (repeatable)")
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--seed-count-resamples", "--subsample-bootstrap-resamples",
                        type=int, default=100_000)
    parser.add_argument("--detection-repeats", type=int, default=200)
    parser.add_argument("--detection-bootstrap-resamples", type=int, default=2_000)
    parser.add_argument("--no-detection-analysis", action="store_true")
    parser.add_argument("--no-seed-count-analysis", "--no-subsampling", action="store_true")
    args = parser.parse_args()

    data = read_csv(args.csv, args.env_type, set(args.setup or []))
    args.output.mkdir(parents=True, exist_ok=True)

    frames, summary = plot_learning_and_final(
        data, args.output, args.bootstrap_resamples, args.bootstrap_seed, args.dpi
    )
    plot_effect_heatmaps(
        data, frames, args.output, args.bootstrap_resamples, args.bootstrap_seed, args.dpi
    )
    plot_normalized_bars(data, frames, args.output, args.dpi)

    if not args.no_seed_count_analysis:
        plot_seed_count_forest(
            data, frames, args.output, args.seed_count_resamples,
            args.bootstrap_seed, args.dpi
        )
    if not args.no_detection_analysis:
        plot_detection_rates(
            data, frames, args.output, args.detection_repeats,
            args.detection_bootstrap_resamples, args.bootstrap_seed, args.dpi
        )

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
