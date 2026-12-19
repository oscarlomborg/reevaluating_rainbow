"""Run all figures for one MinAtar setup from the project root"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save plots on a server without a display.
import pandas as pd

from config import *
from detection_rates import plot_detection_rates
from relative_performance import plot_relative_performance
from false_positive_rates import plot_false_positive_rates
from performance_plots import plot_performance
from power_analysis import plot_power_analysis
from empirical_reporting import plot_empirical_reporting
from simulated_reporting import plot_simulated_reporting
from utils import safe_name

# Apply consistent font sizes to all figures
matplotlib.rcParams.update({
    "font.size": FONT_SIZE,
    "axes.titlesize": TITLE_SIZE,
    "axes.labelsize": LABEL_SIZE,
    "xtick.labelsize": TICK_SIZE,
    "ytick.labelsize": TICK_SIZE,
    "legend.fontsize": LEGEND_SIZE,
    "figure.titlesize": TITLE_SIZE,
})

def main():
    parser = argparse.ArgumentParser(description="Create MinAtar evaluation plots")
    parser.add_argument("--csv", type=Path, default=CSV_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    output = args.output

    if min(SAMPLE_SIZES) < 2 or 2 * max(SAMPLE_SIZES) > REFERENCE_SEEDS:
        raise ValueError("Each sample size needs two disjoint groups of at least two runs.")
    if any(d <= 0 for d in EFFECT_SIZES):
        raise ValueError("Use positive effects for beneficial games. The power plot includes d = 0.")

    # Read the experimental results and sort by seed
    data = pd.read_csv(args.csv).sort_values("seed")

    # Select the final evaluation checkpoint
    final = data[data["frame"] == data["frame"].max()]
    
    kind = final["env_type"].iloc[0]
    setup = final["setup"].iloc[0]
    name = safe_name(f"{kind}_{setup}")

    # 4.1 Use one final score per training run for the comparisons.
    summary = plot_performance(data, final, output)
    pd.DataFrame(summary).to_csv(output / "final_summary.csv", index=False)
    plot_relative_performance(final, output, name)

    # 4.2 Compare configurations, then split Rainbow runs to study false positives.
    plot_detection_rates(final, output / "detection_rates" / name)
    rainbow = final[final["experiment"] == "rainbow"]
    plot_false_positive_rates(rainbow, output / "rainbow_vs_rainbow_false_positive_rate.png")

    # 4.3 The full sample provides an empirical reference.
    plot_empirical_reporting(final, output / "empirical_reporting" / name)

    # 4.4 The simulation specifies the true population differences.
    plot_power_analysis(output)
    for d in EFFECT_SIZES:
        plot_simulated_reporting(output / "simulated_reporting", d)

    print(f"Done: {len(summary)} experiment/environment combinations")

if __name__ == "__main__":
    main()
