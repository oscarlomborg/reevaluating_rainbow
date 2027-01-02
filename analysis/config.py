"""Settings for one MinAtar setup. Run the analysis from run_analysis.py."""

# Input and output paths can also be supplied with --csv and --output.
CSV_PATH = "processed_data/minatar/base/mean_returns.csv"
OUTPUT_DIR = "results/base"

RANDOM_SEED = 16

# A run contributes one mean return per checkpoint.
REFERENCE_SEEDS = 20
GAME_ORDER = ["Asterix", "Breakout", "Freeway", "Seaquest", "SpaceInvaders"]
COMPARISONS = ["no_double", "no_per", "no_dueling", "no_nstep",
               "no_distrib", "no_noisy", "dqn"]
EXPERIMENTS = ["rainbow"] + COMPARISONS

# The one-sided tests and confidence level for performance intervals.
ALPHA = 0.05
CI_LEVEL = 0.95
BOOTSTRAP_RESAMPLES = 10_000

# Use the same sample sizes for detection and both reporting studies.
# Best-of-two reporting needs at least 2*n Rainbow runs.
SAMPLE_SIZES = [3, 5, 10]
DETECTION_REPEATS = 1_000
FALSE_POSITIVE_REPEATS = 5_000
FALSE_POSITIVE_RESAMPLES = 2_000

# Empirical repetitions per comparison and simulated repetitions per true count.
REPORTING_REPEATS = 5_000
EFFECT_SIZES = [0.5, 1.5]

# Power curve from zero to POWER_MAX_D, including both endpoints.
POWER_SAMPLE_SIZES = [3, 5, 10, 20]
POWER_REPEATS = 10_000
POWER_MAX_D = 3
POWER_POINTS = 61
TARGET_POWER = 0.80

# Use consistent colors and labels across figures.
REPORT_LABELS = ["Non-selective", "Selective (best of two)"]
REPORT_COLORS = ["tab:blue", "tab:orange"]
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
    "no_per": "No PER", "no_distrib": "No Distributional",
}

MARKERS = ["o", "X", "s", "P", "D", "d", "^", "x", "v", "h"]

# Font sizes used across all figures
FONT_SIZE = 13
TITLE_SIZE = 16
LABEL_SIZE = 14
TICK_SIZE = 12
LEGEND_SIZE = 11
ANNOTATION_SIZE = 11

DPI = 600
