"""Common data selection, statistical test and figure saving."""

import re
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import ttest_ind

from config import DPI, GAME_ORDER

def welch(x, y):
    """One-sided Welch p-values for a higher mean in x. Runs are on the last axis."""
    # When both groups are constant, the standard error is zero.
    # Return NaN for these comparisons so they cannot count as detections.
    constant = (np.ptp(x, axis=-1) == 0) & (np.ptp(y, axis=-1) == 0)
    p = ttest_ind(x, y, axis=-1, equal_var=False, alternative="greater").pvalue
    return np.where(constant, np.nan, p)

def final_scores(data, game, experiment):
    """The runner has already sorted the final rows by seed."""
    rows = data[(data["environment"] == game) & (data["experiment"] == experiment)]
    return rows["mean_return"].to_numpy(dtype=float)

def pretty_game(name):
    """Shorten MinAtar_Asterix-v0 to Asterix."""
    return name.replace("MinAtar_", "").replace("-v0", "").replace("-v1", "")

def sorted_games(games):
    return sorted(games, key=lambda game: GAME_ORDER.index(pretty_game(game)))

def safe_name(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")

def save_plot(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {path}")