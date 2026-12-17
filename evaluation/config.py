"""Plot settings and experiment names used throughout the analysis."""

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

# The order is fixed so the same ablations appear in the same place in every plot.
COMPARISONS = [
    ("no_double", "No Double", "ablation"),
    ("no_per", "No PER", "ablation"),
    ("no_dueling", "No Dueling", "ablation"),
    ("no_nstep", "No Multi-step", "ablation"),
    ("no_distrib", "No Distributional", "ablation"),
    ("no_noisy", "No Noisy", "ablation"),
    ("dqn", "DQN (overall)", "overall"),
]
GAME_ORDER = ["Asterix", "Breakout", "Freeway", "Seaquest", "SpaceInvaders"]
SEED_COUNTS = (3, 5, 10, 15, 20)
