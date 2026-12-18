"""Small helpers for reading results, naming files, and saving figures."""

import csv
import hashlib
import re
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")  # Save figures even when running without a screen.
import matplotlib.pyplot as plt
import numpy as np

from config import COLORS, GAME_ORDER, LABELS

def read_csv(path, env_type=None, setups=None):
    """Organize results as data[model][seed][frame] = mean return."""
    data = defaultdict(lambda: defaultdict(dict))
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        column = "mean_return" if "mean_return" in reader.fieldnames else "mean_final_return"
        for row in reader:
            kind, setup = row["env_type"].strip(), row["setup"].strip()
            if env_type and kind != env_type:
                continue
            if setups and setup not in setups:
                continue

            model = (kind, setup, row["experiment"].strip(), row["environment"].strip())
            data[model][int(row["seed"])][int(row["frame"])] = float(row[column])
    return data

def group_by_environment(data):
    groups = defaultdict(dict)
    for key, seeds in data.items():
        groups[(key[0], key[3])][key] = seeds
    return dict(sorted(groups.items()))

def group_by_setup(data):
    groups = defaultdict(dict)
    for (kind, setup, exp, game), seeds in data.items():
        groups[(kind, setup)][(exp, game)] = seeds
    return dict(sorted(groups.items()))

def group_by_game_and_setup(data):
    groups = defaultdict(dict)
    for (kind, setup, exp, game), seeds in data.items():
        groups[(kind, setup, game)][exp] = seeds
    return dict(sorted(groups.items()))

def final_common_frame(models):
    """Use the latest evaluation frame shared by all runs and models."""
    frames = [set(values) for seeds in models.values() for values in seeds.values()]
    shared = set.intersection(*frames) if frames else set()
    return max(shared) if shared else None

def final_scores(seeds, frame):
    return np.array([scores[frame] for _, scores in sorted(seeds.items())], dtype=float)

def pretty_game(name):
    return name.replace("MinAtar_", "").replace("-v0", "").replace("-v1", "")

def sorted_games(games):
    return sorted(games, key=lambda game: (
        GAME_ORDER.index(pretty_game(game)) if pretty_game(game) in GAME_ORDER else len(GAME_ORDER),
        pretty_game(game),
    ))

def safe_name(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")

def experiment_label(key, duplicated_names):
    _, setup, exp, _ = key
    name = LABELS.get(exp, exp.replace("_", " ").title())
    return f"{name} ({setup})" if exp in duplicated_names else name

def palette_for(keys):
    palette = plt.get_cmap("tab20")
    unknown = sorted({key[2] for key in keys if key[2] not in COLORS})
    extra_colors = {name: palette(i % 20) for i, name in enumerate(unknown)}
    return {key: COLORS.get(key[2], extra_colors.get(key[2])) for key in keys}

def keyed_rng(seed, key):
    """Give each plot a repeatable random generator, independent of plot order."""
    digest = hashlib.blake2b(repr(key).encode("utf-8"), digest_size=8).digest()
    number = (int.from_bytes(digest, "little") + seed) % (2**64)
    return np.random.default_rng(number)

def save_plot(fig, path, dpi):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[saved] {path}")
