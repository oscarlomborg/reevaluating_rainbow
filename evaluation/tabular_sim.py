"""Controlled simulation of non-selective and selective reporting.

The true number of beneficial environments is known (0, ..., 5).
Only PNG figures are saved. No RL training is required.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import ttest_ind
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


# Settings
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--sample-sizes', nargs='+', type=int, default=[3, 5, 10])
parser.add_argument('--effect-size', type=float, default=0.8)
parser.add_argument('--repetitions', type=int, default=5000)
parser.add_argument('--alpha', type=float, default=0.05)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--out', default='tabular_sim')
args = parser.parse_args()

G = 5
B = args.repetitions
alpha = args.alpha
d = args.effect_size
sizes = sorted(set(args.sample_sizes))

rng = np.random.default_rng(args.seed)
out = Path(f'{args.out}/d{d}')
out.mkdir(parents=True, exist_ok=True)

source = 'Normal populations'
subtitle = f'{source} | d = {d:g} | alpha = {alpha:g}'

# Choose the population distribution.
def sample(n):
    """Independent draws: repetition x environment x seed."""
    return rng.normal(size=(B, G, n))


def welch(x, y):
    """One-sided Welch test: Rainbow > ablation, along the last axis."""
    return  ttest_ind(x, y, equal_var=False, alternative='greater', axis=-1).pvalue


def save(fig, filename):
    fig.tight_layout()
    fig.savefig(out / filename, dpi=220, bbox_inches='tight')
    plt.close(fig)


# Simulate all true success counts for each sample size.
x = np.arange(G + 1)
names = ['Non-selective', 'Selective (best of two)']
colors = ['tab:blue', 'tab:orange']
expectations = np.full((len(sizes), 2, G + 1), np.nan)

for s, n in enumerate(sizes):
    # Dimensions: protocol x true count x repetition x environment.
    decisions = np.zeros((2, G + 1, B, G), dtype=bool)
    truth = np.zeros((G + 1, B, G), dtype=bool)

    for j in x:
        for b in range(B):
            # Randomly select j beneficial environments
            beneficial = rng.choice(G, size=j, replace=False)
            truth[j, b, beneficial] = True

        # Assign effect size d to beneficial environments
        shift = d * truth[j, :, :, None]

        # Generate samples and determine significant improvements
        baseline = sample(n)
        first = welch(sample(n) + shift, baseline) < alpha
        second = welch(sample(n) + shift, baseline) < alpha

        # Select the attempt with more significant improvements
        selected = first.copy()
        better = second.sum(axis=1) > first.sum(axis=1)
        selected[better] = second[better]

        # Store boolean decisions
        decisions[0, j] = first
        decisions[1, j] = selected


    reported = decisions.sum(axis=-1)

    counts = np.zeros((2, G + 1, G + 1), dtype=int)
    probs = np.full(counts.shape, np.nan)

    for p in range(2):
        for k in x:
            for j in x:

                # Reported counts for methods with true count j
                sample_counts = reported[p, j]

                # Count how often k successes were reported
                counts[p, k, j] = np.sum(sample_counts == k)

            # Total number of observations reporting k successes
            total = counts[p, k].sum()

            if total > 0:

                # Conditional probability distribution
                probs[p, k] = counts[p, k] / total

                # Expected true success count
                expectations[s, p, k] = np.sum(x * probs[p, k])
    

    #  Conditional histograms.
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharey=True)
    for k, ax in enumerate(axes.flat):
        for p in range(2):
            ax.bar(x + (p - 0.5) * 0.36, probs[p, k],
                   width=0.36, color=colors[p], label=names[p])
        ax.axvline(k, color='gray', linestyle='--')
        ax.set_title(f'Reported {k}/5\nN = {counts[0,k].sum():,} / {counts[1,k].sum():,}')
        ax.set_xticks(x)
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis='y', alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    fig.supxlabel('True success count')
    fig.supylabel('Conditional frequency')
    fig.suptitle(f'Controlled histograms | {n} seeds\n{subtitle}')
    save(fig, f'histograms_n{n}.png')

    # Conditional probability matrices (rows sum to one).
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for p, ax in enumerate(axes):
        ax.imshow(probs[p], cmap='Blues', vmin=0, vmax=1)
        for k in x:
            for j in x:
                value = probs[p, k, j]
                ax.text(j, k, f'{value:.0%}' if np.isfinite(value) else '-',
                        ha='center', va='center',
                        color='white' if value > 0.55 else 'black')
            ax.add_patch(plt.Rectangle((k-0.5, k-0.5), 1, 1, fill=False,
                                       edgecolor='tab:orange'))
        ax.set_title(names[p])
        ax.set_xticks(x)
        ax.set_yticks(x, [f'{k} (N={counts[p,k].sum():,})' for k in x])
        ax.set_xlabel('True count')
        ax.set_ylabel('Reported count')
    fig.suptitle(f'P(true count | reported count) | {n} seeds\n{subtitle}')
    save(fig, f'conditional_matrices_n{n}.png')
    print(f'{n} seeds: {B * (G + 1):,} simulated rows per protocol')
    print('Reported counts (non-selective / selective):', counts.sum(axis=2))


# 6. Conditional expectation curves.
fig, axes = plt.subplots(1, len(sizes), figsize=(5 * len(sizes), 5), squeeze=False)
for s, ax in enumerate(axes.flat):
    ax.plot(x, x, '--', color='gray', label='Perfect agreement')
    for p in range(2):
        ax.plot(x, expectations[s, p], 'o-', color=colors[p], label=names[p])
    ax.set_title(f'{sizes[s]} seeds')
    ax.set_xlabel('Reported success count')
    ax.set_xticks(x)
    ax.set_yticks(x)
    ax.set_xlim(-0.15, 5.15)
    ax.set_ylim(-0.15, 5.15)
    ax.set_aspect('equal')
    ax.grid(alpha=0.2)
axes[0, 0].set_ylabel('Expected true success count')
axes[0, 0].legend(fontsize=8)
fig.suptitle(f'Calibration of reported success counts\n{subtitle}')
save(fig, 'conditional_expectation_curves.png')
