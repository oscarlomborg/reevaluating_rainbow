"""Empirical reporting analysis using the shared final checkpoint."""

import numpy as np
from scipy.stats import ttest_ind
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from config import COMPARISONS, GAME_ORDER
from utils import final_scores, pretty_game, sorted_games


def welch(x, y):
    """One-sided Welch test: Rainbow > comparison, along the last axis."""
    return  ttest_ind(x, y, equal_var=False, alternative='greater', axis=-1).pvalue


def save(fig, filename, out):
    fig.tight_layout()
    fig.savefig(out / filename, dpi=220, bbox_inches='tight')
    plt.close(fig)


def plot_tabular_data(models, frames, kind, out, seed=42, repetitions=5000,
                      sizes=(3, 5, 10), alpha=0.05, reference_seeds=20):
    B = repetitions
    N = reference_seeds
    rainbow = "rainbow"
    comparisons = [name for name, _, _ in COMPARISONS]
    labels = [label for _, label, _ in COMPARISONS]
    games = sorted_games({game for _, game in models})
    M, G = len(comparisons), len(games)
    if [pretty_game(game) for game in games] != GAME_ORDER:
        raise ValueError("Expected the five MinAtar environments.")
    if any(n < 2 or 2*n > N for n in sizes):
        raise ValueError("Best-of-two reporting needs two disjoint groups of n runs.")

    scores = {}
    for g in games:
        frame = frames[kind, g]
        for m in [rainbow] + comparisons:
            runs = models.get((m, g), {})
            if len(runs) != N or frame is None:
                raise ValueError(f"{g}/{m}: expected {N} runs at a shared checkpoint.")
            scores[m, g] = final_scores(runs, frame)

    out.mkdir(parents=True, exist_ok=True)

    # Reference table: one-sided Welch using all seeds.
    reference_p = np.zeros((M, G))
    for i, m in enumerate(comparisons):
        for j, g in enumerate(games):
            reference_p[i, j] = welch(scores[rainbow, g], scores[m, g])
    reference = reference_p < alpha
    reference_count = reference.sum(axis=1)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(reference, cmap=matplotlib.colors.ListedColormap(['#eeeeee', '#abd5bf']), vmin=0, vmax=1, aspect='auto')
    for i in range(M):
        for j in range(G):
            ax.text(j, i, f'{reference_p[i, j]:.3g}', ha='center', va='center')
    ax.set_xticks(range(G), [g.split('/')[-1].split('-v')[0] for g in games], rotation=25, ha='right')
    ax.set_yticks(range(M), [f'{m} ({a}/{G})' for m, a in zip(labels, reference_count)])
    ax.axhline(M - 1.5, color="black", linewidth=1)
    ax.set_title(f'Reference: {N} seeds | one-sided Welch (alpha = {alpha:g})')
    save(fig, 'reference_pvalues.png', out)

    # Simulate both reporting protocols for each sample size.
    colors = ['tab:blue', 'tab:orange']
    names = ['Non-selective', 'Selective (best of two)']
    x = np.arange(G+1) # Count bins
    expectations = np.full((len(sizes), 2, G+1), np.nan)

    for s, n in enumerate(sizes):
        rng = np.random.default_rng(np.random.SeedSequence([seed, n]))
        # Dimensions: repetition, comparison, environment.
        first = np.zeros((B, M, G))
        second = np.zeros((B, M, G))

        for j, g in enumerate(games):
            indices = np.array([rng.permutation(N) for _ in range(B)])

            r1 = scores[rainbow, g][indices[:, :n]]
            r2 = scores[rainbow, g][indices[:, n:2*n]]

            for i, m in enumerate(comparisons):
                indices_a = np.array([rng.permutation(N)[:n] for _ in range(B)])
                a = scores[m, g][indices_a]

                first[:, i, j] = welch(r1, a) < alpha
                second[:, i, j] = welch(r2, a) < alpha

        # Select the entire better row for each comparison. Ties keep attempt 1
        choose_second = second.sum(axis=2) > first.sum(axis=2)
        selected = first.copy()
        selected[choose_second] = second[choose_second]

        # Count reference scores conditional on the reported score.
        counts = np.zeros((2, G+1, G+1))
        probs = np.full((2, G+1, G+1), np.nan)
        for p, table in enumerate([first, selected]):
            reported = table.sum(axis=2)
            
            for k in x:
                for j in x:
                    matches = (reported == k) & (reference_count == j)
                    counts[p, k, j] = matches.sum() # count(A*=j, A=k)
                total = counts[p, k].sum() # count(A=k)
                if total > 0:
                    probs[p, k] = counts[p, k] / total # Estimate of P(A*=j|A=k) = (count(A*=j, A=k))/count(A=k)
                    expectations[s, p, k] = np.sum(x * probs[p, k])

        # Conditional histograms.
        fig, axes = plt.subplots(int(np.ceil((G+1)/3)), 3, figsize=(12, 7), squeeze=False, sharey=True)
        for k, ax in enumerate(axes.flat):
            for p in range(2):
                ax.bar(x + (p-.5)*.36, probs[p, k], width=.36, color=colors[p], label=names[p])
            ax.axvline(k, color='gray', linestyle='--')
            ax.set_title(f'Reported {k}/{G}\nN = {counts[0,k].sum():,} / {counts[1,k].sum():,}')
            ax.set_xticks(x)
            ax.set_ylim(0, 1.05)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(axis='y', alpha=.2)
        axes.flat[0].legend(fontsize=8)
        fig.supxlabel('Reference success count (A*)')
        fig.supylabel(rf'Conditional frequency $\hat{{P}}(A^* \mid A)$')
        fig.suptitle(f'Conditional histograms | {n} seeds (N: non-selective / selective)')
        save(fig, f'histograms_n{n}.png', out)

        # Conditional probability matrices (undefined rows are gray).
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        cmap = plt.get_cmap('Blues').copy()
        cmap.set_bad('#eeeeee')
        for p, ax in enumerate(axes):
            ax.imshow(probs[p], cmap=cmap, vmin=0, vmax=1)
            for k in x:
                for j in x:
                    value = probs[p, k, j]
                    label = f'{value:.0%}' if np.isfinite(value) else '-'
                    ax.text(j, k, label, ha='center', va='center', color='white' if value > .55 else 'black')
                ax.add_patch(plt.Rectangle((k-.5, k-.5), 1, 1, fill=False, edgecolor='tab:orange'))
            ax.set_title(names[p])
            ax.set_xticks(x)
            ax.set_yticks(x, [f'{k} (N={counts[p,k].sum():,})' for k in x])
            ax.set_xlabel('Reference count (A*)')
            ax.set_ylabel('Reported count (A)')
        fig.suptitle(rf'$\hat{{P}}(A^* \mid A)$ | {n} seeds')
        save(fig, f'conditional_matrices_n{n}.png', out)
        print(f'Completed {B:,} simulations with {n} seeds.')

    # Expected reference count conditional on reported count.
    fig, axes = plt.subplots(1, len(sizes), figsize=(5*len(sizes), 5), squeeze=False)
    for s, ax in enumerate(axes.flat):
        ax.plot(x, x, '--', color='gray', label='Perfect agreement')
        for p in range(2):
            ax.plot(x, expectations[s, p], 'o-', color=colors[p], label=names[p])
        ax.set_title(f'{sizes[s]} seeds')
        ax.set_xlabel('Reported success count')
        ax.set_xticks(x)
        ax.set_yticks(x)
        ax.set_xlim(-.15, G+.15)
        ax.set_ylim(-.15, G+.15)
        ax.set_aspect('equal')
        ax.grid(alpha=.2)
    axes[0, 0].set_ylabel(r'Expected reference success count $E[A* \mid A]$')
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('Calibration of reported success counts')
    save(fig, 'conditional_expectation_curves.png', out)
