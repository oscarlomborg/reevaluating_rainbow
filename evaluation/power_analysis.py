import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind

def plot_power_analysis(output, seed=42):
    # Simulation settings
    sample_sizes = [3, 5, 10, 20]
    effect_sizes = np.linspace(0, 3, 61)
    repetitions = 10000
    alpha = 0.05
    rng = np.random.default_rng(seed)

    fig, ax = plt.subplots(figsize=(8, 5))

    for n in sample_sizes:
        power = np.zeros(len(effect_sizes))

        for i, d in enumerate(effect_sizes):
            # Each row represents one independent experiment.
            rainbow = rng.normal(d, 1, size=(repetitions, n))
            ablation = rng.normal(0, 1, size=(repetitions, n))

            # One-sided Welch's t-test for each experiment.
            _, p_values = ttest_ind(
                rainbow, ablation, axis=1,
                equal_var=False, alternative='greater'
            )

            power[i] = np.mean(p_values < alpha)

        ax.plot(effect_sizes, power, label=f'n = {n}')

    ax.axhline(0.8, color='gray', linestyle='--', label='80% power')
    ax.axhline(alpha, color='gray', linestyle=':', label='Nominal significance level')
    ax.set_xlabel('Standardized effect size (d)')
    ax.set_ylabel('Probability of rejecting the null hypothesis')
    ax.set_title('Statistical power as a function of effect size')
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 1.02)
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / 'power_analysis.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
