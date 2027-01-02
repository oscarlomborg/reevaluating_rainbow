# Analysis of the MinAtar experiments

[Project overview](../README.md) · [Processed data](../processed_data/README.md)

The analysis investigates how the individual components of Rainbow affect performance, how reliably performance differences can be detected with fewer runs, and what can be concluded from the number of environments in which a significant improvement is reported.

## Reproducing the figures

Run the following commands from the repository root after [installing the environment](../README.md#installation).

```bash
conda activate atarenv
python analysis/run_analysis.py --csv processed_data/minatar/base/mean_returns.csv --output results/base
```

Specify `--csv` when using the supplied data. By default [run_analysis.py](run_analysis.py) reads the processed evaluation data included in the repository and saves the generated figures and summary statistics in results/base/. Alternative input and output paths can be specified using `--csv` and `--output`.

## Performance across environments

Each training run contributes ten evaluations to the learning curves and one observation to the comparison of final returns. To keep the dependence between evaluations from the same run, the bootstrap procedure resamples entire runs. The 95% percentile intervals are based on 10,000 resamples.

The following files are written relative to `results/base/`.

| Output | Interpretation |
| --- | --- |
| `learning_all_environments.png` | Mean evaluation return at each checkpoint |
| `violin_all_environments.png` | Individual final returns, median, mean and confidence interval for the mean |
| `final_summary.csv` | Final mean, sample standard deviation, median and confidence limits for each of the 40 configuration–environment combinations |
| `normalized_comparison_bars/` | Mean final return as a percentage of Rainbow’s mean |
| `rainbow_effect_heatmaps/` | Relative difference from Rainbow and its confidence interval |

For example, a normalized return of 80% corresponds to a relative difference of −20%. The two quantities describe the same comparison. Both configurations are resampled independently when estimating the interval for the relative difference.

## Reliability of statistical comparisons

The one-sided Welch test examines whether Rainbow has a higher mean final return than the comparison method at a significance level of 5%.

| Script | Procedure | Output |
| --- | --- | --- |
| [false_positive_rates.py](false_positive_rates.py) | Compare two disjoint groups of Rainbow runs 5,000 times for each group size from 2 to 10. Apply Welch’s test and a one-sided bootstrap lower bound to the same groups. | `rainbow_vs_rainbow_false_positive_rate.png` |
| [detection_rates.py](detection_rates.py) | Draw 3, 5 or 10 runs per configuration without replacement and repeat each comparison 1,000 times. | `detection_rates/` |
| [power_analysis.py](power_analysis.py) | Simulate 10,000 comparisons per standardized effect size and group size using normal populations with unit variance. | `power_analysis.png` |

The empirical detection rates depend on the 20 available runs. In the power simulation, the difference between the population means is specified directly.

## Reporting improvements across environments

[empirical_reporting.py](empirical_reporting.py) counts how often Rainbow significantly outperforms a comparison method across the five environments. The count obtained using all 20 runs per group serves as the empirical reference. In [simulated_reporting.py](simulated_reporting.py), the true number of beneficial environments is known and ranges from zero to five. The standardized effect sizes are 0.5 and 1.5.

Both analyses compare reporting the first attempt with reporting the higher count from two attempts. The attempts share the same comparison sample. Selection takes place after counting improvements across all five environments. Each analysis uses 5,000 repetitions per comparison or true count for each sample size.

The folders `empirical_reporting/` and `simulated_reporting/` contain histograms, conditional probability matrices and conditional expectation curves. To interpret a reported improvement in two of five environments, for example, read the row labelled 2 in the corresponding matrix. The columns give the distribution of reference or true counts among attempts reported as 2. A grey row indicates that the reported count was never observed.

## Changing the analysis

[config.py](config.py) specifies the random seed, sample sizes, significance level and number of repetitions. The empirical reporting analysis requires two disjoint groups of Rainbow runs. With 20 runs, the largest possible group size is therefore 10. Use a separate `--output` directory when changing the settings.
