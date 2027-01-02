# Processed evaluation data

[Project overview](../README.md) · [Statistical analysis](../analysis/README.md)

The [mean_returns.csv](minatar/base/mean_returns.csv) file contains the evaluation results used in the report. Each row gives the mean episodic return of one agent at one evaluation checkpoint. The raw episode returns, model checkpoints, logs and generated figures are excluded from the repository.

## Data structure

Eight configurations were evaluated in five environments using 20 independent runs per configuration and environment. Each run was evaluated ten times. The resulting 8,000 rows therefore represent 800 independent training runs.

| Column | Description | Example |
| --- | --- | --- |
| `env_type` | Environment suite | `minatar` |
| `setup` | Network setup | `base` |
| `experiment` | [Algorithmic configuration](../configs/README.md#rainbow-and-its-ablations) | `dqn` |
| `environment` | Environment identifier with the slash replaced by an underscore | `MinAtar_Asterix-v0` |
| `seed` | Random seed identifying a run within the configuration and environment | `0` |
| `frame` | Number of agent steps completed during training | `1000000` |
| `mean_return` | Mean of the undiscounted episodic returns during evaluation | `20.32818603515625` |

For example, the first row gives the mean return of DQN on Asterix after one million training steps with seed 0. The remaining nine evaluations of that agent describe the same training run. Selecting `frame == 10000000` gives one final return per run.

## Missing evaluation

The final evaluation was missing for seed 2 on Freeway with Double DQN removed (`no_double`). The missing value was replaced by the mean of the other 19 runs at the same checkpoint, approximately 54.789474. The [replacement record](minatar/base/replaced_evaluations.txt) identifies the affected row.

This replacement leaves the group mean unchanged and reduces the sample variance. The analysis uses the value stored in the CSV.

## Processing new runs

Skip this step when reproducing the report from the supplied data. After training new agents, [process_data.py](../process_data.py) searches the specified directory recursively for `evaluation.npz` files. For example, the first Rainbow run on Asterix is stored under the following path.

```text
experiments/minatar/base/rainbow/MinAtar_Asterix-v0/seed_0/evaluation.npz
```

The script reads `frames` and `mean_returns` from each file and obtains the run identifiers from its directory path. From the repository root, write new results to a separate directory to preserve the supplied CSV.

```bash
conda activate atarenv
python process_data.py --root experiments/minatar/base --output-dir results/new_data
```

Inspect `results/new_data/replaced_evaluations.txt` before starting the analysis. The current script checks for a missing final checkpoint in an existing file. It does not detect absent files or gaps at earlier checkpoints. For a complete repetition of the study, verify that each configuration and environment has seeds 0–19 and that each run contains exactly one evaluation at every million steps from 1 to 10 million.

Once the full dataset is available, run the analysis on the new CSV.

```bash
python analysis/run_analysis.py --csv results/new_data/mean_returns.csv --output results/new_analysis
```
