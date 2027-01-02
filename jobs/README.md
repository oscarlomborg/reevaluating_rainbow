# Running experiments on DTU HPC

[Project overview](../README.md) · [Experimental configurations](../configs/README.md) · [Processing new runs](../processed_data/README.md#processing-new-runs)

The MinAtar experiments were distributed across the DTU HPC cluster using LSF job arrays. Each array task corresponds to one configuration and one environment. The individual training runs within a task differ only in their random seeds.

The eight configurations and five environments give 40 array tasks per batch. With ten seeds per task, each batch contains 400 training runs. Two batches cover the 800 runs in the report, which required approximately 18,184 CPU hours in total.

## Array indices

[train_array.py](../train_array.py) reads the one-based index from `LSB_JOBINDEX`. The environment varies first, followed by the configuration. The table applies to the order in [base.sh](base.sh).

| Configuration | Asterix | Breakout | Freeway | Seaquest | Space Invaders |
| --- | ---: | ---: | ---: | ---: | ---: |
| `rainbow` | 1 | 2 | 3 | 4 | 5 |
| `dqn` | 6 | 7 | 8 | 9 | 10 |
| `no_double` | 11 | 12 | 13 | 14 | 15 |
| `no_nstep` | 16 | 17 | 18 | 19 | 20 |
| `no_per` | 21 | 22 | 23 | 24 | 25 |
| `no_dueling` | 26 | 27 | 28 | 29 | 30 |
| `no_distrib` | 31 | 32 | 33 | 34 | 35 |
| `no_noisy` | 36 | 37 | 38 | 39 | 40 |

For example, task 13 trains Rainbow without Double DQN on Freeway. Changing the order or number of configurations passed to `--ablations` changes the index mapping.

## Preparing the job

Create the Linux [training environment](../README.md#installation) before submitting the experiments. In [base.sh](base.sh), adjust the path to `conda_init.sh` to match your account and check the queue and processor requirements. The script activates `atarenv`.

The supplied script requests ten cores on one host, a wall time of 60 hours and `rusage[mem=6GB]`. The suffix `%10` limits the array to ten concurrent tasks. Each task runs up to ten seed workers, each using one numerical thread. The limit applies separately to each submitted array.

## Submitting the two batches

The argument `--seeds` specifies the total number of independent
training runs per array task, while `--seed-start` specifies the
first seed. The argument `--seed-procs` determines how many of
these runs are executed in parallel and should generally match
the number of CPU cores requested per task.

**The supplied script runs seeds 10–19.** To reproduce the complete study, submit one batch for each row below. Use the same environment and configuration order for both batches.

| Batch | `--seed-start` | `--seeds` | `--seed-procs` | Seeds |
| --- | ---: | ---: | ---: | --- |
| First | 0 | 10 | 10 | 0–9 |
| Second | 10 | 10 | 10 | 10–19 |

From the repository root, create the log directory and submit the first batch. The substitution changes the seed range for this submission only. Check that the supplied script still contains `--seed-start 10` before using it.

```bash
mkdir -p logs/minatar
sed 's/--seed-start 10/--seed-start 0/' jobs/base.sh | bsub
```

Once the first batch has finished, submit the unchanged script for the second batch.

```bash
bsub < jobs/base.sh
```

Use `bjobs` to inspect the job status. Standard output and errors are written to `logs/minatar/` with the job ID and array index in the filename. A repeated submission with the same seeds can overwrite earlier runs.
