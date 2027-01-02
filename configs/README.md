# Experimental configurations

[Project overview](../README.md) · [HPC jobs](../jobs/README.md) · [Processing new runs](../processed_data/README.md#processing-new-runs)

Each experiment is defined by the environment type, network setup and algorithmic configuration. [config_utils.py](../config_utils.py) first loads the environment settings, then applies the setup and finally the ablation. If a parameter occurs more than once, the last value takes precedence.

The experiments in the report use [minatar_base.py](minatar_base.py) with the `base` setup in [setups.py](setups.py). The network consists of a single convolutional layer with 16 filters of size 3 × 3, stride 1 and zero padding. The output heads receive the flattened convolutional features directly. [atari_base.py](atari_base.py) contains separate settings for the Arcade Learning Environment (which was not used in this project).

## Rainbow and its ablations

The names in [ablations.py](ablations.py) are used both as command-line arguments and in the processed data. Each ablation changes one component of the full Rainbow configuration.

| Name | Change relative to Rainbow |
| --- | --- |
| `rainbow` | All six components are included |
| `no_double` | The target network both selects and evaluates the next action |
| `no_per` | Transitions are sampled uniformly from replay memory |
| `no_dueling` | A single output head replaces the value and advantage streams |
| `no_nstep` | One-step returns replace three-step returns |
| `no_distrib` | The network estimates scalar action values using the Huber loss |
| `no_noisy` | Exploration follows a decaying ε-greedy policy without parameter noise |
| `dqn` | All six components are removed |

## MinAtar training protocol

| Parameter | Value for Rainbow |
| --- | --- |
| Training budget | 10 million agent steps |
| Discount factor and return horizon | 0.99 and 3 steps |
| Replay capacity and initial size | 100,000 and 1,000 transitions |
| Batch size and update interval | 32 transitions every 4 agent steps |
| Target network update interval | 1,000 agent steps |
| Prioritized replay | α = 0.5 and β = 0.5, both fixed |
| Distributional support | 51 equally spaced atoms from −100 to 100 |
| Adam learning rate and ε | 0.00025 and 0.0003125 |
| Evaluation interval | 1 million agent steps |
| Evaluation length | At least 125,000 agent steps, completing the final episode |

During training, rewards are clipped to [−1, 1]. With noisy layers enabled, the probability of choosing a random action is 0.01. Without noisy layers, this probability decreases from 1 to 0.01 over 250,000 steps after replay initialization. During evaluation, parameter noise is disabled, ε is 0.001 and returns are calculated from the original rewards.

## TensorBoard logging

TensorBoard logging is disabled by default to reduce disk usage during
large-scale experiments. It can be enabled in
[minatar_base.py](minatar_base.py) by setting

```python
USE_SUMMARY_WRITER = True
```

When enabled, training and evaluation statistics are recorded separately
for each training run. These include episode returns, episode lengths,
exploration rates, evaluation returns and memory usage.

To visualize the recorded statistics, run the following command from
the repository root.

```bash
tensorboard --logdir experiments/
```

The TensorBoard dashboard can then be accessed at
[http://localhost:6006](http://localhost:6006).

## Running a configuration locally

From the repository root, the following commands train the one-step variant on all five MinAtar environments with seeds 0–19.

```bash
conda activate atarenv
python train.py --env-type minatar --setup base --ablation no_nstep --seeds 20 --max-procs 4
```

This starts 100 runs in total, with at most four running concurrently. To run a single environment, use [train_array.py](../train_array.py) with one configuration and its environment index. For example, the following command trains the same variant on Breakout with seed 0.

```bash
python train_array.py --env-type minatar --setup base --ablations no_nstep --index 2 --seeds 1 --seed-start 0 --seed-procs 1
```

To test a different network architecture, add a named entry to `SETUPS` in [setups.py](setups.py) and pass its name to `--setup`. Using a separate setup name keeps the output distinct from the original experiments.
