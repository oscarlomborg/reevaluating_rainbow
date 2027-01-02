# Re-Evaluating Rainbow

*A Modern Protocol for Deep RL on Atari Games Under Compute Constraints*

Bachelor project by Oscar Skaastrup Lomborg Petersen, DTU Compute, Technical University of Denmark.

Performance can vary considerably between independent training runs of the same deep reinforcement learning algorithm. When only a few runs are available, it can therefore be difficult to determine how much an individual component contributes to the performance of the algorithm.

This project investigates the problem using Rainbow as a case study. Rainbow, DQN and six variants of Rainbow, each with one component removed, were trained on five MinAtar environments. For each configuration and environment, 20 independent runs were carried out for 10 million agent steps each. This gives a total of 800 training runs.

The repository contains the PyTorch implementation and the [processed evaluation data](processed_data/minatar/base/mean_returns.csv). The figures and statistical analyses can be reproduced without training the agents again.

## Installation

The same Conda environment, `atarenv`, is used for training and analysis. Run the commands from the root of the repository. Create the environment once using the file for your operating system.

**Linux and DTU HPC**

```bash
conda env create -f conda_envs/atarenv-linux.yml
```

**Windows**

```powershell
conda env create -f conda_envs/atarenv.yml
```

## Reproducing the results

```bash
conda activate atarenv
python analysis/run_analysis.py --csv processed_data/minatar/base/mean_returns.csv --output results/base
```

The figures and summary statistics are saved in `results/base/`. The learning curves in `learning_all_environments.png` show how performance changes during training. The violin plots in `violin_all_environments.png` show how much the final return varies between runs.

## Running an experiment

The following example trains Rainbow on Asterix with seed 0. It uses the full budget of 10 million agent steps. Before starting a run, see the [note on saving evaluations](configs/README.md#saving-evaluations).

```bash
conda activate atarenv
python train_array.py --env-type minatar --setup base --ablations rainbow --index 1 --seeds 1 --seed-start 0 --seed-procs 1
```

The output is saved in `experiments/minatar/base/rainbow/MinAtar_Asterix-v0/seed_0/`. Repeating the command starts a new run and can overwrite the previous output.

## Repository structure

| Documentation | Contents |
| --- | --- |
| [Analysis](analysis/README.md) | Reproducing the figures and interpreting the statistical comparisons |
| [Experimental configurations](configs/README.md) | Rainbow components, hyperparameters and local training |
| [HPC jobs](jobs/README.md) | Running the 800 experiments on the DTU cluster |
| [Processed data](processed_data/README.md) | Evaluation records, missing observations and processing new runs |

The training loop is implemented in [training.py](training.py). It uses [environments.py](environments.py) for interaction with the environments and policy evaluation, [replay.py](replay.py) for experience replay and multi-step returns, and [agent.py](agent.py) for action selection and learning. The network architectures are defined in [networks.py](networks.py).
