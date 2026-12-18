import argparse
from pathlib import Path

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--root", type=Path, default=Path("experiments/minatar/base"))
parser.add_argument("--output-dir", type=Path, default=Path("processed_data/minatar/base"))
parser.add_argument("--num_steps", type=int, default=10_000_000)
parser.add_argument("--eval_every", type=int, default=1_000_000)
args = parser.parse_args()

   # Recursively find and sort all evaluation.npz files in "--root"
files = sorted(args.root.rglob("evaluation.npz"))
if not files:
    raise SystemExit("No evaluation.npz files found")

# Extract evaluation data
rows = []

for path in files:
    env_type, setup, experiment, environment, seed = path.parts[-6:-1]
    seed = seed.removeprefix("seed_")

    with np.load(path, allow_pickle=True) as data:
        frames = data["frames"]
        means = data["mean_returns"]

    expected_frames = np.arange(args.num_steps, args.num_steps+1, args.eval_every)

    # Add missing evaluations with NaN as the mean return
    for frame in expected_frames:
        if frame not in frames:
            print(f"Missing evaluation for {path}: no frame {frame:,}")

            rows.append([
                env_type, setup, experiment, environment,
                seed, int(frame), np.nan
            ])

    for frame, mean in zip(frames, means):
        rows.append([
            env_type, setup, experiment, environment,
            seed, int(frame), float(mean)
        ])

# Create a DataFrame
df = pd.DataFrame(rows, columns=[
    "env_type", "setup", "experiment",
    "environment", "seed", "frame", "mean_return"
])

# Calculate the mean across seeds at each evaluation step
group_means = df.groupby([
    "env_type", "setup", "experiment", "environment", "frame"
])["mean_return"].transform("mean")

# df["mean_return"].isna() checks is the return is missing (NaN).
# group_means.notna() checks is a corresponding group mean is available.
replaced = df["mean_return"].isna() & group_means.notna()

# Replace missing returns with the corresponding group mean
df["mean_return"] = df["mean_return"].fillna(group_means)

# Save evaluation data to CSV
args.output_dir.mkdir(parents=True, exist_ok=True)
output_path = args.output_dir / "mean_returns.csv"
df.to_csv(output_path, index=False)

print(f"Exported {len(df)} evaluations to {output_path}")

# Print and save information about replaced evaluations
replaced_rows =df[replaced]
note = (
    f"{len(replaced_rows)} missing evaluations were replaced by "
    "the mean return across the other seeds.\n\n"
    + replaced_rows.to_string(index=True)
)

print(note)

with open(args.output_dir / "replaced_evaluations.txt", "w") as file:
    file.write(note)