import argparse
import csv
from pathlib import Path

import numpy as np


MEAN_COLUMNS = [
    "env_type", "setup", "experiment",
    "environment", "seed", "frame", "mean_return",
]

FINAL_COLUMNS = [
    "env_type", "setup", "experiment",
    "environment", "seed", "frame",
    "mean_final_return", "best_episode_return",
]


def extract_metadata(path):
    parts = path.parts
    try:
        i = len(parts) - 1 - parts[::-1].index("experiments")
    except ValueError as exc:
        raise ValueError(f"Path is not inside an experiments directory: {path}") from exc

    folders = parts[i + 1:i + 6]
    if len(folders) != 5:
        raise ValueError(f"Unexpected experiment directory structure: {path}")

    env_type, setup, experiment, environment, seed_folder = folders
    return {
        "env_type": env_type,
        "setup": setup,
        "experiment": experiment,
        "environment": environment,
        "seed": seed_folder.removeprefix("seed_"),
    }


def read_evaluations(path, target_frame):
    metadata = extract_metadata(path)

    # raw_returns may be stored as an object array, which requires pickle.
    # Only run this script on trusted local evaluation.npz files.
    with np.load(path, allow_pickle=True) as data:
        frames = data["frames"]
        means = data["mean_returns"]
        raw_returns = data["raw_returns"]

        if not (len(frames) == len(means) == len(raw_returns)):
            raise ValueError(f"Mismatched array lengths: {path}")

        mean_rows = [
            {**metadata, "frame": int(frame), "mean_return": float(mean)}
            for frame, mean in zip(frames, means)
        ]

        matches = np.flatnonzero(frames == target_frame)
        if len(matches) > 1:
            raise ValueError(f"Frame {target_frame} appears multiple times: {path}")

        final_row = None
        if len(matches) == 1:
            j = int(matches[0])
            episode_returns = np.asarray(raw_returns[j], dtype=float).ravel()
            if episode_returns.size == 0:
                raise ValueError(f"No evaluation episodes at frame {target_frame}: {path}")

            final_row = {
                **metadata,
                "frame": int(frames[j]),
                "mean_final_return": float(means[j]),
                "best_episode_return": float(np.max(episode_returns)),
            }

    return mean_rows, final_row


def main():
    parser = argparse.ArgumentParser(
        description="Export evaluation data to mean_returns.csv and final_returns.csv."
    )
    parser.add_argument(
        "--root", type=Path, default=Path("experiments/minatar/base")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Directory for both CSV files (default: --root)",
    )
    parser.add_argument("--frame", type=int, default=10_000_000)
    args = parser.parse_args()

    files = sorted(args.root.rglob("evaluation.npz"))
    if not files:
        raise SystemExit(f"No evaluation.npz files found under {args.root}")

    output_dir = args.output_dir or args.root
    output_dir.mkdir(parents=True, exist_ok=True)
    mean_path = output_dir / "mean_returns.csv"
    final_path = output_dir / "final_returns.csv"

    mean_count = 0
    final_count = 0

    with mean_path.open("w", newline="", encoding="utf-8") as mean_file, \
         final_path.open("w", newline="", encoding="utf-8") as final_file:
        mean_writer = csv.DictWriter(mean_file, fieldnames=MEAN_COLUMNS)
        final_writer = csv.DictWriter(final_file, fieldnames=FINAL_COLUMNS)
        mean_writer.writeheader()
        final_writer.writeheader()

        for path in files:
            mean_rows, final_row = read_evaluations(path, args.frame)
            mean_writer.writerows(mean_rows)
            mean_count += len(mean_rows)

            if final_row is not None:
                final_writer.writerow(final_row)
                final_count += 1
            else:
                print(f"Skipping final return for {path}: no frame {args.frame:,}")

    print(f"Exported {mean_count:,} rows to {mean_path}")
    print(f"Exported {final_count:,} rows to {final_path}")


if __name__ == "__main__":
    main()
