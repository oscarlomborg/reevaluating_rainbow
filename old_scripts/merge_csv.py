
import csv
from pathlib import Path

ROOT = Path("experiments/minatar")
OUTPUT = Path("combined_mean_returns.csv")

COLUMNS = [
    "env_type", "setup", "experiment",
    "environment", "seed", "frame", "mean_return"
]

files = sorted(ROOT.rglob("mean_returns.csv"))

if not files:
    raise FileNotFoundError("No mean_returns.csv files found")

count = 0

with OUTPUT.open("w", newline="", encoding="utf-8") as out:
    writer = csv.DictWriter(out, fieldnames=COLUMNS)
    writer.writeheader()

    for path in files:
        print(f"Reading: {path}")

        with path.open("r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)

            if reader.fieldnames != COLUMNS:
                raise ValueError(f"Unexpected columns in {path}")

            for row in reader:
                writer.writerow(row)
                count += 1

print(f"\nMerged {len(files)} files")
print(f"Exported {count:,} rows to {OUTPUT}")
