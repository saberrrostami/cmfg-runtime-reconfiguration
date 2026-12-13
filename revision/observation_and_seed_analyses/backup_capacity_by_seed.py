"""Recover the ten seed-level completion effects underlying the 80% backup-capacity result in S26."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    pairs = defaultdict(dict)
    with (args.frozen / "data/v20_stage1/TRANSFER_SENSITIVITY.csv").open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            level = row["stress_id"]
            if level in ("baseline", "capacity_80pct"):
                key = (int(row["seed"]), row["scale"], row["regime"], row["family"])
                if level in pairs[key]:
                    raise ValueError(f"Duplicate observation at {key}")
                pairs[key][level] = float(row["completion_fraction"])
    effects = defaultdict(list)
    for (seed, _, _, _), v in pairs.items():
        effects[seed].append(v["capacity_80pct"] - v["baseline"])
    if len(effects) != 10 or any(len(values) != 12 for values in effects.values()):
        raise ValueError("Expected ten master seeds, each with 12 paired differences")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["master_seed", "paired_rows", "completion_effect_percentage_points"])
        for seed, values in sorted(effects.items()):
            writer.writerow([seed, len(values), 100 * mean(values)])


if __name__ == "__main__":
    main()
