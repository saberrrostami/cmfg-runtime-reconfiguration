"""Verify the factorial episodes and calculate paired seed-block intervals."""
import argparse
import csv
from itertools import product
from pathlib import Path
import math
import numpy as np
from run_factorial import OUTCOMES

REGIMES = ("demand_shock", "compound")
POLICIES = ("online_assignment", "failure_recomposition")
SETTINGS = ("100_standard", "100_zero", "125_standard", "125_zero")
ENDPOINTS = ("completion_fraction", "horizon_censored_all_order_tardiness",
             "on_time_fulfillment_fraction", "cost_per_completed_work_unit")
BOOTSTRAP_SEED = 31675
DRAWS = 20000


def key(row):
    return row["regime"], row["family"], int(row["seed"]), row["capability"]


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def verify(rows, frozen):
    archive = {key(r): r for r in read_rows(frozen / "data/v20_stage1/CORE_MATCHED.csv")
               if r["scale"] == "small" and r["regime"] in REGIMES and r["capability"] in POLICIES}
    seeds = sorted({k[2] for k in archive})
    families = sorted({k[1] for k in archive})
    if len(seeds) != 30 or len(families) != 3 or len(archive) != 360:
        raise ValueError("Unexpected archived design")
    grid = {}
    for r in rows:
        k = key(r)
        cap = float(r["capacity_multiplier"])
        work = r["work_setting"]
        idx = (*k, cap, work)
        if k not in archive or idx in grid or cap not in (1, 1.25) or work not in ("standard", "zero"):
            raise ValueError(f"Unexpected or duplicate cell {idx}")
        grid[idx] = r
        for outcome in OUTCOMES:
            value = float(r[outcome])
            if not math.isfinite(value):
                raise ValueError((idx, outcome))
            if cap == 1 and work == "standard":
                if not math.isclose(value, float(archive[k][outcome]), rel_tol=1e-12, abs_tol=1e-12):
                    raise ValueError(("Archived control mismatch", idx, outcome))
        if int(r["arrived_orders"]) != int(archive[k]["arrived_orders"]):
            raise ValueError(("Arrival count mismatch", idx))
        if work == "zero" and float(r["repeated_work_added"]) != 0:
            raise ValueError(("Repeated work recorded under zero setting", idx))
    if len(grid) != 1440:
        raise ValueError("Incomplete factorial design")
    control_differences = []
    for regime, family, seed, cap in product(REGIMES, families, seeds, (1., 1.25)):
        a, b = [grid[(regime, family, seed, POLICIES[0], cap, work)] for work in ("standard", "zero")]
        if int(a["provider_switches"]) != 0 or int(b["provider_switches"]) != 0:
            raise ValueError(("Unexpected Online switch", regime, family, seed, cap))
        for field in OUTCOMES:
            if float(a[field]) != float(b[field]):
                control_differences.append(dict(regime=regime, family=family, seed=seed, capacity_multiplier=cap,
                                                metric=field, standard=a[field], zero=b[field]))
    print(f"Verified 1,440 cells and 360 archived baseline controls. Online control metric differences: {len(control_differences)}")
    return grid, seeds, families, control_differences


def analyze(grid, seeds, families):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(0, len(seeds), size=(DRAWS, len(seeds)))
    result = []
    for condition, conditions in [("pooled", REGIMES), *((r, (r,)) for r in REGIMES)]:
        for endpoint in ENDPOINTS:
            samples = {}
            for label, (cap, work) in zip(SETTINGS, product((1., 1.25), ("standard", "zero"))):
                points = []
                for seed in seeds:
                    diffs = []
                    for r, f in product(conditions, families):
                        a, b = [grid[(r, f, seed, pol, cap, work)] for pol in POLICIES]
                        diffs.append(float(b[endpoint]) - float(a[endpoint]))
                    points.append(np.mean(diffs))
                samples[label] = np.asarray(points, dtype=float)
            samples["capacity_at_standard"] = samples["125_standard"] - samples["100_standard"]
            samples["capacity_at_zero"] = samples["125_zero"] - samples["100_zero"]
            samples["remove_work_at_100"] = samples["100_zero"] - samples["100_standard"]
            samples["remove_work_at_125"] = samples["125_zero"] - samples["125_standard"]
            samples["interaction"] = samples["remove_work_at_125"] - samples["remove_work_at_100"]
            for contrast, values in samples.items():
                lo, hi = np.quantile(values[draws].mean(axis=1), [.025, .975])
                result.append(dict(condition=condition, endpoint=endpoint, contrast=contrast, n_seeds=len(seeds),
                                   mean=values.mean(), ci_low=lo, ci_high=hi))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", required=True, type=Path)
    parser.add_argument("--episodes", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    grid, seeds, families, controls = verify(read_rows(args.episodes), args.frozen)
    rows = analyze(grid, seeds, families)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (args.output.parent / "online_control_differences.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["regime", "family", "seed", "capacity_multiplier", "metric",
                                                  "standard", "zero"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(controls)


if __name__ == "__main__":
    main()
