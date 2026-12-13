"""Verify the receiving-capacity and decision replays and calculate paired seed-block intervals."""
import argparse
import csv
from itertools import product
import math
from pathlib import Path

import numpy as np
from run_destination import METRICS, CLASSES, KEYS

POLICIES = ("online_assignment", "failure_recomposition")
SCENARIOS = ("demand_shock", "compound")
ENDPOINTS = ("completion_fraction", "horizon_censored_all_order_tardiness",
             "on_time_fulfillment_fraction", "cost_per_completed_work_unit")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def key(r):
    return tuple(r[k] for k in KEYS)


def compare(a, b, fields):
    for k in fields:
        if not math.isclose(float(a[k]), float(b[k]), rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"{key(a)} {k} differs: {a[k]} vs {b[k]}")


def destination(rows, archived, original_factorial):
    families = sorted({r["family"] for r in rows})
    seeds = sorted({r["seed"] for r in rows}, key=int)
    assert len(families) == 3 and len(seeds) == 30
    pool_study = {(*key({**r, "scale":"small"}), r["work_setting"]): r
                  for r in original_factorial if float(r["capacity_multiplier"]) == 1}
    grid = {}
    for r in rows:
        k = key(r)
        regime, family, seed, scale, policy = k
        b, w = float(r["extra_fraction"]), r["work_setting"]
        token = (regime, family, seed, policy, b, w)
        assert token not in grid and scale == "small" and r["source_task_signature_sha256"] == archived[k]["task_signature_sha256"]
        assert all(math.isfinite(float(r[m])) for m in METRICS)
        compare(r, archived[k], ("arrived_orders",))
        if b == 0:
            compare(r, pool_study[(*k, w)], METRICS)
            assert float(r["offered_extra_work"]) == 0
            if w == "standard":
                compare(r, archived[k], METRICS)
        if policy == POLICIES[0]:
            assert int(r["provider_switches"]) == int(r["eligible_provider_epochs"]) == float(r["offered_extra_work"]) == 0
        if w == "zero":
            assert float(r["repeated_work_added"]) == 0
        grid[token] = r
    assert len(grid) == len(rows) == 1440
    for regime, family, seed, work in product(SCENARIOS, families, seeds, ("standard", "zero")):
        compare(grid[regime, family, seed, POLICIES[0], .25, work],
                grid[regime, family, seed, POLICIES[0], 0., work], METRICS)
    draws = np.random.default_rng(31675).integers(0, 30, (20000, 30))
    out = []
    for label, scenarios in [("pooled", SCENARIOS), *((s,(s,)) for s in SCENARIOS)]:
        for endpoint in ENDPOINTS:
            samples = {}
            for b, w in product((0., .25), ("standard", "zero")):
                diffs = []
                for seed in seeds:
                    d = []
                    for scenario, family in product(scenarios, families):
                        a, t = [grid[scenario, family, seed, p, b, w] for p in POLICIES]
                        d.append(float(t[endpoint]) - float(a[endpoint]))
                    diffs.append(np.mean(d))
                samples[f"{int(b*100)}_{w}"] = np.asarray(diffs)
            for w in ("standard", "zero"):
                samples[f"add_capacity_at_{w}"] = samples["25_"+w] - samples["0_"+w]
            for b in ("0", "25"):
                samples["remove_work_at_"+b] = samples[b+"_zero"] - samples[b+"_standard"]
            samples["interaction"] = samples["add_capacity_at_zero"] - samples["add_capacity_at_standard"]
            for contrast, values in samples.items():
                lo, hi = np.quantile(values[draws].mean(axis=1), [.025, .975])
                out.append(dict(condition=label, endpoint=endpoint, contrast=contrast, n_seeds=30,
                                mean=values.mean(), ci_low=lo, ci_high=hi))
    return out


def reviews(rows, archived):
    assert len(rows) == len({key(r) for r in rows}) == 1080
    for r in rows:
        ref = archived[key(r)]
        assert r["capability"] == "proactive_recomposition" and r["source_task_signature_sha256"] == ref["task_signature_sha256"]
        compare(r, ref, METRICS)
        assert int(r["switch"]) == int(ref["proactive_provider_switches"])
        assert sum(int(r[k]) for k in CLASSES[:-1]) == int(ref["keep_actions"])
    out = []
    for family in ["all", *sorted({r["family"] for r in rows})]:
        group = [r for r in rows if family == "all" or r["family"] == family]
        counts = {k:sum(int(r[k]) for r in group) for k in CLASSES}
        out.append(dict(family=family, episodes=len(group), reviews=sum(counts.values()), **counts))
    assert out[0]["reviews"] == 86344 and out[0]["switch"] == 1078
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("factorial", type=Path, help="Episode CSV from the pool-wide capacity study (Table S37)")
    parser.add_argument("destination_episodes", type=Path)
    parser.add_argument("review_episodes", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    archived = {key(r): r for r in read(args.frozen / "data/v20_stage1/CORE_MATCHED.csv")}
    assert len(archived) == 7560
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output/"destination_contrasts.csv", destination(read(args.destination_episodes), archived, read(args.factorial)))
    write(args.output/"review_reasons.csv", reviews(read(args.review_episodes), archived))
    print("Verified 1,440 destination runs, 720 zero-supplement controls, 360 Online pairs and 1,080 Proactive replays.")


if __name__ == "__main__":
    main()
