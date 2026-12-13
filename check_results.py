"""Verify the CMfg files and selected results. Requires only Python 3.9 or later."""
from pathlib import Path
from statistics import fmean
from collections import Counter, defaultdict
from math import isclose
import argparse
import hashlib
import csv
import sys

ROOT = Path(__file__).resolve().parent
REV = ROOT / "revision"
METRICS = {
    "cost_per_work": ("cost_per_completed_work_unit", 1),
    "completion_pp": ("completion_fraction", 100),
    "tardiness_epochs": ("horizon_censored_all_order_tardiness", 1),
    "on_time_pp": ("on_time_fulfillment_fraction", 100),
}


def require(test, label):
    if not test:
        raise ValueError(label)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def equal(x, y, label):
    require(isclose(float(x), float(y), abs_tol=1e-8, rel_tol=1e-8),
            f"{label} differs. Computed {x}, archived {y}")


def check_files():
    files = read(ROOT / "SHA256_MANIFEST.csv")
    require(files and len(files) == len({row["path"] for row in files}), "Empty or duplicate checksum entries")
    converted = 0
    for row in files:
        name = row["path"]
        path = (ROOT / name).resolve()
        require(ROOT in path.parents and path.is_file(), "Missing file " + name)
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            # Windows Git clients can expand LF to CRLF on checkout.
            if path.suffix.lower() not in {".pdf", ".png"} and b"\r\n" in data:
                data = data.replace(b"\r\n", b"\n")
                if hashlib.sha256(data).hexdigest() == row["sha256"]:
                    converted += 1
                    continue
            raise ValueError("File differs from the release copy: " + name)
    print(f"Verified {len(files)} files.")
    if converted:
        print(f"Line endings normalized for {converted} text files.")


def cells(records, groups, fields, size):
    """Match one record per combination before averaging."""
    result = defaultdict(dict)
    for row in records:
        group = tuple(row[k] for k in groups)
        block = tuple(row[k] for k in fields)
        require(block not in result[group], f"Duplicate observation in {group}")
        result[group][block] = row
    for group, records in result.items():
        require(len(records) == size, f"Incomplete block for {group}")
    return dict(result)


def difference(lhs, rhs, field):
    require(lhs.keys() == rhs.keys(), "Unmatched observations for " + field)
    return fmean(float(lhs[k][field]) - float(rhs[k][field]) for k in lhs)


def backup(show):
    original_data = ROOT / "data/v20_stage1"
    records = read(original_data / "CORE_MATCHED.csv")
    groups = cells(records, ("family", "capability"), ("seed", "scale", "regime"), 30 * 12)
    require(len(groups) == 21, "Expected three families and seven configurations")
    archive = read(ROOT / "results/v20_stage1/backup_mode_direct_contrasts_v38.csv")
    require(len(archive) == 36, "Table 4 needs 36 estimates")
    table = defaultdict(dict)
    for row in archive:
        fam, metric = row["family"], row["endpoint"]
        value = difference(groups[fam, row["policy_B"]], groups[fam, row["policy_A"]], metric)
        equal(value, row["effect"], "Table 4 " + fam + " " + metric)
        table[row["comparison"], fam][metric] = value
    require(len(table) == 9 and all(len(v) == 4 for v in table.values()), "Incomplete Table 4")
    print(f"Table 4     {len(archive)} estimates from {len(records):,} episodes")
    if show:
        names = {"myopic": "Myopic", "reliability_slack": "Reliability/slack",
                 "bounded_assignment_search": "Bounded search"}
        print()
        print(f"{'First minus second':<30} {'Controller':<18} {'Cost/work':>10} {'Completion':>11} {'Tardiness':>10} {'On-time':>9}")
        for (pair, family), row in table.items():
            a, b, c, d = (row[m] * factor for m, factor in METRICS.values())
            print(f"{pair:<30} {names[family]:<18} {a:>+10.3f} {b:>+11.2f} {c:>+10.2f} {d:>+9.2f}")
        print("Completion and on-time fulfillment are in percentage points. Tardiness is in epochs.\n")
    for name, count in (("ROBUSTNESS", 560), ("TRANSFER_SENSITIVITY", 840)):
        require(len(read(original_data / (name + ".csv"))) == count, "S19 " + name)
    print("S19         560 robustness runs and 840 Transfer-only runs")


def holm(rows, column, adjusted):
    maximum = 0.0
    for j, row in enumerate(sorted(rows, key=lambda x: float(x[column]))):
        maximum = min(1.0, max(maximum, (len(rows)-j)*float(row[column])))
        equal(maximum, row[adjusted], "Holm adjustment " + adjusted)


def capacity():
    source = REV / "extended_destination_sensitivity/results"
    records = read(source / "expanded_episodes.csv")
    groups = cells(records, ("extra_fraction", "work_setting", "capability"),
                   ("family", "scale", "regime", "seed"), 30 * 3 * 2)
    require(len(groups) == 24, "S40 capacity settings")
    targets = [row for row in read(source / "expanded_contrasts.csv") if row["condition"] == "pooled"]
    require(len(targets) == 48, "S40 pooled rows")
    for row in targets:
        group = (str(float(row["extra_fraction"])), row["work_setting"])
        effect = difference(groups[group + ("failure_recomposition",)],
                            groups[group + ("online_assignment",)], row["endpoint"])
        equal(effect, row["difference"], "Table S40 " + row["endpoint"])
    tests = read(source / "S40_adjusted.csv")
    pooled = [r for r in tests if r["scope"] == "pooled" and r["contrast_type"] == "matched"]
    require(len(tests) == 972 and len(pooled) == 48, "S40 family sizes")
    holm(pooled, "p", "holm_p")
    holm(tests, "p", "global_holm_p")
    print(f"S40-S40A    {len(targets)} pooled effects, Holm adjustments for {len(pooled)} and {len(tests)} tests")


def review_and_dispatch():
    events = REV / "benchmark_transfer_price/analysis/receiving_provider_events.csv"
    require(len(read(events)) == 9859, "S35 event count")
    rows = read(REV / "observation_and_seed_analyses/analysis/decision_slot_summary.csv")
    active, = [r for r in rows if r["mode"] == "proactive_replay" and r["family"] == "all"]
    used = sum(int(active[k]) for k in ("initial", "failure", "proactive"))
    reviews = int(active["proactive_keep"]) + int(active["proactive_switch"])
    require(used == int(active["decision_count"]) == 392151, "S32 decision slots")
    require(reviews == int(active["proactive"]) == 86344, "S32 total reviews")
    print(f"S32, S35    {reviews:,} reviews and 9,859 transfers")
    sources = read(REV / "proactive_budget_cadence/S41_pooled_adjusted.csv")
    tests = [r for r in sources if r["reference"] == "False"]
    require(Counter(r["contrast"] for r in tests) == {"matched": 36, "interaction": 32},
            "Table S41 test counts")
    holm(tests, "p_signflip", "p_holm_signflip")
    print("S41         36 matched effects and 32 changes in those effects")
    source = REV / "dispatch_pacing"

    def dispatch(name):
        return cells(read(source / name), ("archived_capability", "budget"),
                     ("seed", "family", "scale", "regime"), 30 * 3 * 4)

    reference = dispatch("frozen_reference.csv")
    paced = dispatch("paced.csv")
    tests = [r for r in read(source / "pooled_inference.csv") if r["family"] == "paced30"]
    targets = [r for r in tests if r["contrast"] == "paced_minus_frozen"]
    require((len(tests), len(targets)) == (108, 24), "Table S43A test counts")
    holm(tests, "p_signflip", "p_holm")
    for row in targets:
        group = row["policy"], row["budget"]
        metric, factor = METRICS[row["metric"]]
        effect = factor * difference(paced[group], reference[group], metric)
        equal(effect, row["mean"], "Table S43A " + metric)
        require(float(row["p_holm"]) < .05, "Adjusted significance of " + metric)
    print(f"S43A        {len(targets)} dispatch comparisons, Holm adjustment over {len(tests)} tests")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table4", action="store_true", help="print the nine rows of Table 4")
    args = parser.parse_args()
    check_files()
    backup(args.table4)
    capacity()
    review_and_dispatch()
    print("\nAll selected results agree with the archived data.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, csv.Error) as exc:
        sys.exit(f"Check failed: {exc}")
