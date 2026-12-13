"""Run the fixed-Small capacity by migration-work diagnostic using the frozen V20 engine."""
import argparse
import csv
import json
import multiprocessing
from pathlib import Path
import sys

KEYS = ["regime", "family", "seed", "capability", "capacity_multiplier", "work_setting"]
OUTCOMES = [
    "arrived_orders", "completed_orders", "completion_fraction",
    "horizon_censored_all_order_tardiness", "on_time_fulfillment_fraction",
    "cost_per_completed_work_unit", "provider_switches", "repeated_work_added",
    "remaining_work", "decision_count", "total_cost",
]


def build_tasks(frozen):
    source = frozen / "tasks_v20" / "CORE_MATCHED.jsonl"
    selected = []
    for line in source.read_text(encoding="utf-8").splitlines():
        task = json.loads(line)
        if (task["scale"] == "small" and task["regime"] in ("demand_shock", "compound")
                and task["capability"] in ("online_assignment", "failure_recomposition")):
            selected.append(task)
    if len(selected) != 360:
        raise ValueError(f"Expected 360 original task definitions, found {len(selected)}")
    for task in selected:
        for capacity in (1.0, 1.25):
            for work in ("standard", "zero"):
                overrides = dict(task.get("overrides", {}))
                if capacity != 1.0:
                    overrides["__cap__"] = capacity
                if work == "zero":
                    overrides.update({
                        "reconfiguration.migration_setup_work": 0.0,
                        "reconfiguration.migration_partial_loss_fraction": 0.0,
                    })
                yield ({**task, "overrides": overrides}, capacity, work)


def load_engine(path):
    sys.path.insert(0, str(path))
    global engine
    import v20_engine as engine
    cfg = engine.CFG["reconfiguration"]
    if (cfg["migration_setup_work"], cfg["migration_partial_loss_fraction"]) != (0.35, 0.12):
        raise ValueError("Unexpected baseline migration-work settings")


def simulate(item):
    task, capacity, work = item
    result = engine.work(task)
    if result["status"] != "PASS":
        raise RuntimeError(result.get("traceback", str(result)))
    return {**{k: task[k] for k in KEYS[:4]}, "capacity_multiplier": capacity,
            "work_setting": work, **{k: result[k] for k in OUTCOMES}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", required=True, type=Path, help="Extracted V4 root containing v20_engine.py")
    parser.add_argument("--output", required=True, type=Path, help="Episode CSV")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    jobs = list(build_tasks(args.frozen))
    with multiprocessing.get_context("spawn").Pool(args.workers, load_engine, (args.frozen.resolve(),)) as pool:
        rows = []
        for i, row in enumerate(pool.imap_unordered(simulate, jobs, chunksize=4), 1):
            rows.append(row)
            if i % 120 == 0:
                print(f"{i}/{len(jobs)} episodes", flush=True)
    rows.sort(key=lambda row: tuple(row[k] for k in KEYS))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=KEYS + OUTCOMES, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
