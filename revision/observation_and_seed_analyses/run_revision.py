"""Replay the frozen CMfg controller and run a matched periodic-refresh diagnostic.

The directory passed as FROZEN is the root of the unpacked v4 reproducibility archive.
The frozen simulator and controller sources are imported without modification.
"""
from argparse import ArgumentParser
from collections import Counter
import csv
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

ENDPOINTS = ("cost_per_completed_work_unit", "completion_fraction",
             "horizon_censored_all_order_tardiness", "on_time_fulfillment_fraction")
COUNTS = ("arrived_orders", "completed_orders", "decision_count", "keep_actions",
          "initial_assignments", "same_provider_returns", "proactive_provider_switches",
          "failure_provider_switches", "deferrals")
CHECK = ENDPOINTS + COUNTS
TASK_KEY = ("family", "scale", "regime", "seed")
AUDIT = ("initial", "failure", "proactive", "proactive_keep", "proactive_switch",
         "review_epochs", "review_epochs_full", "review_epochs_full_pending",
         "full_epochs", "epochs", "refreshes")

def key(row):
    return tuple(str(row[col]) for col in TASK_KEY)

def data_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))

def initialize(frozen):
    sys.path.insert(0, str(frozen))
    global engine
    import v20_engine as engine

def simulation(job):
    mode, task = job
    c = engine.cfg_for(task)
    policy = engine.build_policy(task)
    env = engine.POMDPCMFGEnv(
        c, scenario=task["regime"], scale=task["scale"],
        seed=engine.physical_seed(task["scale"], task["regime"], task["seed"]),
        observability="base", model_mismatch=float(c["decision_process"]["model_mismatch"]),
        decisions_per_epoch=int(c["decision_process"]["decisions_per_epoch"]),
        review_trigger_mode=task["review_trigger_mode"], static_plan=task.get("static_plan"),
        backup_assignment_mode=task.get("backup_mode", "disabled"),
    )
    obs = env.observe()
    audit = Counter()
    every = {"periodic_refresh_3": 3, "refresh_1_control": 1}.get(mode)
    slot_audit = mode in {"failure_replay", "proactive_replay"}
    last_refresh_time = -1
    last_review_epoch = -1
    snapshot = None
    while not env.done:
        epoch = env.time
        mask = env.action_mask(obs)
        policy_obs = obs
        if every is not None:
            if epoch % every == 0 and last_refresh_time != epoch:
                # The environment keeps all provider rows fixed within a physical epoch.
                snapshot = obs["providers"]
                last_refresh_time = epoch
                audit["refreshes"] += 1
            policy_obs = {**obs, "providers": snapshot}
        action = policy.choose(env, policy_obs, mask)
        focal = obs["current_operation"]
        reason = None
        if slot_audit and focal is not None:
            # Read the reason before step(), which changes it on assignment or KEEP.
            reason = focal["review_reason"]
            assert reason in ("initial", "failure", "proactive"), reason
            audit[reason] += 1
            if reason == "proactive" and last_review_epoch != epoch:
                last_review_epoch = epoch
                audit["review_epochs"] += 1
            if env.decision_slots_used + 1 == env.decisions_per_epoch:
                audit["full_epochs"] += 1
                if last_review_epoch == epoch:
                    audit["review_epochs_full"] += 1
                    # Other eligible non-review decisions were already queued before the last slot.
                    if any(
                        nxt.next_decision_time <= epoch and nxt.review_reason in ("initial", "failure")
                        and (nxt.order_id, nxt.op_index) != (focal["order_id"], focal["op_index"])
                        for nxt in env.ready
                    ):
                        audit["review_epochs_full_pending"] += 1
        obs, _, _, info = env.step(action)
        if reason == "proactive":
            event = info["event"]
            assert event in ("keep", "proactive_provider_switch"), event
            audit["proactive_keep" if event == "keep" else "proactive_switch"] += 1
    summary = env.summary()
    audit["epochs"] = env.horizon
    if slot_audit:
        assert sum(audit[k] for k in ("initial", "failure", "proactive")) == summary["decision_count"]
        assert audit["proactive_keep"] + audit["proactive_switch"] == audit["proactive"]
        assert audit["proactive_keep"] == summary["keep_actions"]
        assert audit["proactive_switch"] == summary["proactive_provider_switches"]
        assert audit["full_epochs"] == sum(t["decisions_used"] == env.decisions_per_epoch for t in env.trajectory)
    if every is not None:
        assert audit["refreshes"] == (env.horizon - 1) // every + 1
    result = {"mode": mode, **{k: task[k] for k in TASK_KEY},
              "archived_capability": task["capability"],
              "source_task_signature_sha256": engine.signature(task),
              **{k: summary[k] for k in CHECK}}
    result.update({k: audit[k] if slot_audit or k in ("epochs", "refreshes") else "" for k in AUDIT})
    return result

def jobs_for(tasks, pilot):
    mode_for = {"failure_recomposition": "failure_replay",
                "proactive_recomposition": "proactive_replay",
                "online_assignment": "periodic_refresh_3"}
    jobs = []
    for task in tasks:
        mode = mode_for.get(task["capability"])
        if mode is None:
            continue
        if task["seed"] == 20213 and task["capability"] == "online_assignment":
            if not pilot or task["regime"] == "compound":
                jobs.append(("refresh_1_control", task))
        if not pilot or (task["seed"] == 20213 and task["regime"] == "compound"):
            jobs.append((mode, task))
    return jobs

def verify(row, archived):
    prior = archived[(row["archived_capability"], key(row))]
    assert row["source_task_signature_sha256"] == prior["task_signature_sha256"]
    metrics = ("arrived_orders",) if row["mode"] == "periodic_refresh_3" else CHECK
    for metric in metrics:
        if not math.isclose(float(row[metric]), float(prior[metric]), rel_tol=1e-10, abs_tol=1e-11):
            raise ValueError(f"{row['mode']} {key(row)} {metric}: {row[metric]} vs archived {prior[metric]}")

def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    root = args.frozen.resolve()
    tasks = [json.loads(line) for line in (root / "tasks_v20/CORE_MATCHED.jsonl").read_text(encoding="utf-8").splitlines()]
    originals = data_rows(root / "data/v20_stage1/CORE_MATCHED.csv")
    archived = {(r["capability"], key(r)): r for r in originals}
    assert len(archived) == len(tasks) == 7560
    jobs = jobs_for(tasks, args.pilot)
    assert len(jobs) == (36 if args.pilot else 3276)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed = set()
    if args.output.exists() and args.output.stat().st_size:
        for row in data_rows(args.output):
            verify(row, archived)
            token = row["mode"], key(row)
            assert token not in completed
            completed.add(token)
    all_jobs = {(mode, key(task)) for mode, task in jobs}
    assert completed <= all_jobs
    todo = [(mode, task) for mode, task in jobs if (mode, key(task)) not in completed]
    print(f"Starting {len(todo)} runs, {len(completed)} already verified.", flush=True)
    if not todo:
        return
    with args.output.open("a", encoding="utf-8", newline="") as output:
        writer = None
        with mp.get_context("spawn").Pool(args.workers, initializer=initialize, initargs=(root,)) as pool:
            for i, row in enumerate(pool.imap_unordered(simulation, todo, chunksize=2), 1):
                verify(row, archived)
                if writer is None:
                    writer = csv.DictWriter(output, fieldnames=row.keys())
                    if not completed:
                        writer.writeheader()
                writer.writerow(row)
                output.flush()
                if i % 100 == 0 or i == len(todo):
                    print(f"{i + len(completed)}/{len(jobs)} complete and validated.", flush=True)

if __name__ == "__main__":
    mp.freeze_support()
    main()
