"""Replay a receiving-provider-only capacity intervention and the shared-slot review decisions."""
import argparse
import csv
import json
import multiprocessing as mp
import os
from collections import Counter
from pathlib import Path
import sys

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

METRICS = ("arrived_orders", "completed_orders", "completion_fraction",
           "horizon_censored_all_order_tardiness", "on_time_fulfillment_fraction",
           "cost_per_completed_work_unit", "provider_switches", "repeated_work_added",
           "remaining_work", "decision_count", "total_cost")
CLASSES = ("no_alternative", "preferred_current", "threshold_keep", "switch")
KEYS = ("regime", "family", "seed", "scale", "capability")


def initialize(root):
    global engine, DestinationEnv
    sys.path.insert(0, str(root))
    import v20_engine as engine

    class DestinationEnv(engine.POMDPCMFGEnv):
        def __init__(self, *args, extra_fraction, **kwargs):
            self.extra_fraction = extra_fraction
            self.processing_regular = False
            self.eligible_provider_epochs = 0
            self.offered_extra_work = 0.0
            super().__init__(*args, **kwargs)

        def _assign_provider(self, op, provider):
            charge, event = super()._assign_provider(op, provider)
            if event != "keep":
                # Every new queue admission starts a new assignment spell; only a switch qualifies.
                op.destination_spell = event == "failure_provider_switch"
            return charge, event

        def _advance_providers(self):
            self.processing_regular = True
            try:
                return super()._advance_providers()
            finally:
                self.processing_regular = False

        def _effective_rate(self, provider):
            rate = super()._effective_rate(provider)
            if self.processing_regular and provider.available and any(
                getattr(op, "destination_spell", False) for op in provider.queue
            ):
                self.eligible_provider_epochs += 1
                self.offered_extra_work += rate * self.extra_fraction
                return rate * (1.0 + self.extra_fraction)
            return rate


def instrument_policy(policy):
    # Observe the exact view and joint-search recommendation produced by the frozen choose() call.
    # The other two families have a pure, single-step score, which we can recompute after choose().
    trace = {}
    transform = policy.adapter.transform
    search = policy._bounded_search

    def transform_with_trace(env, observation):
        view = transform(env, observation)
        if observation.get("current_operation", {}).get("review_reason") == "proactive":
            trace["view"] = view
        return view

    def search_with_trace(env, view, op, feasible):
        chosen = search(env, view, op, feasible)
        if op.get("review_reason") == "proactive":
            trace["proposed"] = chosen
        return chosen

    policy.adapter.transform = transform_with_trace
    policy._bounded_search = search_with_trace
    return trace


def review_class(env, policy, op, mask, action, trace):
    feasible, current, reason = policy._allowed(env, op, mask)
    assert reason == "proactive" and len(current) == 1
    cur = current[0]
    alternatives = [a for a in feasible if a not in (env.ACTION_DEFER, cur)]
    assert cur in feasible and env.ACTION_BACKUP not in alternatives
    if not alternatives:
        assert action == cur
        return "no_alternative"
    if policy.family == "bounded_assignment_search":
        proposed = trace["proposed"]
    else:
        scored = [a for a in feasible if a != env.ACTION_DEFER]
        proposed = min(scored, key=lambda a: policy._scalar(policy._features(env, trace["view"], op, a)))
    if proposed == cur:
        assert action == cur
        return "preferred_current"
    if action == cur:
        return "threshold_keep"
    assert action == proposed and action in alternatives
    return "switch"


def run(job):
    mode, original, bonus, work = job
    task = dict(original)
    overrides = dict(task.get("overrides", {}))
    if work in ("zero", "half"):
        base = engine.cfg_for(task)["reconfiguration"]
        fraction = 0.0 if work == "zero" else 0.5
        overrides.update({"reconfiguration.migration_setup_work": float(base["migration_setup_work"]) * fraction,
                          "reconfiguration.migration_partial_loss_fraction": float(base["migration_partial_loss_fraction"]) * fraction})
    task["overrides"] = overrides
    cfg = engine.cfg_for(task)
    policy = engine.build_policy(task)
    kwargs = dict(scenario=task["regime"], scale=task["scale"],
                  seed=engine.physical_seed(task["scale"], task["regime"], task["seed"]),
                  observability="base", model_mismatch=float(cfg["decision_process"]["model_mismatch"]),
                  decisions_per_epoch=int(cfg["decision_process"]["decisions_per_epoch"]),
                  review_trigger_mode=task["review_trigger_mode"], static_plan=task.get("static_plan"),
                  backup_assignment_mode=task.get("backup_mode", "disabled"))
    env = (DestinationEnv(cfg, extra_fraction=bonus, **kwargs) if mode == "destination"
           else engine.POMDPCMFGEnv(cfg, **kwargs))
    trace = instrument_policy(policy) if mode == "reviews" else {}
    counts = Counter()
    obs = env.observe()
    while not env.done:
        trace.clear()
        mask = env.action_mask(obs)
        action = policy.choose(env, obs, mask)
        op = obs.get("current_operation")
        kind = (review_class(env, policy, op, mask, action, trace)
                if mode == "reviews" and op and op["review_reason"] == "proactive" else None)
        obs, _, _, info = env.step(action)
        if kind is not None:
            assert info["event"] == ("proactive_provider_switch" if kind == "switch" else "keep")
            counts[kind] += 1
    summary = env.summary()
    result = {k: task[k] for k in KEYS}
    result["source_task_signature_sha256"] = engine.signature(original)
    result.update({k: summary[k] for k in METRICS})
    if mode == "reviews":
        assert counts["switch"] == summary["proactive_provider_switches"]
        assert sum(counts.values()) - counts["switch"] == summary["keep_actions"]
        result.update({k: counts[k] for k in CLASSES})
    else:
        result.update(extra_fraction=bonus, work_setting=work,
                      eligible_provider_epochs=env.eligible_provider_epochs,
                      offered_extra_work=env.offered_extra_work)
        if task["capability"] == "online_assignment":
            assert summary["provider_switches"] == env.eligible_provider_epochs == env.offered_extra_work == 0
        assert (env.offered_extra_work > 0) == bool(bonus and env.eligible_provider_epochs)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("mode", choices=("destination", "reviews"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = args.frozen.resolve()
    source = root / "tasks_v20/CORE_MATCHED.jsonl"
    tasks = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    if args.mode == "destination":
        tasks = [t for t in tasks if t["scale"] == "small" and t["regime"] in ("demand_shock", "compound")
                 and t["capability"] in ("online_assignment", "failure_recomposition")]
        jobs = [(args.mode, t, b, w) for t in tasks for b in (0., .25) for w in ("standard", "zero")]
        assert len(jobs) == 1440
    else:
        jobs = [(args.mode, t, 0., "standard") for t in tasks if t["capability"] == "proactive_recomposition"]
        assert len(jobs) == 1080
    with mp.get_context("spawn").Pool(args.workers, initialize, (root,)) as pool:
        rows = []
        for i, row in enumerate(pool.imap_unordered(run, jobs, chunksize=2), 1):
            rows.append(row)
            if i % 120 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    rows.sort(key=lambda r: tuple(r[k] for k in KEYS) + (r.get("extra_fraction", 0), r.get("work_setting", "")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
