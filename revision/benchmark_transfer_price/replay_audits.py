"""Replay selected archive tasks for the destination and activation-price audits."""
from argparse import ArgumentParser
from collections import Counter
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

PRICE_CASES = {"baseline", "activation_cost_50pct", "activation_cost_200pct"}
EPISODE_KEYS = ("family", "scale", "regime", "seed")
OUTCOMES = (
    "cost_per_completed_work_unit", "completion_fraction",
    "horizon_censored_all_order_tardiness", "on_time_fulfillment_fraction",
)
PHYSICAL = (
    "arrived_orders", "completed_orders", "unfinished_orders", "completed_work_units",
    "productive_work_units", "remaining_work", "failure_provider_switches",
    "provider_switches", "backup_activations", "backup_transfers", "decision_count",
    "failure_events", "deferrals", "repeated_work_added",
)
CHECK = OUTCOMES + PHYSICAL + ("total_cost", "cumulative_objective")


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def read_rows(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def is_transfer(task):
    return (task["capability"] == "failure_recomposition"
            and task["scale"] in {"small", "large"}
            and task["regime"] in {"demand_shock", "compound"})


def is_price(task):
    return task["stress_id"] in PRICE_CASES


def digest(value):
    blob = json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def op_key(op):
    return (op.order_id, op.op_index)


def init_worker(frozen):
    sys.path.insert(0,str(frozen))
    global engine, DestinationAudit
    import v20_engine as engine

    class DestinationAudit(engine.POMDPCMFGEnv):
        """Record actual switches and follow each destination spell until its first work."""

        def __init__(self, *args, **kwargs):
            self.transfer_events = []
            self.pending_transfers = {}
            super().__init__(*args, **kwargs)

        def _assign_provider(self, op, provider):
            if op.review_reason!="failure" or op.previous_provider in (None,provider.id):
                return super()._assign_provider(op,provider)
            assert op.assigned_provider is None and provider.available
            previous = op.previous_provider
            work_ahead = sum(o.remaining for o in provider.queue)
            assert math.isclose(work_ahead,provider.workload,rel_tol=1e-10,abs_tol=1e-10)
            rate = self._effective_rate(provider)
            work_before = op.remaining
            repeated_before = op.repeated_work_added
            processed = op.processed_since_assignment
            setup = float(self.config["reconfiguration"]["migration_setup_work"])
            cost, action = super()._assign_provider(op,provider)
            repeated = op.repeated_work_added-repeated_before
            assert action=="failure_provider_switch"
            assert math.isclose(repeated,processed*float(
                self.config["reconfiguration"]["migration_partial_loss_fraction"]),abs_tol=1e-11)
            assert math.isclose(op.remaining-work_before,setup+repeated,abs_tol=1e-11)
            entry = {
                "transfer_id":len(self.transfer_events)+1,"order_id":op.order_id,"op_index":op.op_index,
                "service_type":op.service_type,"source_provider":previous,"receiving_provider":provider.id,
                "epoch":self.time,"decision_slot":self.decision_slots_used,
                "receiver_prior_epoch_utilization":provider.utilization,
                "queue_work_ahead":work_ahead,"nominal_capacity":provider.capacity,"effective_rate":rate,
                "one_epoch_spare_work":max(0.0,rate-work_ahead),
                "one_epoch_spare_fraction":max(0.0,1.0-work_ahead/rate),
                "remaining_at_release":work_before,"setup_work":setup,"repeated_work":repeated,
                "remaining_at_destination":op.remaining,
            }
            self.transfer_events.append(entry)
            key=op_key(op)
            assert key not in self.pending_transfers
            self.pending_transfers[key] = op,entry
            return cost,action

        def _close_transfer(self, key, status, time):
            _, entry = self.pending_transfers.pop(key)
            elapsed = time - entry["epoch"]
            assert elapsed>=0
            entry["destination_status"] = status
            entry["delay_to_first_work_epochs"] = elapsed if status=="started" else None
            entry["observed_destination_wait_epochs"] = elapsed

        def _trigger_failure(self, provider, duration, source="endogenous"):
            result = super()._trigger_failure(provider,duration,source)
            # A release before any destination work ends this particular assignment spell.
            # A retained operation can still start at this destination after repair.
            for key, (op,entry) in list(self.pending_transfers.items()):
                if entry["receiving_provider"]==provider.id and op.assigned_provider!=provider.id:
                    self._close_transfer(key,"released_before_start",self.time)
            return result

        def _advance_providers(self):
            prev = {key:op.cumulative_productive_work for key,(op,_) in self.pending_transfers.items()}
            result = super()._advance_providers()
            for key,(op,entry) in list(self.pending_transfers.items()):
                if op.cumulative_productive_work>prev[key]:
                    assert op.assigned_provider==entry["receiving_provider"]
                    self._close_transfer(key,"started",self.time)
            return result

        def finish_audit(self):
            for key in list(self.pending_transfers):
                self._close_transfer(key,"horizon_before_start",self.horizon)
            assert len(self.transfer_events)==self.failure_provider_switches
            assert math.isclose(sum(row["repeated_work"] for row in self.transfer_events),
                                self.repeated_work_added,rel_tol=1e-10,abs_tol=1e-10)
            return self.transfer_events


def run_episode(job):
    group,task = job
    c=engine.cfg_for(task)
    cls=DestinationAudit if group=="destination" else engine.POMDPCMFGEnv
    env=cls(
        c,scenario=task["regime"],scale=task["scale"],
        seed=engine.physical_seed(task["scale"],task["regime"],task["seed"]),
        observability="base",model_mismatch=float(c["decision_process"]["model_mismatch"]),
        decisions_per_epoch=int(c["decision_process"]["decisions_per_epoch"]),
        review_trigger_mode=task["review_trigger_mode"],static_plan=task.get("static_plan"),
        backup_assignment_mode=task.get("backup_mode","disabled"),
    )
    policy=engine.build_policy(task)
    observation=env.observe()
    while not env.done:
        mask=env.action_mask(observation)
        observation,_,_,_=env.step(policy.choose(env,observation,mask))
    summary=env.summary()
    output={
        "group":group,"task_signature_sha256":engine.signature(task),
        **{k:task[k] for k in EPISODE_KEYS},
        **{k:summary[k] for k in CHECK},
    }
    if group=="destination":
        output["transfers"]=env.finish_audit()
    else:
        output["stress_id"]=task["stress_id"]
        output["activation_price"]=float(c["backup"]["activation_cost"])
        output["physical_audit_sha256"]=digest({
            "trajectory":env.trajectory,
            "actions":[{k:v for k,v in row.items() if k!="financial_cost"} for row in env.action_audit],
            "orders":[(oid,o.arrival,o.due,o.completed,o.completion_time,
                       [(op.remaining,op.migrations,op.cumulative_productive_work,op.repeated_work_added)
                        for op in o.operations]) for oid,o in sorted(env.orders.items())],
        })
    return output


def successes(frozen):
    table_dir=frozen/"data/v20_stage1"
    task_dir=frozen/"tasks_v20"
    tasks=[]
    archived={}
    for group,source,filter_rows in (
        ("destination","CORE_MATCHED",is_transfer),("price","TRANSFER_SENSITIVITY",is_price),
    ):
        for task in read_rows(task_dir/(source+".jsonl")):
            if filter_rows(task):
                tasks.append((group,task))
        for row in read_csv(table_dir/(source+".csv")):
            if filter_rows(row):
                assert row["status"]=="PASS" and row["task_signature_sha256"] not in archived
                archived[row["task_signature_sha256"]]=row
    assert Counter(group for group,_ in tasks)=={"destination":360,"price":360}
    assert set(archived)=={digest(task) for _,task in tasks}
    return tasks,archived


def verify(row,archived):
    reference=archived[row["task_signature_sha256"]]
    for k in CHECK:
        if not math.isclose(row[k],float(reference[k]),rel_tol=1e-10,abs_tol=1e-10):
            raise ValueError(f"{row['task_signature_sha256']} {k}: {row[k]} vs archive {reference[k]}")


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("frozen",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    frozen=args.frozen.resolve()
    jobs,archived=successes(frozen)
    if args.pilot:
        jobs=[(group,task) for group,task in jobs
              if task["seed"] in (20213,20849) and task["family"]=="myopic"]
        assert len(jobs)==16
    if args.output.exists():
        existing=read_rows(args.output)
        for row in existing:
            verify(row,archived)
    else:
        existing=[]
    seen={r["task_signature_sha256"] for r in existing}
    assert len(seen)==len(existing) and seen<={digest(t) for _,t in jobs}
    todo=[(group,t) for group,t in jobs if digest(t) not in seen]
    if not todo:
        print(f"All {len(jobs)} archived tasks already replayed.",flush=True)
        return
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with args.output.open("a",encoding="utf-8",newline="\n") as out:
        with mp.get_context("spawn").Pool(args.workers,initializer=init_worker,initargs=(frozen,)) as pool:
            for i,row in enumerate(pool.imap_unordered(run_episode,todo,chunksize=2),len(seen)+1):
                verify(row,archived)
                out.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
                out.flush()
                if i%80==0 or i==len(jobs):
                    print(f"{i}/{len(jobs)} replay tasks finished and verified against the archive",flush=True)


if __name__=="__main__":
    mp.freeze_support()
    main()
