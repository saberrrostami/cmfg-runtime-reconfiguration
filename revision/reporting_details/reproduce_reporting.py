"""Reproduce the published interval comparison, Proactive slot denominators, and matched order trace."""
import argparse
import csv
import json
import math
import sys
from pathlib import Path


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def interval_comparison(frozen, analysis):
    frozen_results = frozen / "results/v20_stage1"
    outcomes = {"completion_fraction", "horizon_censored_all_order_tardiness", "cost_per_completed_work_unit"}
    files = [
        ("S25", "clearance_horizon_sensitivity_summary_v20.csv", "cluster_clearance_intervals.csv"),
        ("S26", "transfer_parameter_sensitivity_summary_v20.csv", "cluster_transfer_intervals.csv"),
    ]
    output = []
    for table, earlier, revised in files:
        def display_key(row):
            if row["scope"] != "pooled_focal_cells":
                return None
            if table == "S25":
                if row["comparison"] not in ("failure_minus_online", "transfer_minus_online"):
                    return None
                if row["metric"] in outcomes | {"remaining_work_per_arrived_order"}:
                    return row["comparison"], row["clearance_level"], row["metric"]
            elif row["metric"] in outcomes:
                return "transfer_setting_minus_baseline", row["stress_id"], row["metric"]
            return None

        def displayed(path):
            result = {}
            for row in read_csv(path):
                key = display_key(row)
                if key:
                    assert key not in result, key
                    result[key] = row
            return result

        old, new = displayed(frozen_results/earlier), displayed(analysis/revised)
        assert old.keys() == new.keys() and len(new) == (24 if table == "S25" else 18)
        for key in sorted(new):
            o, n = old[key], new[key]
            assert math.isclose(float(o["mean_effect"]), float(n["mean_effect"]), abs_tol=1e-12)
            assert (int(n["n_master_seeds"]), int(n["n_paired_units"])) == (10,120)
            lo, hi = float(o["ci_low"]), float(o["ci_high"])
            low, high = float(n["ci_low"]), float(n["ci_high"])
            output.append(dict(table=table, contrast=key[0], setting=key[1], outcome=key[2],
                               mean_effect=float(n["mean_effect"]), row_ci_low=lo, row_ci_high=hi,
                               seed_ci_low=low, seed_ci_high=high, row_includes_zero=lo<=0<=hi,
                               seed_includes_zero=low<=0<=high))
    return output


def slot_counts(folder):
    runs = [r for r in read_csv(folder/"data/revision_episodes.csv") if r["mode"]=="proactive_replay"]
    assert len({(r["family"],r["regime"],r["scale"],r["seed"]) for r in runs}) == len(runs) == 1080
    expected, = [r for r in read_csv(folder/"analysis/decision_slot_summary.csv")
                 if r["mode"]=="proactive_replay" and r["family"]=="all"]
    def total(field):
        value = sum(int(r[field]) for r in runs)
        assert value == int(expected[field])
        return value
    epochs = total("epochs")
    slots, used = 3*epochs, total("decision_count")
    assert slots == int(expected["available_slots"])
    counts = [("initial_assignment",total("initial")), ("failure_recovery",total("failure")),
              ("review_keep",total("proactive_keep")), ("review_switch",total("proactive_switch")),
              ("unused",slots-used)]
    assert sum(count for _,count in counts)==slots
    groups = [(label,count,"all_available_slots",slots) for label,count in counts]
    groups += [("all_three_used",total("full_epochs"),"all_physical_epochs",epochs),
               ("review_full_with_other_demand",total("review_epochs_full_pending"),
                "epochs_with_a_review",total("review_epochs"))]
    return [dict(category=label, count=count, denominator_name=name, denominator=denom,
                 percent=100*count/denom) for label,count,name,denom in groups]


def paired_trace(frozen):
    sys.path.insert(0,str(frozen))
    import v20_engine as engine
    from cmfg_core_v20.pomdp_env import POMDPCMFGEnv

    subject = (15,2)  # Simulator operation indices start at zero.
    def identity(op):
        return (op.order_id,op.op_index) if op is not None else None

    class ObservedEnv(POMDPCMFGEnv):
        def __init__(self,*args,**kwargs):
            self.events = []
            super().__init__(*args,**kwargs)

        def _trigger_failure(self,provider,duration,source="endogenous"):
            focus = next((op for op in provider.queue if identity(op)==subject),None)
            super()._trigger_failure(provider,duration,source=source)
            if focus is not None and focus.assigned_provider is None:
                self.events.append(dict(kind="release",epoch=self.time,provider=provider.id,
                                        work=focus.work,remaining=focus.remaining,
                                        processed=focus.processed_since_assignment))

        def _assign_provider(self,op,provider):
            remaining, repeated = op.remaining, op.repeated_work_added
            charge, event = super()._assign_provider(op,provider)
            if identity(op)==subject and event!="keep":
                rework = op.repeated_work_added-repeated
                self.events.append(dict(kind=event,epoch=self.time,provider=provider.id,
                                        remaining=op.remaining, repeated=rework,
                                        setup=op.remaining-remaining-rework))
            return charge,event

        def _advance_providers(self):
            order = self.orders.get(subject[0])
            op = order.operations[subject[1]] if order is not None else None
            work = op.cumulative_productive_work if op is not None else 0
            provider = op.assigned_provider if op is not None else None
            cost = super()._advance_providers()
            if op is not None and op.cumulative_productive_work>work:
                self.events.append(dict(kind="service",epoch=self.time,provider=provider))
            return cost

        def _complete_operation(self,op,completion_time):
            if identity(op)==subject:
                self.events.append(dict(kind="finish",epoch=completion_time))
            return super()._complete_operation(op,completion_time)

    policies = ("online_assignment","failure_recomposition")
    def matches(r):
        return (r["scale"],r["regime"],r["family"])==("small","normal","myopic") and r["capability"] in policies
    tasks = [t for line in (frozen/"tasks_v20/CORE_MATCHED.jsonl").read_text(encoding="utf-8").splitlines()
             if matches(t:=json.loads(line))]
    seed = min(t["seed"] for t in tasks)
    tasks = {t["capability"]:t for t in tasks if t["seed"]==seed}
    refs = {r["capability"]:r for r in read_csv(frozen/"data/v20_stage1/CORE_MATCHED.csv")
            if matches(r) and int(r["seed"])==seed}
    envs, histories = {}, {}
    for policy in policies:
        t = tasks[policy]
        assert engine.signature(t)==refs[policy]["task_signature_sha256"]
        c = engine.cfg_for(t)
        env = ObservedEnv(c, scenario=t["regime"], scale=t["scale"],
                          seed=engine.physical_seed(t["scale"],t["regime"],seed), observability="base",
                          model_mismatch=float(c["decision_process"]["model_mismatch"]),
                          decisions_per_epoch=int(c["decision_process"]["decisions_per_epoch"]),
                          review_trigger_mode=t["review_trigger_mode"],static_plan=t.get("static_plan"),
                          backup_assignment_mode=t.get("backup_mode","disabled"))
        controller = engine.build_policy(t)
        hist = []
        obs = env.observe()
        while not env.done:
            op = env._focal_operation()
            state = (env.time,identity(op),None if op is None else
                     (op.remaining,op.processed_since_assignment,op.review_reason,op.previous_provider))
            action = controller.choose(env,obs,env.action_mask(obs))
            obs,_,_,info = env.step(action)
            hist.append((state,action,info["event"]))
        metrics = env.summary()
        for metric in ("completion_fraction","cost_per_completed_work_unit","horizon_censored_all_order_tardiness",
                       "on_time_fulfillment_fraction","decision_count","provider_switches"):
            assert math.isclose(float(metrics[metric]),float(refs[policy][metric]),abs_tol=1e-12,rel_tol=1e-12)
        envs[policy], histories[policy] = env,hist

    for on,ft in zip(*(histories[p] for p in policies)):
        assert on[0]==ft[0]
        if on[1]!=ft[1]:
            (decision,observed_op,op_state),_,_ = on
            assert observed_op==subject and op_state[2]=="failure"
            assert (on[2],ft[2])==("defer","failure_provider_switch")
            break
    else:
        raise ValueError("No differing recovery decision found")
    output = []
    for policy in policies:
        env = envs[policy]
        def event(kind):
            found, = [e for e in env.events if e["kind"]==kind]
            return found
        initial, release = event("initial_assignment"), event("release")
        assignment = event("same_provider_return" if policy==policies[0] else "failure_provider_switch")
        first_service = next(e for e in env.events if e["kind"]=="service" and e["epoch"]>=decision)
        assert first_service["provider"]==assignment["provider"]
        order = env.orders[subject[0]]
        assert order.completed and order.completion_time==event("finish")["epoch"]
        output.append(dict(policy=policy,scale="small",scenario="normal",family="myopic",master_seed=seed,
                           source_task_sha256=engine.signature(tasks[policy]),
                           order_id=subject[0],operation_number=subject[1]+1,arrival_epoch=order.arrival,
                           due_epoch=order.due,initial_provider=initial["provider"],
                           initial_assignment_epoch=initial["epoch"],failure_epoch=release["epoch"],
                           original_work=release["work"],processed_before_failure=release["processed"],
                           remaining_at_failure=release["remaining"],decision_epoch=decision,
                           decision_event=on[2] if policy==policies[0] else ft[2],
                           assigned_provider=assignment["provider"],assignment_epoch=assignment["epoch"],
                           setup_work=assignment["setup"],repeated_work=assignment["repeated"],
                           remaining_at_queue_entry=assignment["remaining"],first_service_epoch=first_service["epoch"],
                           order_completion_epoch=order.completion_time,tardiness_epochs=max(0,order.completion_time-order.due)))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen",type=Path,help="Extracted V4 root containing v20_engine.py")
    parser.add_argument("output",type=Path)
    parser.add_argument("--package-root",type=Path,default=Path(__file__).resolve().parent.parent,
                        help="Directory containing observation_and_seed_analyses")
    args = parser.parse_args()
    root = args.frozen.resolve()
    folder = args.package_root/"observation_and_seed_analyses"
    args.output.mkdir(parents=True,exist_ok=True)
    for name,data in [("s25_s26_interval_comparison.csv",interval_comparison(root,folder/"analysis")),
                      ("proactive_slot_denominators.csv",slot_counts(folder)),
                      ("matched_order_trace.csv",paired_trace(root))]:
        write_csv(args.output/name,data)
        print(f"{name}: {len(data)} rows")


if __name__=="__main__":
    main()
