"""Verify benchmark scopes, destination profiles, activation-price effects and archive run counts."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np

from replay_audits import (
    CHECK, EPISODE_KEYS, OUTCOMES, PHYSICAL, PRICE_CASES, digest, read_csv, read_rows,
)

FAMILIES = ("myopic", "reliability_slack", "bounded_assignment_search")
METHODS = ("static_matched", "online_assignment")
SETTINGS = ("small","large")
SHOCKS = ("demand_shock","compound")


def export(path, rows):
    assert rows and all(row.keys()==rows[0].keys() for row in rows),path
    with path.open("w",newline="",encoding="utf-8") as file:
        writer=csv.DictWriter(file,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def means(rows):
    return {m:float(np.mean([float(r[m]) for r in rows])) for m in OUTCOMES}


def similar(actual,reference,fields):
    for metric in fields:
        assert math.isclose(float(actual[metric]),float(reference[metric]),abs_tol=1e-10,rel_tol=1e-10), (
            metric,actual[metric],reference[metric]
        )


def verified_rows(frozen, source):
    data=read_csv(frozen/"data/v20_stage1"/(source+".csv"))
    tasks=read_rows(frozen/"tasks_v20"/(source+".jsonl"))
    stored={x["task_signature_sha256"]:x for x in data}
    assert len(stored)==len(data)==len(tasks) and {x["status"] for x in data}=={"PASS"}
    assert set(stored)=={digest(row) for row in tasks}
    return data,tasks


def benchmark(frozen,out):
    core=read_csv(frozen/"data/v20_stage1/CORE_MATCHED.csv")
    static,static_tasks=verified_rows(frozen,"STATIC_TEST")
    references={r["method"]:r for r in read_csv(frozen/"results/v20_stage1/engineered_static_absolute_means_v20.csv")}
    subsets={policy:[r for r in static if r["method"]==policy] for policy in references}
    rows=[]
    for policy in ("static|equal","static|capacity_balanced","static|reliability_capacity"):
        subset=subsets[policy]
        scope="Medium" if policy=="static|equal" else "Small, Medium, and Large"
        n=120 if policy=="static|equal" else 360
        assert len(subset)==n
        assert len({(r["scale"],r["regime"],r["seed"]) for r in subset})==n
        assert {r["scale"] for r in subset}==({"medium"} if n==120 else {"small","medium","large"})
        share=means(subset)
        similar(share,references[policy],OUTCOMES)
        rows.append({"policy":policy,"family":"engineered","scale_scope":scope,"n_episodes":n,**share})
    equal=subsets["static|equal"]
    equal_tasks=[task for task in static_tasks if task["method"]=="static|equal"]
    assert len(equal_tasks)==120 and {task["scale"] for task in equal_tasks}=={"medium"}
    for task in equal_tasks:
        assert task["static_plan"]["mode"]=="optimized_shares"
        shares=task["static_plan"]["provider_shares"]
        assert len(shares)==3 and all(math.isclose(float(x),1/3,abs_tol=1e-12) for x in shares),shares
    keys=lambda row:(row["scale"],row["regime"],row["seed"])
    reference={keys(r):r for r in equal}
    for family in FAMILIES:
        for policy in METHODS:
            subset=[r for r in core if r["family"]==family and r["capability"]==policy and keys(r) in reference]
            assert len(subset)==len(reference)==120 and {keys(r) for r in subset}==set(reference)
            for r in subset:
                assert r["arrived_orders"]==reference[keys(r)]["arrived_orders"]
            rows.append({"policy":policy,"family":family,"scale_scope":"Medium","n_episodes":120,**means(subset)})
    export(out/"benchmark_absolute_means.csv",rows)
    print("Engineered equal-share values verified and matched to six Medium comparator rows.")


def provenance(frozen,out):
    robustness,robustness_tasks=verified_rows(frozen,"ROBUSTNESS")
    transfer,transfer_tasks=verified_rows(frozen,"TRANSFER_SENSITIVITY")
    clearance,clearance_tasks=verified_rows(frozen,"CLEARANCE_SENSITIVITY")
    robustness_seeds=set(r["seed"] for r in robustness)
    assert len(robustness_seeds)==10 and {r["seed"] for r in transfer}==robustness_seeds
    clearance_seeds=set(r["seed"] for r in clearance)
    protocol=json.loads((frozen/"results/v20_stage1/V20_FROZEN_PROTOCOL.json").read_text(encoding="utf-8"))
    settings=json.loads((frozen/"code/cmfg_core_v20/config_v20.json").read_text(encoding="utf-8"))
    assert clearance_seeds=={str(n) for n in protocol["fresh_test_seeds"][:10]}
    assert robustness_seeds=={str(n) for n in settings["validation_v20"]["robustness_test_seeds"]}
    assert not (robustness_seeds & clearance_seeds)
    counts=Counter(r["point_id"] for r in robustness)
    assert len(counts)==8 and set(counts.values())=={70}
    assert {r["family"] for r in robustness}=={"reliability_slack"}
    assert len({r["capability"] for r in robustness})==7
    assert len(Counter(r["stress_id"] for r in transfer))==7
    assert {r["capability"] for r in transfer}=={"backup_transfer"} and len(transfer)==840
    assert {r["family"] for r in transfer}==set(FAMILIES) and len({(r["scale"],r["regime"]) for r in transfer})==4
    assert len(clearance)==1080 and len({r["clearance_level"] for r in clearance})==3
    assert {r["capability"] for r in clearance}=={"online_assignment","failure_recomposition","backup_transfer"}
    introductions=[
        ("ROBUSTNESS",robustness,robustness_tasks,"8 stress points × 7 policies × 1 family × 10 robustness seeds"),
        ("TRANSFER_SENSITIVITY",transfer,transfer_tasks,
         "7 settings × 4 focal conditions × 3 families × 10 robustness seeds"),
        ("CLEARANCE_SENSITIVITY",clearance,clearance_tasks,
         "3 horizons × 4 focal conditions × 3 policies × 3 families × 10 primary holdout seeds"),
    ]
    results=[]
    for kind,events,tasks,design in introductions:
        rhos=sorted({int(r["seed"]) for r in events})
        results.append({
            "dataset":kind,"rows":len(events),"distinct_task_hashes":len(tasks),
            "master_seed_min":rhos[0],"master_seed_max":rhos[-1],
            "master_seeds":" ".join(map(str,rhos)),
            "origin":" ".join(sorted({r["evidence_origin"] for r in events})),"design":design,
        })
    export(out/"diagnostic_provenance.csv",results)
    print("The 560, 840, and 1,080 run counts, task hashes, and seed relationships were verified.")


def quantify_transfers(replays,out):
    transfer_rows=[r for r in replays if r["group"]=="destination"]
    assert len(transfer_rows)==len({r["task_signature_sha256"] for r in transfer_rows})==360
    events=[]
    grouped=defaultdict(list)
    ep_count=Counter()
    for r in sorted(transfer_rows,key=lambda q:tuple(q[k] for k in EPISODE_KEYS)):
        conditions=(r["scale"],r["regime"])
        ep_count[conditions,"pooled"]+=1
        ep_count[conditions,r["family"]]+=1
        assert len(r["transfers"])==r["failure_provider_switches"]
        for row in r["transfers"]:
            group={k:r[k] for k in EPISODE_KEYS}
            e={**group,"task_signature_sha256":r["task_signature_sha256"],**row}
            events.append(e)
            grouped[conditions,"pooled"].append(e)
            grouped[conditions,r["family"]].append(e)
    export(out/"receiving_provider_events.csv",events)
    summary=[]
    for scale in SETTINGS:
        for regime in SHOCKS:
            cell=scale,regime
            for family in ("pooled",*FAMILIES):
                group=grouped[cell,family]
                n=ep_count[cell,family]
                assert n==(90 if family=="pooled" else 30)
                starts=[int(r["delay_to_first_work_epochs"]) for r in group if r["destination_status"]=="started"]
                outcomes=Counter(r["destination_status"] for r in group)
                assert starts and len(starts)==outcomes["started"]
                summary.append({
                    "scale":scale,"regime":regime,"family":family,"n_replayed_episodes":n,
                    "n_transfers":len(group),"n_received_work":len(starts),
                    "n_released_before_start":outcomes["released_before_start"],
                    "n_horizon_before_start":outcomes["horizon_before_start"],
                    "n_without_start":len(group)-len(starts),"share_without_start":1-len(starts)/len(group),
                    "prior_utilization_median":float(np.median([r["receiver_prior_epoch_utilization"] for r in group])),
                    "queue_work_ahead_median":float(np.median([r["queue_work_ahead"] for r in group])),
                    "queue_work_ahead_p90":float(np.quantile([r["queue_work_ahead"] for r in group],.9)),
                    "share_zero_one_epoch_spare":sum(r["one_epoch_spare_work"]==0 for r in group)/len(group),
                    "median_wait_epochs":float(np.median(starts)),
                    "p90_wait_epochs":float(np.quantile(starts,.9)),
                    "mean_setup_work":float(np.mean([r["setup_work"] for r in group])),
                    "mean_repeated_work":float(np.mean([r["repeated_work"] for r in group])),
                })
    export(out/"receiving_provider_summary.csv",summary)
    print(f"Recorded {len(events)} switches across all 360 focal Failure-triggered replays.")


def quantify_price(frozen,replays,out):
    price=[r for r in replays if r["group"]=="price"]
    triplets=defaultdict(dict)
    assert len(price)==360
    for r in price:
        key=tuple(r[k] for k in EPISODE_KEYS)
        assert r["stress_id"] not in triplets[key]
        triplets[key][r["stress_id"]]=r
    assert len(triplets)==120
    task_path=frozen/"tasks_v20/TRANSFER_SENSITIVITY.jsonl"
    tasks={digest(t):t for t in read_rows(task_path) if t["stress_id"] in PRICE_CASES}
    verify_fields=PHYSICAL+OUTCOMES[1:]
    results=[]
    for key,cases in sorted(triplets.items()):
        assert cases.keys()==PRICE_CASES
        baseline=cases["baseline"]
        assert math.isclose(baseline["activation_price"],.90,rel_tol=1e-12)
        base_task=tasks[baseline["task_signature_sha256"]]
        for condition,mult in (("activation_cost_50pct",.5),("activation_cost_200pct",2.0)):
            row=cases[condition]
            task=tasks[row["task_signature_sha256"]]
            activated=row["backup_activations"]
            assert {k:v for k,v in task.items() if k not in ("stress_id","overrides")}=={
                k:v for k,v in base_task.items() if k not in ("stress_id","overrides")}
            assert task["overrides"]=={**base_task.get("overrides",{}),"backup.activation_cost":row["activation_price"]}
            assert math.isclose(row["activation_price"],baseline["activation_price"]*mult,rel_tol=1e-12)
            assert row["physical_audit_sha256"]==baseline["physical_audit_sha256"],key
            assert all(row[field]==baseline[field] for field in verify_fields)
            delta=float(row["total_cost"])-float(baseline["total_cost"])
            predicted=activated*(row["activation_price"]-baseline["activation_price"])
            assert math.isclose(delta,predicted,rel_tol=1e-10,abs_tol=1e-10)
            results.append({
                **dict(zip(EPISODE_KEYS,key)),"stress_id":condition,
                "baseline_activation_price":baseline["activation_price"],"stress_activation_price":row["activation_price"],
                "activations":activated,"observed_cost_change":delta,"implied_change_from_price":predicted,
                "paired_trace_sha256":row["physical_audit_sha256"],"physical_metrics_equal":True,
                "cost_per_completed_work_change":row[OUTCOMES[0]]-baseline[OUTCOMES[0]],
            })
    export(out/"activation_price_verification.csv",results)
    print("All 120 matched price triplets reproduced identical recorded decisions, trajectories, and service metrics.")


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("frozen",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--replays",type=Path)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    benchmark(args.frozen,args.output)
    provenance(args.frozen,args.output)
    if args.replays:
        replay=read_rows(args.replays)
        assert len(replay)==720 and len({r["task_signature_sha256"] for r in replay})==720
        summary=[{k:v for k,v in r.items() if k!="transfers"} for r in replay]
        for row in summary:
            for k in ("stress_id","activation_price","physical_audit_sha256"):
                row.setdefault(k,"")
        export(args.output/"audited_episode_summaries.csv",
               sorted(summary,key=lambda row:(row["group"],row["task_signature_sha256"])))
        quantify_transfers(replay,args.output)
        quantify_price(args.frozen,replay,args.output)


if __name__=="__main__":
    main()
