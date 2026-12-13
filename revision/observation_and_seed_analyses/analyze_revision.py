"""Reproduce the seed-block intervals, controller-selection checks and revision summaries."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np

EVENT_ENDPOINTS = (
    "cost_per_completed_work_unit", "completion_fraction",
    "horizon_censored_all_order_tardiness", "on_time_fulfillment_fraction",
)
DIAGNOSTIC_METRICS = (
    "completion_fraction", "horizon_censored_all_order_tardiness",
    "cost_per_completed_work_unit", "remaining_work_per_arrived_order",
    "mean_backlog", "repeated_work_per_arrived_order",
    "provider_switches_per_100_orders", "backup_transfers",
)
DISPLAY_METRICS = ("completion_fraction", "remaining_work_per_arrived_order",
                   "horizon_censored_all_order_tardiness", "cost_per_completed_work_unit")
TASK = ("family", "scale", "regime", "seed")
FAMILIES = ("myopic", "reliability_slack", "bounded_assignment_search")
BOOTSTRAP_DRAWS = 20000
BOOTSTRAP_SEED = 20260727

def read(path):
    with open(path, newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))

def write(path, rows):
    assert rows
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, "w", newline="", encoding="utf-8") as file:
        w = csv.DictWriter(file, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def unique(rows, keys):
    result = {tuple(r[k] for k in keys): r for r in rows}
    assert len(result) == len(rows), keys
    return result

def seed_interval(values, ix):
    vector = np.array(values, dtype=float)
    a, b = np.quantile(vector[ix].mean(axis=1), [.025, .975])
    return float(vector.mean()), float(a), float(b)

def paired_blocks(rows_a, rows_b, keys, metrics):
    pair_a = unique(rows_a, keys)
    pair_b = unique(rows_b, keys)
    assert pair_a.keys() == pair_b.keys() and pair_a
    for key in sorted(pair_a):
        one, two = pair_a[key], pair_b[key]
        yield {**dict(zip(keys, key)), **{k: float(two[k]) - float(one[k]) for k in metrics}}

def summarize_diagnostic(pairs, axes, description, draw, metrics, out_rows):
    expected_cells = {"pooled_focal_cells": 12, "cell": 3, "family": 4}
    for scope, group_dims in [("pooled_focal_cells", []), ("cell", ["scale", "regime"]), ("family", ["family"])]:
        keys = axes + group_dims
        by_group = defaultdict(list)
        for row in pairs:
            by_group[tuple(row[k] for k in keys)].append(row)
        for g, group in sorted(by_group.items()):
            by_seed = defaultdict(list)
            for row in group:
                by_seed[int(row["seed"])].append(row)
            assert len(by_seed) == 10 and {len(v) for v in by_seed.values()} == {expected_cells[scope]}
            for metric in metrics:
                per_seed = [np.mean([r[metric] for r in by_seed[k]]) for k in sorted(by_seed)]
                mean, low, high = seed_interval(per_seed, draw)
                out_rows.append({
                    **description, **dict(zip(keys, g)), "metric": metric, "scope": scope,
                    "n_paired_units": len(group), "n_master_seeds": len(by_seed),
                    "mean_effect": mean, "ci_low": low, "ci_high": high,
                })

def cluster_diagnostics(frozen, out):
    raw = frozen / "data/v20_stage1"
    old = frozen / "results/v20_stage1"
    clearance = read(raw / "CLEARANCE_SENSITIVITY.csv")
    transfer = read(raw / "TRANSFER_SENSITIVITY.csv")
    clear_seeds = sorted({int(row["seed"]) for row in clearance})
    transfer_seeds = sorted({int(row["seed"]) for row in transfer})
    assert len(clearance) == 1080 and len(transfer) == 840
    assert len(clear_seeds) == len(transfer_seeds) == 10 and not (set(clear_seeds) & set(transfer_seeds))
    gen = np.random.default_rng(BOOTSTRAP_SEED)
    clear_draw, transfer_draw = gen.integers(10, size=(BOOTSTRAP_DRAWS, 10)), gen.integers(10, size=(BOOTSTRAP_DRAWS, 10))
    clear_rows = []
    for contrast, a, b in (
        ("failure_minus_online", "online_assignment", "failure_recomposition"),
        ("transfer_minus_online", "online_assignment", "backup_transfer"),
        ("transfer_minus_failure", "failure_recomposition", "backup_transfer"),
    ):
        keys = TASK + ("clearance_level", "total_horizon", "arrival_horizon")
        pairs = list(paired_blocks([r for r in clearance if r["capability"] == a],
                                  [r for r in clearance if r["capability"] == b], keys, DIAGNOSTIC_METRICS))
        assert len(pairs) == 360
        summarize_diagnostic(pairs, ["clearance_level"], {"comparison": contrast, "policy_A": a, "policy_B": b},
                             clear_draw, DIAGNOSTIC_METRICS, clear_rows)
    trans_rows = []
    ref = [r for r in transfer if r["stress_id"] == "baseline"]
    for stress in sorted({r["stress_id"] for r in transfer} - {"baseline"}):
        pairs = list(paired_blocks(ref, [r for r in transfer if r["stress_id"] == stress], TASK, DIAGNOSTIC_METRICS))
        assert len(pairs) == 120
        summarize_diagnostic(pairs, [], {"stress_id": stress, "reference": "baseline"},
                             transfer_draw, DIAGNOSTIC_METRICS, trans_rows)
    cases = [
        (clear_rows, "clearance_horizon_sensitivity_summary_v20.csv",
         ("comparison", "clearance_level", "scale", "regime", "family", "metric", "scope"),
         "cluster_clearance_intervals.csv"),
        (trans_rows, "transfer_parameter_sensitivity_summary_v20.csv",
         ("stress_id", "scale", "regime", "family", "metric", "scope"), "cluster_transfer_intervals.csv"),
    ]
    for fresh, archived_name, keys, outfile in cases:
        previous = unique(read(old / archived_name), keys)
        current = {tuple(row.get(k, "") for k in keys): row for row in fresh}
        assert len(fresh) == len(current) == len(previous) and current.keys() == previous.keys()
        for k,r in current.items():
            archived = previous[k]
            assert r["n_paired_units"] == int(archived["n_paired_units"])
            assert math.isclose(r["mean_effect"], float(archived["mean_effect"]), rel_tol=1e-10, abs_tol=1e-11), k
        write(out / outfile, fresh)
        print(f"{outfile}: {len(fresh)} verified point estimates and recomputed seed-block intervals")
    return {"draws": BOOTSTRAP_DRAWS, "rng_seed": BOOTSTRAP_SEED,
            "clearance_master_seeds": clear_seeds, "transfer_master_seeds": transfer_seeds}

def selection(frozen, out):
    raw = frozen / "data/v20_stage1"
    prev = frozen / "results/v20_stage1"
    fields = (
        "cost_per_completed_work_unit", "horizon_censored_all_order_tardiness", "on_time_rate_completed",
        "completion_fraction", "remaining_work_per_arrived_order", "provider_switches_per_100_orders",
        "repeated_work_per_arrived_order",
    )
    allowed_policies = {"static_matched", "online_assignment", "failure_recomposition", "proactive_recomposition"}
    phases = [
        ("planning", "C_PLAN.csv", "anchor_planning_rank_v20.csv", 36),
        ("validation", "C_VAL.csv", "anchor_validation_rank_v20.csv", 18),
    ]
    result = []
    best = {}
    seeds_by_stage = {}
    for phase, infile, reference, n_groups in phases:
        raw_rows = read(raw / infile)
        groups = defaultdict(list)
        seeds_by_stage[phase] = sorted({int(r["seed"]) for r in raw_rows})
        assert len(seeds_by_stage[phase]) == 4
        for row in raw_rows:
            groups[(row["family"], row["scale"], row["candidate_id"])].append(row)
        assert len(groups) == n_groups
        scores = unique(read(prev / reference), ("family", "scale", "candidate_id"))
        for k, group in sorted(groups.items()):
            assert len(group) == 64 and len(unique(group, ("capability","regime","seed"))) == 64
            assert {r["capability"] for r in group} == allowed_policies
            a,b,c,d,e,f,g = np.array([[float(r[key]) for key in fields] for r in group], dtype=float).mean(axis=0)
            dimensions = (np.clip(a/2.5, 0, 3), (np.clip(b/80, 0, 2)+np.clip(1-c, 0, 1))/2,
                          (np.clip(1-d, 0, 1)+np.clip(e/8, 0, 2))/2,
                          (np.clip(f/100, 0, 2)+np.clip(g/2, 0, 2))/2)
            loss = float(np.mean(dimensions))
            assert abs(loss-float(scores[k]["selection_loss"])) < 1e-12
            result.append(dict(phase=phase,family=k[0],scale=k[1],candidate_id=k[2],loss=loss))
            if phase == "validation" and (k[:2] not in best or loss < best[k[:2]][0]):
                best[k[:2]] = (loss,k[2])
    for r in result:
        if r["phase"] == "validation":
            r["selected"] = int(r["candidate_id"] == best[r["family"],r["scale"]][1])
    for row in read(raw/"CORE_MATCHED.csv"):
        assert row["anchor_candidate_id"] == best[row["family"],row["scale"]][1]
    write(out/"anchor_loss_recheck.csv", result)
    print("Planning and validation losses reproduced and the nine archived anchors verified.")
    return seeds_by_stage

def episode_key(row):
    return tuple(str(row[k]) for k in TASK)

def periodic(frozen, out, episodes):
    raw = frozen / "data/v20_stage1"
    old = read(raw/"CORE_MATCHED.csv")
    set_by_mode = {
        "static_matched": [r for r in old if r["capability"]=="static_matched"],
        "periodic_refresh_3": [r for r in episodes if r["mode"]=="periodic_refresh_3"],
        "online_assignment": [r for r in old if r["capability"]=="online_assignment"],
    }
    assert {len(s) for s in set_by_mode.values()} == {1080}
    assert all(len(unique(s,TASK))==1080 for s in set_by_mode.values())
    absolute = []
    cell_means = []
    for fam in FAMILIES:
        for mode, series in set_by_mode.items():
            subset = [r for r in series if r["family"] == fam]
            assert len(subset)==360
            absolute.append({"family": fam,"mode": mode, "n_episodes":len(subset),
                             **{m:float(np.mean([float(r[m]) for r in subset])) for m in EVENT_ENDPOINTS}})
            by_cell=defaultdict(list)
            for row in subset:
                by_cell[row["scale"],row["regime"]].append(row)
            assert len(by_cell)==12
            for (scale,regime), rows in sorted(by_cell.items()):
                assert len(rows)==30
                cell_means.append({"family":fam,"mode":mode,"scale":scale,"regime":regime,"n_episodes":len(rows),
                                   **{m:float(np.mean([float(r[m]) for r in rows])) for m in EVENT_ENDPOINTS}})
    gen = np.random.default_rng(BOOTSTRAP_SEED + 1)
    draws = gen.integers(30, size=(BOOTSTRAP_DRAWS,30))
    contrasts = []
    for a,b in (("static_matched","periodic_refresh_3"),("periodic_refresh_3","online_assignment")):
        d = list(paired_blocks(set_by_mode[a],set_by_mode[b],TASK,EVENT_ENDPOINTS))
        for fam in FAMILIES:
            by_seed=defaultdict(list)
            for row in d:
                if row["family"]==fam:
                    by_seed[int(row["seed"])].append(row)
            assert len(by_seed)==30 and {len(rows) for rows in by_seed.values()}=={12}
            for m in EVENT_ENDPOINTS:
                mus=[np.mean([r[m] for r in by_seed[seed]]) for seed in sorted(by_seed)]
                effect,lo,hi=seed_interval(mus,draws)
                contrasts.append(dict(family=fam,policy_A=a,policy_B=b,endpoint=m,n_master_seeds=30,
                                      effect=effect,ci_low=lo,ci_high=hi))
    write(out/"periodic_absolute_means.csv",absolute)
    write(out/"periodic_by_condition.csv",cell_means)
    write(out/"periodic_paired_effects.csv",contrasts)
    print("Periodic-refresh comparison: matched across all 30 holdout seeds, 12 conditions and three controller families.")

def slots(out, episodes):
    results = []
    audit_fields=("decision_count","initial","failure","proactive","proactive_keep","proactive_switch",
                  "review_epochs","review_epochs_full","review_epochs_full_pending","full_epochs","epochs")
    for mode in ("failure_replay","proactive_replay"):
        for fam in ("all", *FAMILIES):
            rows=[r for r in episodes if r["mode"]==mode and (fam=="all" or r["family"]==fam)]
            assert len(rows)==(1080 if fam=="all" else 360)
            c={k:sum(int(r[k]) for r in rows) for k in audit_fields}
            assert c["decision_count"]==c["initial"]+c["failure"]+c["proactive"]
            assert c["proactive"]==c["proactive_keep"]+c["proactive_switch"]
            assert c["review_epochs_full_pending"]<=c["review_epochs_full"]<=c["review_epochs"]
            results.append({
                "mode":mode,"family":fam,"n_episodes":len(rows),**c,
                "available_slots":3*c["epochs"], "used_fraction":c["decision_count"]/(3*c["epochs"]),
                "initial_share":c["initial"]/c["decision_count"],
                "failure_share":c["failure"]/c["decision_count"],
                "review_share":c["proactive"]/c["decision_count"],
                "keep_share_of_reviews":c["proactive_keep"]/c["proactive"],
                "full_with_pending_share_of_review_epochs":c["review_epochs_full_pending"]/c["review_epochs"],
            })
    write(out/"decision_slot_summary.csv",results)
    print("Decision slots and KEEP counts checked against the replayed policy audit.")

def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("frozen",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--episodes",type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    metadata=cluster_diagnostics(args.frozen,args.output)
    metadata.update(selection(args.frozen,args.output))
    if args.episodes:
        episode_rows=read(args.episodes)
        assert len(episode_rows)==3276
        counts=Counter(r["mode"] for r in episode_rows)
        assert counts=={"periodic_refresh_3":1080,"failure_replay":1080,"proactive_replay":1080,"refresh_1_control":36}
        periodic(args.frozen,args.output,episode_rows)
        slots(args.output,episode_rows)
        metadata["run_counts"]=counts
    (args.output/"analysis_design.json").write_text(json.dumps(metadata,indent=2,sort_keys=True),encoding="utf-8")

if __name__=="__main__":
    main()
