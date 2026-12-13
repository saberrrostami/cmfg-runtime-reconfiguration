"""Verify the illustrative interruption in Section 2.4 against the frozen implementation."""
from argparse import ArgumentParser
import csv
import json
import math
from pathlib import Path
import sys


def trace(frozen):
    sys.path.insert(0,str(frozen))
    import v20_engine as engine
    from cmfg_core_v20.pomdp_env import Operation, Order

    source = frozen/"tasks_v20/CORE_MATCHED.jsonl"
    modes = {"online_assignment","failure_recomposition"}
    tasks = [
        row for line in source.read_text(encoding="utf-8").splitlines()
        if (row:=json.loads(line))["seed"]==20213 and row["family"]=="myopic"
        and row["scale"]=="small" and row["regime"]=="normal" and row["capability"] in modes
    ]
    assert {t["capability"] for t in tasks}==modes and len(tasks)==2
    result = []
    for task in tasks:
        mode = task["capability"]
        c = engine.cfg_for(task)
        env = engine.POMDPCMFGEnv(
            c, scenario=task["regime"], scale=task["scale"],
            seed=engine.physical_seed(task["scale"],task["regime"],task["seed"]),
            observability="base", model_mismatch=float(c["decision_process"]["model_mismatch"]),
            decisions_per_epoch=int(c["decision_process"]["decisions_per_epoch"]),
            review_trigger_mode=task["review_trigger_mode"], backup_assignment_mode="disabled",
        )
        policy = engine.build_policy(task)
        env.ready.clear()
        env.orders.clear()
        env.arrival_horizon = 0  # Isolate a single order in this constructed example.
        a,b = env._provider_candidates(1)
        pred = Operation(100,0,0,1.0,0.0,12,True,cumulative_productive_work=1.0)
        op = Operation(100,1,1,5.0,3.0,12,True,assigned_provider=a.id,
                       processed_since_assignment=2.0,cumulative_productive_work=2.0)
        succ = Operation(100,2,2,1.0,1.0,12,True)
        env.orders[100] = Order(100,0,12,[pred,op,succ])
        a.queue.append(op)
        a.workload=op.remaining
        env._trigger_failure(a,duration=4,source="scheduled")
        obs = env.observe()
        mask = env.action_mask(obs)
        assert env.ready[0]==op and op.previous_provider==a.id and op.assigned_provider is None
        assert pred.remaining==0.0 and op.remaining==3.0
        action = policy.choose(env,obs,mask)
        if mode=="online_assignment":
            assert action==env.ACTION_DEFER
            _,_,_,info=env.step(action)
            assert info["event"]=="defer" and op in env.ready and op.remaining==3.0
            assert op.next_decision_time==env.time and op.previous_provider==a.id and op.assigned_provider is None
            a.available=True  # Observe the next eligible decision after A has repaired.
            a.recovery_remaining=0
            obs=env.observe()
            mask=env.action_mask(obs)
            action=policy.choose(env,obs,mask)
            assert env._provider_candidates(op.service_type)[action]==a
            expected,event_name=3.0,"same_provider_return"
        else:
            assert env._provider_candidates(op.service_type)[action]==b
            expected,event_name=3.59,"failure_provider_switch"
        target=env._provider_candidates(op.service_type)[action]
        # Record the assignment before physical processing advances the clock.
        _,event=env._assign_provider(op,target)
        assert event==event_name and math.isclose(op.remaining,expected,abs_tol=1e-12)
        assert pred.remaining==0.0 and succ.remaining==1.0
        result.append(dict(configuration=mode,destination="A" if target==a else "B",
                           deferred=int(mode=="online_assignment"),assignment_event=event,
                           work_when_released=3.0,work_when_assigned=op.remaining,
                           repeated_work=op.repeated_work_added))
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("frozen",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    data = trace(args.frozen.resolve())
    with args.output.open("w",encoding="utf-8",newline="") as file:
        writer=csv.DictWriter(file,data[0].keys())
        writer.writeheader()
        writer.writerows(data)
    print("Constructed Online and Failure-triggered traces match the manuscript.")


if __name__=="__main__":
    main()
