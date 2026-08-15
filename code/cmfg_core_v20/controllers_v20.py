"""Transparent V20 controller families.

The controllers are instruments for scientific identification, not algorithmic
contributions. Matched-capability inference holds one parameter vector fixed
within each family x scale while changing only action permissions.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple
import itertools, math
from .information_boundary import InformationBoundaryAdapter

CAPABILITIES = {
    "static_matched": dict(failure=False, proactive=False, backup_mode="disabled", frozen=True),
    "online_assignment": dict(failure=False, proactive=False, backup_mode="disabled", frozen=False),
    "failure_recomposition": dict(failure=True, proactive=False, backup_mode="disabled", frozen=False),
    "proactive_recomposition": dict(failure=True, proactive=True, backup_mode="disabled", frozen=False),
    "backup_overflow": dict(failure=True, proactive=True, backup_mode="overflow_only", frozen=False),
    "backup_transfer": dict(failure=True, proactive=True, backup_mode="transfer_only", frozen=False),
    "backup_combined": dict(failure=True, proactive=True, backup_mode="combined", frozen=False),
}
DEFAULT = dict(w_cost=.25,w_delay=.30,w_risk=.25,w_util=.10,w_migration=.20,
               w_future=.15,w_slack=.25,net_gain_threshold=0.0,
               risk_threshold=0.0,hysteresis=0.0,plan_ops=3.0)

@dataclass
class V20ControllerPolicy:
    family: str
    capability: str
    information_boundary: str = "current_observation"
    params: Dict[str,float] = field(default_factory=dict)

    def __post_init__(self):
        if self.family not in {"myopic","reliability_slack","bounded_assignment_search"}:
            raise ValueError(self.family)
        if self.capability not in CAPABILITIES: raise ValueError(self.capability)
        self.permissions=CAPABILITIES[self.capability]
        self.params={**DEFAULT,**{k:float(v) for k,v in self.params.items()}}
        self.adapter=InformationBoundaryAdapter(self.information_boundary)
        self._frozen_provider_rows = None

    @staticmethod
    def _row(view,provider_id):
        return next(r for r in view["providers"] if int(r["provider_id"])==int(provider_id))

    def _features(self,env,view,op,action,extra_load=None):
        extra_load=extra_load or {}
        candidates=env._provider_candidates(int(op["service_type"]))
        if action==env.ACTION_BACKUP:
            cap=float(env.config["backup"]["capacity"]);cost=float(env.config["backup"]["cost"])
            util=0.0;rel=float(env.config["backup"]["base_reliability"]);health=float(env.config["backup"]["initial_health"]);variance=0.0
            workload=sum(x.remaining for x in env.backup_queues[int(op["service_type"])]);pid=-(int(op["service_type"])+1)
        else:
            p=candidates[action];row=self._row(view,p.id);pid=p.id
            cap=max(float(row.get("capacity",p.capacity)),1e-9);cost=float(row.get("base_cost",p.base_cost));util=float(row.get("utilization",0.0))
            rel=float(row.get("reliability_estimate") or p.base_reliability);health=float(row.get("belief_health_mean",.9));variance=float(row.get("belief_health_variance",.08));workload=float(row.get("workload",p.workload))
        workload += float(extra_load.get(pid,0.0))
        target=op.get("assigned_provider") if op.get("assigned_provider") is not None else op.get("previous_provider")
        migration=float(target is not None and int(target)!=int(pid))
        current=env._focal_operation();processed=0.0 if current is None else max(0.0,float(current.processed_since_assignment))
        added=migration*(float(env.config["reconfiguration"]["migration_setup_work"])+float(env.config["reconfiguration"]["migration_partial_loss_fraction"])*processed)
        processing=float(op["remaining"])+added; completion=float(env.time)+workload/cap+processing/cap
        due=float(env._focal_operation().due if env._focal_operation() is not None else env.time+op.get("slack",0.0))
        delay=max(0.0,completion-due);slack=due-float(env.time)-workload/cap-processing/cap
        risk=(1-rel)+variance+max(0.0,.67-health);financial=cost*processing
        return dict(financial=financial,delay=delay,risk=risk,util=util,migration=migration,slack=slack,future=(workload+processing)/cap,processing=processing,pid=pid)

    def _scalar(self,f):
        q=self.params
        if self.family=="myopic":
            return q["w_cost"]*f["financial"]+q["w_delay"]*f["delay"]+q["w_risk"]*f["risk"]+q["w_util"]*f["util"]+(q["w_migration"]+q["hysteresis"])*f["migration"]
        if self.family=="reliability_slack":
            sp=max(0.0,-f["slack"])+1.0/max(1.0,f["slack"]+2.0)
            return .55*q["w_risk"]*f["risk"]+q["w_slack"]*sp+.35*q["w_delay"]*f["delay"]+.25*q["w_cost"]*f["financial"]+q["w_util"]*f["util"]+(q["w_migration"]+q["hysteresis"])*f["migration"]
        return q["w_cost"]*f["financial"]+q["w_delay"]*f["delay"]+q["w_risk"]*f["risk"]+q["w_future"]*f["future"]+q["w_util"]*f["util"]+(q["w_migration"]+q["hysteresis"])*f["migration"]

    def _allowed(self,env,op,physical_mask):
        allowed=list(physical_mask)
        if self.permissions["backup_mode"] == "disabled": allowed[env.ACTION_BACKUP]=False
        candidates=env._provider_candidates(int(op["service_type"]));target=op.get("assigned_provider") if op.get("assigned_provider") is not None else op.get("previous_provider")
        current=[i for i,p in enumerate(candidates) if target is not None and p.id==int(target)]
        reason=str(op.get("review_reason","initial"))
        if target is not None:
            permit=(reason=="failure" and self.permissions["failure"]) or (reason=="proactive" and self.permissions["proactive"])
            if not permit:
                for i in range(min(4,len(candidates))):
                    if i not in current: allowed[i]=False
                allowed[env.ACTION_BACKUP]=False
        provider_actions=[a for a in range(min(4,len(candidates))) if allowed[a]]
        if provider_actions or allowed[env.ACTION_BACKUP]: allowed[env.ACTION_DEFER]=False
        feasible=[a for a,ok in enumerate(allowed) if ok]
        return feasible,current,reason

    def _bounded_search(self,env,view,op,feasible):
        # Deterministic bounded assignment optimization over the focal operation
        # and up to two additional ready operations. It uses no future event tape.
        future=[]
        for x in list(env.ready):
            if x.order_id==op["order_id"] and x.op_index==op["op_index"]: continue
            future.append({"order_id":x.order_id,"op_index":x.op_index,"service_type":x.service_type,"remaining":x.remaining,"slack":x.due-env.time,"assigned_provider":x.assigned_provider,"previous_provider":x.previous_provider,"review_reason":x.review_reason})
            if len(future)>=max(0,int(self.params.get("plan_ops",3))-1): break
        ops=[op]+future
        action_sets=[feasible]
        for x in future:
            acts=list(range(len(env._provider_candidates(int(x["service_type"])))))
            if self.permissions["backup_mode"] != "disabled" and env.action_mask(view)[env.ACTION_BACKUP]: acts.append(env.ACTION_BACKUP)
            action_sets.append(acts)
        best=(math.inf,feasible[0])
        for combo in itertools.product(*action_sets):
            extra={};total=0.0;valid=True
            for x,a in zip(ops,combo):
                try: f=self._features(env,view,x,a,extra)
                except Exception: valid=False;break
                total += self._scalar(f); extra[f["pid"]]=extra.get(f["pid"],0.0)+f["processing"]
            if valid and total<best[0]: best=(total,combo[0])
        return best[1]

    def choose(self,env,observation,physical_mask):
        op=observation.get("current_operation")
        if op is None:return env.ACTION_DEFER
        view=self.adapter.transform(env,observation)
        if self.permissions.get("frozen", False):
            import copy
            if self._frozen_provider_rows is None:
                self._frozen_provider_rows = copy.deepcopy(view.get("providers", []))
            view["providers"] = copy.deepcopy(self._frozen_provider_rows)
        feasible,current,reason=self._allowed(env,op,physical_mask)
        if not feasible:
            if physical_mask[env.ACTION_DEFER]:return env.ACTION_DEFER
            raise RuntimeError("No feasible controller action")
        scored=[a for a in feasible if a!=env.ACTION_DEFER]
        if not scored:return env.ACTION_DEFER
        if self.family=="bounded_assignment_search": chosen=self._bounded_search(env,view,op,scored)
        else: chosen=min(scored,key=lambda a:self._scalar(self._features(env,view,op,a)))
        if reason=="proactive" and current and chosen not in current:
            cur=current[0];cur_score=self._scalar(self._features(env,view,op,cur));new_score=self._scalar(self._features(env,view,op,chosen))
            row=self._row(view,env._provider_candidates(int(op["service_type"]))[cur].id)
            rel=float(row.get("reliability_estimate") or .98);risk=(1-rel)+float(row.get("belief_health_variance",.08))+max(0.0,.67-float(row.get("belief_health_mean",.9)))
            if risk<self.params["risk_threshold"] or cur_score-new_score<self.params["net_gain_threshold"]: chosen=cur
        return chosen
