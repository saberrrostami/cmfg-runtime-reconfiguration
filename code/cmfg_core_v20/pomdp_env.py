"""Partially observable cloud-manufacturing service-composition environment.

Key validity corrections relative to the legacy implementation:
- hash-indexed, call-order-invariant common random numbers;
- configurable multiple decisions per physical epoch;
- an arrival-free clearance window;
- actual processed-work cost accounting (Keep has no duplicate execution cost);
- terminal penalties normalized exactly once;
- forced idle carries no Defer penalty;
- observable-only proactive-review opportunities;
- one belief prediction/update per provider per physical epoch;
- explicit provider-switch, backup-transfer, and same-provider-return counters.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional
import copy
import json
import math
import random
from pathlib import Path
import numpy as np

try:
    from .belief import BeliefTracker
    from .random_field import IndexedRandomField
except ImportError:  # direct-script compatibility
    from belief import BeliefTracker
    from random_field import IndexedRandomField


@dataclass
class Operation:
    order_id: int
    op_index: int
    service_type: int
    work: float
    remaining: float
    due: int
    interruptible: bool
    assigned_provider: Optional[int] = None
    previous_provider: Optional[int] = None
    static_provider_id: Optional[int] = None
    migrations: int = 0
    deferrals: int = 0
    cooldown: int = 0
    backup: bool = False
    next_decision_time: int = 0
    review_reason: str = "initial"
    backup_ready_time: int = 0
    processed_since_assignment: float = 0.0
    cumulative_productive_work: float = 0.0
    repeated_work_added: float = 0.0


@dataclass
class Order:
    id: int
    arrival: int
    due: int
    operations: List[Operation]
    completed: bool = False
    completion_time: Optional[int] = None


@dataclass
class Provider:
    id: int
    service_type: int
    local_index: int
    capacity: float
    base_cost: float
    base_reliability: float
    stress_sensitivity: float
    true_health: float = 0.94
    nominal_health: float = 0.955
    workload: float = 0.0
    utilization: float = 0.0
    available: bool = True
    recovery_remaining: int = 0
    queue: List[Operation] = field(default_factory=list)
    assignment_hist: deque = field(default_factory=lambda: deque(maxlen=10))
    utilization_hist: deque = field(default_factory=lambda: deque(maxlen=10))
    recent_failures: deque = field(default_factory=lambda: deque(maxlen=10))
    measurement_history: deque = field(default_factory=lambda: deque(maxlen=8))
    assigned_work_step: float = 0.0
    migration_in_work_step: float = 0.0
    last_failure_intensity: float = 0.0
    last_failure_probability: float = 0.0


@dataclass
class BackupPool:
    service_type: int
    capacity: float
    unit_cost: float
    base_reliability: float
    true_health: float
    nominal_health: float
    available: bool = True
    recovery_remaining: int = 0
    queue: List[Operation] = field(default_factory=list)
    utilization: float = 0.0
    processed_step: float = 0.0
    last_failure_probability: float = 0.0
    failure_events: int = 0


class POMDPCMFGEnv:
    ACTION_PROVIDER_0 = 0
    ACTION_PROVIDER_1 = 1
    ACTION_PROVIDER_2 = 2
    ACTION_PROVIDER_3 = 3
    ACTION_DEFER = 4
    ACTION_BACKUP = 5

    def __init__(self, config: Dict[str, Any], scenario: str = "compound",
                 scale: str = "medium", seed: int = 0,
                 observability: str = "base", model_mismatch: float = 0.0,
                 decisions_per_epoch: Optional[int] = None,
                 waiting_mode: Optional[str] = None,
                 review_trigger_mode: Optional[str] = None,
                 review_risk_callback: Optional[Any] = None,
                 static_plan: Optional[Dict[str, Any]] = None,
                 backup_assignment_mode: Optional[str] = None):
        if scenario not in config["scenarios"]:
            raise ValueError(f"Unknown scenario: {scenario}")
        if scale not in config["scales"]:
            raise ValueError(f"Unknown scale: {scale}")
        if observability not in {"full", "low_noise", "base", "high_noise"}:
            raise ValueError(f"Unknown observability level: {observability}")
        self.config = copy.deepcopy(config)
        self.scenario = scenario
        self.scale = scale
        self.seed = int(seed)
        self.observability = observability
        self.model_mismatch = float(model_mismatch)
        self.waiting_mode = str(waiting_mode or self.config.get("decision_process", {}).get(
            "waiting_mode", "unbounded_costed"))
        self.review_trigger_mode = str(review_trigger_mode or self.config.get("reconfiguration", {}).get(
            "primary_review_trigger_mode", "observable_risk"))
        self.review_risk_callback = review_risk_callback
        self.static_plan = copy.deepcopy(static_plan) if static_plan is not None else None
        self.backup_assignment_mode = str(backup_assignment_mode or self.config.get("backup", {}).get("primary_assignment_mode", "disabled"))
        if self.backup_assignment_mode not in {"disabled", "overflow_only", "transfer_only", "combined"}:
            raise ValueError(f"Unknown backup_assignment_mode: {self.backup_assignment_mode}")
        if self.waiting_mode not in {"unbounded_costed", "bounded_costed_fallback", "unbounded_free_after_cap"}:
            raise ValueError(f"Unknown waiting_mode: {self.waiting_mode}")
        if self.review_trigger_mode not in {"shared_periodic", "observable_risk"}:
            raise ValueError(f"Unknown review_trigger_mode: {self.review_trigger_mode}")
        self.scale_cfg = self.config["scales"][scale]
        self.horizon = int(self.scale_cfg["horizon"])
        evaluation_cfg = self.config.get("evaluation", {})
        # Primary runs use H_A = round(arrival_window_fraction * H). Secondary
        # clearance-horizon sensitivity tasks may extend H while freezing the
        # original arrival cutoff and exogenous event-design horizon.
        self.exogenous_design_horizon = int(evaluation_cfg.get(
            "exogenous_design_horizon_override", self.horizon))
        default_arrival_horizon = int(round(
            self.exogenous_design_horizon * float(evaluation_cfg.get("arrival_window_fraction", 0.80))))
        self.arrival_horizon = max(1, min(self.horizon, int(
            evaluation_cfg.get("arrival_horizon_override", default_arrival_horizon))))
        self.clearance_horizon = self.horizon - self.arrival_horizon
        # Backward-compatible internal alias retained for archived task/results code.
        self.arrival_cutoff = self.arrival_horizon
        self.decisions_per_epoch = int(decisions_per_epoch or
            self.config.get("decision_process", {}).get("decisions_per_epoch", 1))
        if self.decisions_per_epoch < 1:
            raise ValueError("decisions_per_epoch must be >= 1")

        self.random_field = IndexedRandomField(self.seed)
        # Planner-only RNGs are never used by environment dynamics.
        planner_seed = self.random_field.uint64("planner_rng")
        self.np_rng = np.random.default_rng(planner_seed)
        self.rng = random.Random(planner_seed)

        self.providers = self._create_providers()
        self.backup_pools = self._create_backup_pools()
        # Compatibility alias used by legacy analysis helpers.
        self.backup_queues = {pool.service_type: pool.queue for pool in self.backup_pools}
        self.belief = BeliefTracker([p.id for p in self.providers], self.config.get("belief_filter", {}))
        self.plan = self._sample_plan()
        self.expected_arrival_reference = float(self._expected_arrival_reference())

        self.orders: Dict[int, Order] = {}
        self.ready: List[Operation] = []
        self.next_order_id = 0
        self.time = 0
        self.hidden_regime = "normal"
        self.decision_slots_used = 0
        self.done = False

        self.arrived_orders = 0
        self.completed_orders = 0
        self.on_time_completed_orders = 0
        self.total_cost = 0.0
        self.total_tardiness_completed = 0.0
        self.total_overdue_exposure = 0.0
        self.provider_switches = 0
        self.proactive_provider_switches = 0
        self.failure_provider_switches = 0
        self.backup_transfers = 0
        self.backup_initial_assignments = 0
        self.same_provider_returns = 0
        self.initial_assignments = 0
        self.keep_actions = 0
        self.deferrals = 0
        self.extended_waits = 0
        self.forced_idle_steps = 0
        self.backup_activations = 0
        self.backup_failure_events = 0
        self.repeated_work_added = 0.0
        self.failure_events = 0
        self.scheduled_failure_events = 0
        self.endogenous_failure_events = 0
        self.decision_count = 0
        self.cumulative_objective = 0.0
        self.objective_components_raw: Dict[str, float] = defaultdict(float)
        self.objective_components_weighted: Dict[str, float] = defaultdict(float)
        self.trajectory: List[Dict[str, float]] = []
        self.action_audit: List[Dict[str, Any]] = []
        self.belief_audit: List[Dict[str, float]] = []
        self._provider_obs_cache: List[Dict[str, Any]] = []
        self._provider_obs_cache_time = -1
        self._latest_observation: Optional[Dict[str, Any]] = None
        self._arrivals_this_epoch = 0

        self._begin_epoch()

    @classmethod
    def from_json(cls, path: str | Path, **kwargs):
        config = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(config=config, **kwargs)

    # ------------------------------------------------------------------
    # Exogenous design and order generation
    # ------------------------------------------------------------------
    def _create_providers(self) -> List[Provider]:
        count = int(self.scale_cfg["providers_per_type"])
        providers: List[Provider] = []
        pid = 0
        for service_type in range(self.config["service_types"]):
            for local_index in range(count):
                template = self.config["provider_templates"][local_index]
                jitter = 1.0 + 0.012 * (service_type - 1)
                health = min(0.985, max(0.86, 0.955 + self.random_field.uniform_range(
                    -0.025, 0.025, "initial_health", service_type, local_index)))
                providers.append(Provider(
                    id=pid,
                    service_type=service_type,
                    local_index=local_index,
                    capacity=float(template["capacity"]) * jitter,
                    base_cost=float(template["base_cost"]) * (1.0 + 0.01 * service_type),
                    base_reliability=float(template["base_reliability"]),
                    stress_sensitivity=float(template["stress_sensitivity"]),
                    true_health=health,
                    nominal_health=float(self.config["latent_dynamics"].get("health_nominal", 0.955)),
                ))
                pid += 1
        return providers

    def _create_backup_pools(self) -> List[BackupPool]:
        cfg = self.config["backup"]
        return [
            BackupPool(
                service_type=service_type,
                capacity=float(cfg["capacity"]),
                unit_cost=float(cfg["cost"]),
                base_reliability=float(cfg.get("base_reliability", 1.0)),
                true_health=float(cfg.get("initial_health", 1.0)),
                nominal_health=float(cfg.get("health_nominal", cfg.get("initial_health", 1.0))),
            )
            for service_type in range(self.config["service_types"])
        ]

    def _sample_plan(self) -> Dict[str, Any]:
        demand = self.config["demand"]
        scenario_cfg = self.config["scenarios"][self.scenario]
        plan = {"shock_start": None, "shock_end": None, "shock_multiplier": 1.0, "failures": []}
        if scenario_cfg["demand_shock"]:
            s0, s1 = demand["shock_start_fraction"]
            d0, d1 = demand["shock_duration_fraction"]
            m0, m1 = demand["shock_multiplier"]
            start = int(self.exogenous_design_horizon * self.random_field.uniform_range(s0, s1, "shock_plan", "start"))
            duration = max(8, int(self.exogenous_design_horizon * self.random_field.uniform_range(d0, d1, "shock_plan", "duration")))
            plan.update(
                shock_start=start,
                shock_end=min(self.arrival_cutoff - 1, start + duration),
                shock_multiplier=self.random_field.uniform_range(m0, m1, "shock_plan", "multiplier"),
            )
        failure_fraction = float(scenario_cfg["exogenous_failure_fraction"])
        if failure_fraction > 0:
            count = max(1, round(len(self.providers) * failure_fraction))
            candidates = self.random_field.permutation(len(self.providers), "scheduled_failure_plan", "providers")
            for k, provider_id in enumerate(candidates[:count]):
                if plan["shock_start"] is not None:
                    low = max(15, int(plan["shock_start"]) - 3)
                    high = min(self.exogenous_design_horizon - 15, int(plan["shock_end"]) + 4)
                else:
                    low, high = int(0.28 * self.arrival_cutoff), int(0.70 * self.arrival_cutoff)
                start = min(self.exogenous_design_horizon - 8, self.random_field.randint(
                    low, max(low + 1, high), "scheduled_failure_plan", "start", k) + 2 * k)
                duration = self.random_field.randint(
                    int(self.config["latent_dynamics"].get("scheduled_recovery_low", 8)),
                    int(self.config["latent_dynamics"].get("scheduled_recovery_high", 15)),
                    "scheduled_failure_plan", "duration", k)
                plan["failures"].append({"provider_id": provider_id, "start": start, "duration": duration})
        return plan

    def _expected_arrival_reference(self) -> float:
        """Fixed ex-ante normalization independent of realized future draws."""
        rate = float(self.scale_cfg["base_arrival_rate"])
        arrival_horizon = float(self.arrival_horizon)
        sc = self.config["scenarios"][self.scenario]
        if not sc.get("demand_shock", False):
            return max(1.0, rate * arrival_horizon)
        d0, d1 = self.config["demand"]["shock_duration_fraction"]
        m0, m1 = self.config["demand"]["shock_multiplier"]
        duration = arrival_horizon * 0.5 * (float(d0) + float(d1))
        multiplier = 0.5 * (float(m0) + float(m1))
        return max(1.0, rate * arrival_horizon + rate * duration * (multiplier - 1.0))

    def _arrival_rate_at(self, t: int) -> float:
        if t >= self.arrival_horizon:
            return 0.0
        rate = float(self.scale_cfg["base_arrival_rate"])
        if self.plan["shock_start"] is not None and int(self.plan["shock_start"]) <= t < int(self.plan["shock_end"]):
            rate *= float(self.plan["shock_multiplier"])
        return rate

    def _planned_arrivals_at(self, t: int) -> int:
        return self.random_field.poisson(self._arrival_rate_at(t), "arrivals", t)

    def _set_hidden_regime(self) -> None:
        if self.plan["shock_start"] is not None and int(self.plan["shock_start"]) <= self.time < int(self.plan["shock_end"]):
            self.hidden_regime = "stress"
        elif self.plan["shock_end"] is not None and int(self.plan["shock_end"]) <= self.time < int(self.plan["shock_end"]) + 12:
            self.hidden_regime = "recovery"
        else:
            self.hidden_regime = "normal"

    def arrival_rate(self) -> float:
        self._set_hidden_regime()
        return self._arrival_rate_at(self.time)

    def _static_provider_for_order(self, service_type: int, order_id: int) -> int:
        candidates = self._provider_candidates(service_type)
        cfg = copy.deepcopy(self.config.get("static_assignment", {}))
        if self.static_plan is not None:
            cfg.update(copy.deepcopy(self.static_plan))
        mode = str(cfg.get("mode", "capacity_balanced"))
        if mode == "legacy_single_provider":
            def score(p: Provider):
                return (0.45*p.base_cost+0.35/max(p.capacity,1e-9)+2.0*(1.0-p.base_reliability),p.id)
            return min(candidates,key=score).id
        shares=cfg.get("provider_shares")
        if isinstance(shares,dict): shares=shares.get(str(service_type),shares.get(service_type))
        if shares is None:
            if mode=="capacity_balanced": weights=[max(x.capacity,1e-9) for x in candidates]
            elif mode=="reliability_capacity_diversified":
                weights=[max(x.capacity,1e-9)*max(x.base_reliability,1e-6)**float(cfg.get("reliability_power",4.0))/max(x.base_cost,1e-6)**float(cfg.get("cost_power",.55))/max(x.stress_sensitivity,1e-6)**float(cfg.get("stress_power",.35)) for x in candidates]
            else: raise ValueError(mode)
            total=sum(weights);shares=[w/total for w in weights]
        shares=[max(0.,float(x)) for x in list(shares)[:len(candidates)]]+[0.]*max(0,len(candidates)-len(shares));total=sum(shares)
        if total<=0: raise ValueError("nonpositive static shares")
        shares=[x/total for x in shares]
        u=((order_id+1)*0.6180339887498949+(service_type+1)*0.4142135623730951)%1.0
        c=0.
        for provider,share in zip(candidates,shares):
            c+=share
            if u<c+1e-12:return provider.id
        return candidates[-1].id

    def _new_order(self) -> None:
        d = self.config["demand"]
        oid = self.next_order_id
        self.next_order_id += 1
        works = [self.random_field.uniform_range(
            d["work_low"], d["work_high"], "order_work", oid, i
        ) for i in range(self.config["service_types"])]
        due_cfg = self.config["demand"]
        due_jitter = self.random_field.uniform_range(
            float(due_cfg.get("due_jitter_low", 0.0)),
            float(due_cfg.get("due_jitter_high", 5.0)),
            "due_jitter", oid,
        )
        due = self.time + int(math.ceil(
            float(due_cfg.get("due_base", 12.0))
            + float(due_cfg.get("due_work_factor", 2.4)) * sum(works)
              / max(float(due_cfg.get("due_capacity_reference", 1.35)), 1e-9)
            + due_jitter
        ))
        ops = []
        for i, w in enumerate(works):
            interruptible = self.random_field.bernoulli(
                d["interruptible_probability"], "interruptibility", oid, i)
            ops.append(Operation(
                oid, i, i, float(w), float(w), due, interruptible,
                static_provider_id=self._static_provider_for_order(i, oid),
                next_decision_time=self.time,
                review_reason="initial",
            ))
        self.orders[oid] = Order(oid, self.time, due, ops)
        self.ready.append(ops[0])
        self.arrived_orders += 1

    def _release_arrivals(self) -> None:
        self._arrivals_this_epoch = self._planned_arrivals_at(self.time) if self.time < self.horizon else 0
        for _ in range(self._arrivals_this_epoch):
            self._new_order()

    # ------------------------------------------------------------------
    # Queueing, processing, failures, and health
    # ------------------------------------------------------------------
    def _provider_candidates(self, service_type: int) -> List[Provider]:
        return sorted([p for p in self.providers if p.service_type == service_type], key=lambda p: p.local_index)

    def _focal_operation(self) -> Optional[Operation]:
        for operation in self.ready:
            if operation.next_decision_time <= self.time:
                return operation
        return None

    def _pop_focal_operation(self) -> Optional[Operation]:
        for i, operation in enumerate(self.ready):
            if operation.next_decision_time <= self.time:
                return self.ready.pop(i)
        return None

    def _history_pressure(self, p: Provider) -> float:
        values = list(p.assignment_hist)
        return sum(values[-3:]) + 0.35 * sum(values[-10:])

    def _effective_rate(self, p: Provider) -> float:
        if not p.available:
            return 1e-9
        d = self.config["latent_dynamics"]
        health_damage = max(0.0, 1.0 - p.true_health)
        return p.capacity / (
            1.0 + d["rate_utilization_coefficient"] * min(p.utilization, 1.5)
            + d["rate_health_coefficient"] * health_damage
        )

    def _runtime_reliability(self, p: Provider) -> float:
        health_term = 0.76 + 0.24 * p.true_health
        return min(p.base_reliability, max(
            0.72, p.base_reliability * health_term * math.exp(-0.025 * p.utilization)))

    def _trigger_failure(self, p: Provider, duration: int, source: str = "endogenous") -> None:
        if not p.available:
            return
        p.available = False
        p.recovery_remaining = int(duration)
        self.failure_events += 1
        if source == "scheduled":
            self.scheduled_failure_events += 1
        else:
            self.endogenous_failure_events += 1
        p.recent_failures.append(1.0)
        released: List[Operation] = []
        retained: List[Operation] = []
        for op in p.queue:
            if op.interruptible and op.migrations < self.config["reconfiguration"]["max_migrations"]:
                op.previous_provider = p.id
                op.assigned_provider = None
                op.cooldown = 0
                op.backup = False
                op.next_decision_time = self.time
                op.review_reason = "failure"
                released.append(op)
            else:
                retained.append(op)
        p.queue = retained
        p.workload = sum(op.remaining for op in retained)
        for op in released:
            if op not in self.ready:
                self.ready.append(op)
        self.action_audit.append({
            "time": self.time, "event": "provider_failure", "provider_id": p.id,
            "source": source, "released_operations": len(released),
        })

    def _apply_scheduled_failures(self) -> None:
        for event in self.plan["failures"]:
            if self.time == int(event["start"]):
                self._trigger_failure(
                    self.providers[int(event["provider_id"])], int(event["duration"]), source="scheduled")

    def _complete_operation(self, op: Operation, completion_time: int) -> None:
        self.ready = [candidate for candidate in self.ready if candidate is not op]
        order = self.orders[op.order_id]
        if op.op_index + 1 < len(order.operations):
            nxt = order.operations[op.op_index + 1]
            nxt.next_decision_time = completion_time
            nxt.review_reason = "initial"
            self.ready.append(nxt)
        else:
            order.completed = True
            order.completion_time = completion_time
            self.completed_orders += 1
            tard = max(0, completion_time - order.due)
            self.total_tardiness_completed += tard
            if completion_time <= order.due:
                self.on_time_completed_orders += 1

    def _advance_providers(self) -> float:
        operating_cost = 0.0
        completion_time = self.time + 1
        for p in self.providers:
            if not p.available:
                p.recovery_remaining -= 1
                if p.recovery_remaining <= 0:
                    p.available = True
                    p.recovery_remaining = 0
                    p.true_health = max(
                        p.true_health, float(self.config["latent_dynamics"]["recovery_health_reset"]))
                p.utilization = 0.0
                continue
            budget = self._effective_rate(p)
            processed = 0.0
            while p.queue and budget > 1e-9:
                op = p.queue[0]
                amount = min(op.remaining, budget)
                op.remaining -= amount
                op.processed_since_assignment += amount
                op.cumulative_productive_work += amount
                p.workload = max(0.0, p.workload - amount)
                budget -= amount
                processed += amount
                operating_cost += amount * p.base_cost
                if op.remaining <= 1e-8:
                    p.queue.pop(0)
                    self._complete_operation(op, completion_time)
                else:
                    break
            p.utilization = min(1.5, processed / max(p.capacity, 1e-9))

        for pool in self.backup_pools:
            if not pool.available:
                pool.recovery_remaining -= 1
                if pool.recovery_remaining <= 0:
                    pool.available = True
                    pool.recovery_remaining = 0
                    pool.true_health = max(
                        pool.true_health, float(self.config["backup"].get("recovery_health_reset", 0.96)))
                pool.utilization = 0.0
                pool.processed_step = 0.0
                continue
            budget = float(pool.capacity)
            processed = 0.0
            while pool.queue and budget > 1e-9:
                op = pool.queue[0]
                if self.time < int(getattr(op, "backup_ready_time", 0)):
                    break
                amount = min(op.remaining, budget)
                op.remaining -= amount
                op.processed_since_assignment += amount
                op.cumulative_productive_work += amount
                budget -= amount
                processed += amount
                operating_cost += amount * pool.unit_cost
                if op.remaining <= 1e-8:
                    pool.queue.pop(0)
                    self._complete_operation(op, completion_time)
                else:
                    break
            pool.processed_step = processed
            pool.utilization = min(1.5, processed / max(pool.capacity, 1e-9))
        self.total_cost += operating_cost
        return operating_cost

    def _update_latent_health_and_failures(self) -> None:
        d = self.config["latent_dynamics"]
        hazard_multiplier = float(self.config["scenarios"][self.scenario]["hazard_multiplier"])
        for p in self.providers:
            p.recent_failures.append(0.0)
            if not p.available:
                continue
            pressure = p.assigned_work_step / max(p.capacity, 1e-9)
            migration_pressure = p.migration_in_work_step / max(p.capacity, 1e-9)
            p.assignment_hist.append(pressure)
            p.utilization_hist.append(p.utilization)
            recent_pressure = self._history_pressure(p)
            rho = float(d["health_persistence"])
            nominal = float(d.get("health_nominal", p.nominal_health))
            rest_threshold = float(d.get("rest_utilization_threshold", 0.52))
            rest = float(d["rest_recovery"]) * max(0.0, nominal - p.true_health) * max(
                0.0, 1.0 - p.utilization / max(rest_threshold, 1e-9))
            mismatch = max(0.0, self.model_mismatch)
            regime_factor = 1.0 + (0.35 + mismatch) * float(self.hidden_regime == "stress") + 0.15 * float(self.hidden_regime == "recovery")
            damage = p.stress_sensitivity * regime_factor * (
                d["utilization_damage"] * (1.0 + mismatch) * max(0.0, p.utilization - 0.35)
                + d["history_damage"] * (1.0 + 0.75 * mismatch) * recent_pressure
                + d["migration_in_damage"] * (1.0 + mismatch) * min(2.0, migration_pressure)
            )
            health_noise = self.random_field.normal(
                0.0, d["health_noise_sd"], "health_noise", self.time, p.id)
            p.true_health = min(0.999, max(0.02,
                rho * p.true_health + (1.0 - rho) * nominal - damage + rest + health_noise))
            intensity = max(0.0, hazard_multiplier * (1.0 + 1.4 * mismatch) * (
                d["failure_base_hazard"]
                + d.get("failure_catalogue_coefficient", 0.0) * max(0.0, 1.0 - p.base_reliability)
                + d["failure_health_coefficient"] * max(0.0, 0.62 - p.true_health) ** 2
                + d["failure_utilization_coefficient"] * min(p.utilization, 1.5) ** 2
                + d["failure_history_coefficient"] * recent_pressure ** 2
            ))
            probability = -math.expm1(-min(intensity, 50.0))
            p.last_failure_intensity = intensity
            p.last_failure_probability = min(1.0, max(0.0, probability))
            if self.time > 15 and self.random_field.bernoulli(
                    p.last_failure_probability, "failure_uniform", self.time, p.id):
                duration = self.random_field.randint(
                    int(d["recovery_low"]), int(d["recovery_high"]),
                    "recovery_duration", self.time, p.id)
                self._trigger_failure(p, duration, source="endogenous")
            p.assigned_work_step = 0.0
            p.migration_in_work_step = 0.0

        b = self.config["backup"]
        for pool in self.backup_pools:
            if not pool.available:
                pool.processed_step = 0.0
                continue
            rho = float(b.get("health_persistence", 0.97))
            nominal = float(b.get("health_nominal", pool.nominal_health))
            rest = float(b.get("rest_recovery", 0.018)) * max(0.0, nominal - pool.true_health) * max(0.0, 1.0 - pool.utilization)
            damage = float(b.get("utilization_damage", 0.004)) * min(pool.utilization, 1.5)
            noise = self.random_field.normal(0.0, float(b.get("health_noise_sd", 0.0)),
                                             "backup_health_noise", self.time, pool.service_type)
            pool.true_health = min(0.999, max(0.50,
                rho * pool.true_health + (1.0 - rho) * nominal - damage + rest + noise))
            base_failure = max(0.0, 1.0 - float(pool.base_reliability))
            probability = min(1.0, max(0.0,
                base_failure
                + float(b.get("failure_health_coefficient", 0.03)) * max(0.0, nominal - pool.true_health) ** 2
                + float(b.get("failure_utilization_coefficient", 0.002)) * min(pool.utilization, 1.5) ** 2))
            pool.last_failure_probability = probability
            if self.random_field.bernoulli(probability, "backup_failure_uniform", self.time, pool.service_type):
                pool.available = False
                pool.failure_events += 1
                self.backup_failure_events += 1
                pool.recovery_remaining = self.random_field.randint(
                    int(b.get("recovery_low", 2)), int(b.get("recovery_high", 4)),
                    "backup_recovery_duration", self.time, pool.service_type)
            pool.processed_step = 0.0

    # ------------------------------------------------------------------
    # Observation and belief model
    # ------------------------------------------------------------------
    def _noise_scale(self, key: str) -> float:
        base = float(self.config["observation"][key])
        factor = {"full": 0.0, "low_noise": 0.55, "base": 1.0, "high_noise": 1.85}[self.observability]
        return base * factor

    def _make_provider_measurement(self, p: Provider) -> Dict[str, float | None]:
        o = self.config["observation"]
        if self.observability == "full":
            health_proxy = p.true_health
            reliability = self._runtime_reliability(p)
            workload = p.workload
            runtime_time = 1.0 / max(self._effective_rate(p), 1e-9)
            delay = 0
            measurement_source_utilization = float(p.utilization)
        else:
            generated = {
                "health_proxy": min(0.999, max(0.01, p.true_health + self.random_field.normal(
                    0, self._noise_scale("health_proxy_noise_sd"), "observation_health", self.time, p.id))),
                "reliability": min(0.999, max(0.50, self._runtime_reliability(p) + self.random_field.normal(
                    0, self._noise_scale("reliability_noise_sd"), "observation_reliability", self.time, p.id))),
                "runtime_time": max(0.0, 1.0 / max(self._effective_rate(p), 1e-9) * (1.0 + self.random_field.normal(
                    0, self._noise_scale("runtime_time_noise_sd"), "observation_runtime", self.time, p.id))),
                "utilization": float(p.utilization),
            }
            p.measurement_history.append(generated)
            max_delay = int(o.get("measurement_delay_max", 0))
            delay = self.random_field.randint(0, max_delay, "measurement_delay", self.time, p.id) if max_delay > 0 else 0
            delay = min(delay, max(0, len(p.measurement_history) - 1))
            selected = list(p.measurement_history)[-(delay + 1)]
            missing_factor = {"low_noise": 0.5, "base": 1.0, "high_noise": 1.7}[self.observability]
            missing = self.random_field.bernoulli(
                float(o["measurement_missing_probability"]) * missing_factor,
                "missingness", self.time, p.id)
            health_proxy = None if missing else float(selected["health_proxy"])
            reliability = None if missing else float(selected["reliability"])
            runtime_time = None if missing else float(selected["runtime_time"])
            measurement_source_utilization = float(selected.get("utilization", p.utilization))
            workload = max(0.0, p.workload * (1.0 + self.random_field.normal(
                0, self._noise_scale("workload_noise_sd"), "observation_workload", self.time, p.id)))
        unhealthy = p.true_health < 0.62
        alarm_probability = float(o["alarm_sensitivity"] if unhealthy else o["alarm_false_positive"])
        alarm = 1.0 if self.random_field.bernoulli(
            alarm_probability, "alarm", self.time, p.id) else 0.0
        return {
            "provider_id": p.id,
            "local_index": p.local_index,
            "available": float(p.available),
            "workload": workload,
            "utilization": p.utilization,
            "runtime_time": runtime_time,
            "reliability_estimate": reliability,
            "health_proxy": health_proxy,
            "alarm": alarm,
            "measurement_delay": float(delay),
            "measurement_source_utilization": measurement_source_utilization,
            "recovery_remaining": float(p.recovery_remaining),
            "queue_length": float(len(p.queue)),
            "history_pressure": self._history_pressure(p),
            "base_cost": p.base_cost,
            "base_reliability": p.base_reliability,
            "capacity": p.capacity,
        }

    def _refresh_provider_observations(self) -> None:
        if self._provider_obs_cache_time == self.time:
            return
        self.belief.update_arrivals(
            self._arrivals_this_epoch,
            max(float(self.scale_cfg["base_arrival_rate"]), 1e-9),
        )
        rows: List[Dict[str, Any]] = []
        for p in self.providers:
            obs = self._make_provider_measurement(p)
            self.belief.predict(p.id, float(obs["utilization"]), float(obs["history_pressure"]))
            self.belief.update(
                p.id, obs["health_proxy"], float(obs["alarm"]),
                obs["reliability_estimate"], p.base_reliability,
                float(obs["utilization"]), int(obs.get("measurement_delay", 0)),
                float(obs.get("measurement_source_utilization", obs["utilization"])),
            )
            mean, variance, shock_probability, age = self.belief.features(p.id)
            obs.update({
                "belief_health_mean": mean,
                "belief_health_variance": variance,
                "belief_shock_probability": shock_probability,
                "measurement_age": age,
            })
            if self.observability == "full":
                obs["true_health"] = p.true_health
            rows.append(obs)
            self.belief_audit.append({
                "time": self.time,
                "provider_id": p.id,
                "true_health": p.true_health,
                "belief_mean": mean,
                "belief_variance": variance,
                "measurement_missing": float(obs["health_proxy"] is None),
                "observability": self.observability,
            })
        self._provider_obs_cache = rows
        self._provider_obs_cache_time = self.time

    def _enqueue_reconfiguration_reviews(self) -> None:
        cfg = self.config["reconfiguration"]
        interval = int(cfg.get("review_interval", 3))
        if interval <= 0 or self.time == 0 or self.time % interval != 0:
            return
        rows = {int(r["provider_id"]): r for r in self._provider_obs_cache}
        for provider in self.providers:
            if not provider.available or not provider.queue:
                continue
            operation = provider.queue[0]
            if (not operation.interruptible or operation.cooldown > 0 or
                    operation.migrations >= cfg["max_migrations"] or operation in self.ready):
                continue
            if self.review_trigger_mode == "shared_periodic":
                trigger = True
            else:
                row = rows[provider.id]
                if self.review_risk_callback is not None:
                    # Secondary end-to-end information experiment: the same
                    # information adapter used for action selection also controls
                    # observable-risk review timing. No latent trigger is used.
                    current_observation = self.observe()
                    representation_risk = float(self.review_risk_callback(
                        self, current_observation, provider.id))
                    probability = float(cfg.get("review_base_probability", 0.10))
                    probability += 0.70 * representation_risk
                else:
                    pressure = min(1.0, float(row["utilization"]) / 1.2)
                    belief_risk = max(0.0, 0.75 - float(row["belief_health_mean"]))
                    threshold = float(cfg.get("review_utilization_threshold", 0.55))
                    probability = float(cfg.get("review_base_probability", 0.10))
                    probability += 0.38 * max(0.0, pressure - threshold)
                    probability += 0.45 * belief_risk
                probability = min(0.80, max(0.0, probability))
                trigger = self.random_field.bernoulli(
                    probability, "review_uniform", self.time, provider.id)
            if trigger:
                operation.review_reason = "proactive"
                operation.next_decision_time = self.time
                self.ready.append(operation)

    def observe(self) -> Dict[str, Any]:
        self._refresh_provider_observations()
        op = self._focal_operation()
        observation = {
            "time": self.time,
            "time_fraction": self.time / max(self.horizon, 1),
            "decision_slot_fraction": self.decision_slots_used / max(self.decisions_per_epoch, 1),
            "scale": self.scale,
            "ready_count": sum(o.next_decision_time <= self.time for o in self.ready),
            "arrived_orders": self.arrived_orders,
            "completed_orders": self.completed_orders,
            "arrival_rate_estimate": self.belief.arrival_ewma,
            "providers": [dict(row) for row in self._provider_obs_cache],
            "current_operation": None if op is None else {
                "order_id": op.order_id,
                "op_index": op.op_index,
                "service_type": op.service_type,
                "remaining": op.remaining,
                "slack": op.due - self.time,
                "interruptible": float(op.interruptible),
                "assigned_provider": op.assigned_provider,
                "previous_provider": op.previous_provider,
                "static_provider_id": op.static_provider_id,
                "migrations": op.migrations,
                "deferrals": op.deferrals,
                "cooldown": op.cooldown,
                "review_reason": op.review_reason,
            },
        }
        self._latest_observation = observation
        return observation

    def latent_state_snapshot(self) -> Dict[str, Any]:
        """Return complete hidden Markov state; controller information memory is separate."""
        def op_state(op: Operation) -> Dict[str, Any]:
            return {
                "order_id": op.order_id, "op_index": op.op_index,
                "service_type": op.service_type, "work": op.work,
                "remaining": op.remaining, "due": op.due,
                "interruptible": op.interruptible,
                "assigned_provider": op.assigned_provider,
                "previous_provider": op.previous_provider,
                "migrations": op.migrations, "deferrals": op.deferrals,
                "cooldown": op.cooldown, "backup": op.backup,
                "next_decision_time": op.next_decision_time,
                "review_reason": op.review_reason,
                "backup_ready_time": op.backup_ready_time,
                "processed_since_assignment": op.processed_since_assignment,
                "cumulative_productive_work": op.cumulative_productive_work,
                "repeated_work_added": op.repeated_work_added,
            }
        return {
            "time": self.time,
            "decision_slots_used": self.decision_slots_used,
            "derived_hidden_regime": self.hidden_regime,
            "arrival_horizon": self.arrival_horizon,
            "clearance_horizon": self.clearance_horizon,
            "model_index": {"scale": self.scale, "scenario_family": self.scenario},
            "latent_shock_parameters": {"shock_start": self.plan.get("shock_start"), "shock_end": self.plan.get("shock_end"), "shock_multiplier": self.plan.get("shock_multiplier")},
            "remaining_scheduled_failure_events": [dict(e) for e in self.plan.get("failures", []) if int(e["start"]) >= self.time],
            "providers": [{
                "id": p.id, "service_type": p.service_type,
                "true_health": p.true_health, "available": p.available,
                "recovery_remaining": p.recovery_remaining,
                "workload": p.workload, "utilization": p.utilization,
                "ordered_queue": [op_state(op) for op in p.queue],
                "assignment_hist": list(p.assignment_hist),
                "utilization_hist": list(p.utilization_hist),
                "recent_failures": list(p.recent_failures),
                "environment_observation_delay_buffer": list(p.measurement_history),
                "assigned_work_step": p.assigned_work_step,
                "migration_in_work_step": p.migration_in_work_step,
            } for p in self.providers],
            "backup_pools": [{
                "service_type": pool.service_type,
                "true_health": pool.true_health,
                "available": pool.available,
                "recovery_remaining": pool.recovery_remaining,
                "utilization": pool.utilization,
                "ordered_queue": [op_state(op) for op in pool.queue],
            } for pool in self.backup_pools],
            "orders": {oid: {
                "arrival": order.arrival, "due": order.due,
                "completed": order.completed,
                "completion_time": order.completion_time,
                "operations": [op_state(op) for op in order.operations],
            } for oid, order in self.orders.items()},
            "ready_queue": [op_state(op) for op in self.ready],
        }

    def information_state_snapshot(self) -> Dict[str, Any]:
        """Controller-side summaries; the environment delay buffer remains in latent_state_snapshot."""
        return {
            "belief_state": {pid: {
                "mean": state.mean, "variance": state.variance,
                "shock_probability": state.shock_probability,
                "measurement_age": state.measurement_age,
            } for pid, state in self.belief.providers.items()},
            "arrival_rate_memory": float(self.belief.arrival_ewma),
            "latest_policy_observation": copy.deepcopy(self._latest_observation),
            "semantics": "Policy-retained information only; generated-measurement delay buffers are environmental state.",
        }

    def simulator_audit_state(self) -> Dict[str, Any]:
        return {
            "seed": self.seed,
            "randomness_scheme": "SHA-256 indexed innovations",
            "semantics": "RNG/CRN audit metadata only; hidden physical/exogenous variables are in latent_state_snapshot and are inaccessible to ordinary policies.",
        }

    # ------------------------------------------------------------------
    # Actions and objective
    # ------------------------------------------------------------------
    def action_mask(self, observation: Optional[Dict[str, Any]] = None) -> List[bool]:
        _ = observation or self._latest_observation or self.observe()
        op = self._focal_operation()
        mask = [False] * 6
        if op is None:
            mask[self.ACTION_DEFER] = True
            return mask
        candidates = self._provider_candidates(op.service_type)
        for slot in range(4):
            if slot >= len(candidates):
                continue
            p = candidates[slot]
            if not p.available:
                continue
            if op.assigned_provider is None:
                mask[slot] = True
            elif p.id == op.assigned_provider:
                mask[slot] = True
            elif op.interruptible and op.cooldown <= 0 and op.migrations < self.config["reconfiguration"]["max_migrations"]:
                mask[slot] = True
        max_deferrals = int(self.config["reconfiguration"]["max_deferrals"])
        # Action 4 is WAIT only for an unassigned/failure-released operation.
        # KEEP/CONTINUE is represented explicitly by selecting the current provider.
        if op.assigned_provider is None and (self.waiting_mode.startswith("unbounded") or op.deferrals < max_deferrals):
            mask[self.ACTION_DEFER] = True
        pool = self.backup_pools[op.service_type]
        transferred = op.assigned_provider is not None or op.previous_provider is not None
        physical_backup_feasible = (
            (not transferred)
            or (op.interruptible and op.cooldown <= 0
                and op.migrations < self.config["reconfiguration"]["max_migrations"])
        )
        mode_allowed = (
            self.backup_assignment_mode == "combined"
            or (self.backup_assignment_mode == "overflow_only" and not transferred)
            or (self.backup_assignment_mode == "transfer_only" and transferred)
        )
        if (mode_allowed and physical_backup_feasible and pool.available
                and len(pool.queue) < self.config["backup"]["concurrent_limit_per_type"]):
            mask[self.ACTION_BACKUP] = True
        # Feasibility fallback is identical for every policy. Under the bounded
        # sensitivity mode, an operation may still be forced to wait when no
        # provider or backup action is feasible; that wait remains costed.
        if not any(mask):
            mask[self.ACTION_DEFER] = True
        return mask

    def _remove_from_current_provider(self, op: Operation) -> None:
        if op.assigned_provider is None:
            return
        p = self.providers[op.assigned_provider]
        p.queue = [queued for queued in p.queue if queued is not op]
        p.workload = sum(q.remaining for q in p.queue)

    def _apply_transfer_loss(self, op: Operation) -> float:
        """Add setup and repeated work caused by a resource transfer.

        The loss fraction is applied to productive work completed since the
        current assignment, matching the model equation in the manuscript.
        """
        cfg = self.config["reconfiguration"]
        repeated = float(cfg["migration_partial_loss_fraction"]) * max(0.0, op.processed_since_assignment)
        setup = float(cfg["migration_setup_work"])
        added = repeated + setup
        op.remaining += added
        op.repeated_work_added += repeated
        self.repeated_work_added += repeated
        op.processed_since_assignment = 0.0
        return added

    def _assign_provider(self, op: Operation, provider: Provider) -> tuple[float, str]:
        cfg = self.config["reconfiguration"]
        prior_assigned = op.assigned_provider
        prior_previous = op.previous_provider
        if prior_assigned == provider.id:
            self.keep_actions += 1
            op.review_reason = "executing"
            return 0.0, "keep"

        switch = (
            (prior_assigned is not None and prior_assigned != provider.id)
            or (prior_assigned is None and prior_previous is not None and prior_previous != provider.id)
        )
        same_return = prior_assigned is None and prior_previous is not None and prior_previous == provider.id
        financial_cost = 0.0
        if switch:
            if prior_assigned is not None:
                self._remove_from_current_provider(op)
                op.previous_provider = prior_assigned
            op.migrations += 1
            op.cooldown = int(cfg["cooldown_epochs"])
            self._apply_transfer_loss(op)
            financial_cost += float(cfg["migration_cost"])
            self.provider_switches += 1
            if op.review_reason == "failure":
                self.failure_provider_switches += 1
                event = "failure_provider_switch"
            else:
                self.proactive_provider_switches += 1
                event = "proactive_provider_switch"
        elif same_return:
            self.same_provider_returns += 1
            event = "same_provider_return"
        else:
            self.initial_assignments += 1
            event = "initial_assignment"

        op.assigned_provider = provider.id
        op.previous_provider = prior_previous if prior_assigned is None else op.previous_provider
        op.backup = False
        op.review_reason = "executing"
        if op not in provider.queue:
            provider.queue.append(op)
            provider.workload += op.remaining
            provider.assigned_work_step += op.remaining
            if switch:
                provider.migration_in_work_step += op.remaining
        self.total_cost += financial_cost
        return financial_cost, event

    def _assign_backup(self, op: Operation) -> tuple[float, str]:
        cfg = self.config["reconfiguration"]
        transferred = op.assigned_provider is not None or op.previous_provider is not None
        if op.assigned_provider is not None:
            prior = op.assigned_provider
            self._remove_from_current_provider(op)
            op.previous_provider = prior
        transfer_cost = 0.0
        if transferred:
            op.migrations += 1
            op.cooldown = int(cfg["cooldown_epochs"])
            self._apply_transfer_loss(op)
            self.backup_transfers += 1
            if str(self.config["backup"].get("transfer_cost_mode", "activation_plus_migration")) == "activation_plus_migration":
                transfer_cost = float(cfg["migration_cost"])
        op.assigned_provider = None
        op.backup = True
        op.review_reason = "backup"
        op.backup_ready_time = self.time + int(self.config.get("backup", {}).get("activation_delay", 0))
        if op not in self.backup_queues[op.service_type]:
            self.backup_queues[op.service_type].append(op)
        self.backup_activations += 1
        if not transferred:
            self.backup_initial_assignments += 1
        activation = float(self.config["backup"]["activation_cost"])
        financial_cost = activation + transfer_cost
        self.total_cost += financial_cost
        return financial_cost, "backup_transfer" if transferred else "backup_initial"

    def estimate_action_cost(self, action: int, observation: Optional[Dict[str, Any]] = None,
                             oracle: bool = False) -> float:
        observation = observation or self._latest_observation or self.observe()
        op = self._focal_operation()
        if op is None:
            return 0.0
        w = self.config["objective"]
        if action == self.ACTION_DEFER:
            slack = float(op.due - self.time)
            return float(self.config["reconfiguration"]["defer_cost"]) * w["execution_cost"] + w.get("defer_direct", 0.0) + 0.18 * max(0.0, -slack)
        if action == self.ACTION_BACKUP:
            activation = float(self.config["backup"]["activation_cost"])
            transferred = op.assigned_provider is not None or op.previous_provider is not None
            transfer_cost = float(self.config["reconfiguration"]["migration_cost"]) if (
                transferred and str(self.config["backup"].get("transfer_cost_mode", "activation_plus_migration")) == "activation_plus_migration"
            ) else 0.0
            added_work = 0.0
            if transferred:
                added_work = (float(self.config["reconfiguration"]["migration_setup_work"])
                              + float(self.config["reconfiguration"]["migration_partial_loss_fraction"])
                              * max(0.0, op.processed_since_assignment))
            expected_processing = float(self.config["backup"]["cost"]) * (op.remaining + added_work)
            activation_delay = float(self.config["backup"].get("activation_delay", 0))
            processing_time = (op.remaining + added_work) / max(float(self.config["backup"]["capacity"]), 1e-9)
            predicted_delay = max(0.0, self.time + activation_delay + processing_time - op.due)
            return max(0.0, w["execution_cost"] * (activation + transfer_cost + expected_processing)
                       + w["predicted_delay"] * predicted_delay
                       + w.get("backup_direct", 0.0)
                       + (w.get("migration_direct", 0.0) if transferred else 0.0))
        candidates = self._provider_candidates(op.service_type)
        if action >= len(candidates):
            return 1e6
        p = candidates[action]
        obs_p = next(row for row in observation["providers"] if int(row["provider_id"]) == p.id)
        if oracle:
            health = p.true_health
            reliability = self._runtime_reliability(p)
            workload = p.workload
            variance = 0.0
        else:
            health = float(obs_p["belief_health_mean"])
            reliability = float(obs_p["reliability_estimate"] if obs_p["reliability_estimate"] is not None else 0.76 + 0.24 * health)
            workload = float(obs_p["workload"])
            variance = float(obs_p["belief_health_variance"])
        nominal_rate = p.capacity / (1 + 0.34 * min(float(obs_p["utilization"]), 1.5) + 0.82 * max(0, 1 - health))
        completion = workload / max(nominal_rate, 1e-9) + op.remaining / max(nominal_rate, 1e-9)
        delay = max(0.0, self.time + completion - op.due)
        failure_risk = (1.0 - reliability) + variance + max(0.0, 0.65 - health)
        migration = float(
            (op.assigned_provider is not None and op.assigned_provider != p.id)
            or (op.assigned_provider is None and op.previous_provider is not None and op.previous_provider != p.id)
        )
        added_work = migration * (
            float(self.config["reconfiguration"]["migration_setup_work"])
            + float(self.config["reconfiguration"]["migration_partial_loss_fraction"])
            * max(0.0, op.processed_since_assignment)
        )
        expected_processing_cost = p.base_cost * (op.remaining + added_work)
        return (
            w["execution_cost"] * expected_processing_cost
            + w["predicted_delay"] * delay
            + w["failure_risk"] * failure_risk
            + w["migration"] * migration
        )

    def _add_component(self, name: str, raw_value: float, coefficient: float) -> float:
        weighted = float(raw_value) * float(coefficient)
        self.objective_components_raw[name] += float(raw_value)
        self.objective_components_weighted[name] += weighted
        return weighted

    def _all_order_tardiness(self, at_time: Optional[int] = None) -> float:
        t = self.horizon if at_time is None else int(at_time)
        total = 0.0
        for order in self.orders.values():
            completion = order.completion_time if order.completed and order.completion_time is not None else t
            total += max(0, completion - order.due)
        return total

    def _backlog_count(self) -> int:
        unique = {id(op) for op in self.ready}
        unique.update(id(op) for p in self.providers for op in p.queue)
        unique.update(id(op) for q in self.backup_queues.values() for op in q)
        return len(unique)

    def _remaining_work(self) -> float:
        unique: Dict[int, Operation] = {}
        for op in self.ready:
            unique[id(op)] = op
        for p in self.providers:
            for op in p.queue:
                unique[id(op)] = op
        for q in self.backup_queues.values():
            for op in q:
                unique[id(op)] = op
        return sum(op.remaining for op in unique.values())

    def _begin_epoch(self) -> None:
        if self.time >= self.horizon:
            return
        self.decision_slots_used = 0
        self._set_hidden_regime()
        self._apply_scheduled_failures()
        self._release_arrivals()
        self._provider_obs_cache_time = -1
        self._refresh_provider_observations()
        self._enqueue_reconfiguration_reviews()
        self._latest_observation = None

    def step(self, action: int) -> tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        if self.done:
            raise RuntimeError("Episode already terminated")
        observation = self._latest_observation or self.observe()
        mask = self.action_mask(observation)
        if action < 0 or action >= 6 or not mask[action]:
            raise ValueError(f"Infeasible action {action}; mask={mask}")

        w = self.config["objective"]
        incremental_objective = 0.0
        op = self._pop_focal_operation()
        event = "forced_idle"
        action_financial_cost = 0.0
        forced_idle = op is None
        if forced_idle:
            self.forced_idle_steps += 1
        else:
            self.decision_count += 1
            self.decision_slots_used += 1
            prior_assigned = op.assigned_provider
            prior_previous = op.previous_provider
            if action == self.ACTION_DEFER:
                max_deferrals = int(self.config["reconfiguration"]["max_deferrals"])
                beyond_cap = op.deferrals >= max_deferrals
                op.deferrals += 1
                self.deferrals += 1
                if beyond_cap:
                    self.extended_waits += 1
                costed_wait = not (self.waiting_mode == "unbounded_free_after_cap" and beyond_cap)
                if costed_wait:
                    action_financial_cost = float(self.config["reconfiguration"]["defer_cost"])
                    self.total_cost += action_financial_cost
                    incremental_objective += self._add_component("financial_cost", action_financial_cost, w["execution_cost"])
                    incremental_objective += self._add_component("defer_direct", 1.0, w.get("defer_direct", 0.0))
                event = "extended_wait" if beyond_cap else "defer"
                op.next_decision_time = self.time + 1
                self.ready.append(op)
            elif action == self.ACTION_BACKUP:
                action_financial_cost, event = self._assign_backup(op)
                incremental_objective += self._add_component("financial_cost", action_financial_cost, w["execution_cost"])
                incremental_objective += self._add_component("backup_direct", 1.0, w.get("backup_direct", 0.0))
                if event == "backup_transfer":
                    incremental_objective += self._add_component("migration_direct", 1.0, w.get("migration_direct", 0.0))
            else:
                provider = self._provider_candidates(op.service_type)[action]
                action_financial_cost, event = self._assign_provider(op, provider)
                incremental_objective += self._add_component("financial_cost", action_financial_cost, w["execution_cost"])
                if "provider_switch" in event:
                    incremental_objective += self._add_component("migration_direct", 1.0, w.get("migration_direct", 0.0))
            self.action_audit.append({
                "time": self.time,
                "decision_slot": self.decision_slots_used,
                "order_id": op.order_id,
                "op_index": op.op_index,
                "review_reason": op.review_reason,
                "prior_assigned_provider": prior_assigned,
                "prior_previous_provider": prior_previous,
                "action": action,
                "event": event,
                "financial_cost": action_financial_cost,
            })

        eligible_remaining = self._focal_operation() is not None
        advance_epoch = forced_idle or self.decision_slots_used >= self.decisions_per_epoch or not eligible_remaining
        epoch_advanced = False
        if advance_epoch:
            epoch_advanced = True
            completed_before = self.completed_orders
            all_order_tardiness_before = self._all_order_tardiness(self.time)
            operating_cost = self._advance_providers()
            # A capacity-retainer cost is charged per installed service-type
            # backup pool and physical epoch. It is zero in the base design but
            # operational in the Stage-2 elastic-capacity economics experiment.
            reservation_cost = (float(self.config.get("backup", {}).get(
                "reservation_cost_per_epoch", 0.0)) * len(self.backup_pools))
            if reservation_cost:
                self.total_cost += reservation_cost
                operating_cost += reservation_cost
            self._update_latent_health_and_failures()
            for order in self.orders.values():
                for operation in order.operations:
                    operation.cooldown = max(0, operation.cooldown - 1)
            backlog = self._backlog_count()
            performance = self.performance_index()
            all_order_tardiness_after = self._all_order_tardiness(self.time + 1)
            overdue_exposure = max(0.0, all_order_tardiness_after - all_order_tardiness_before)
            self.total_overdue_exposure += overdue_exposure
            completed_delta = self.completed_orders - completed_before
            backlog_scaled = backlog / max(12.0, 6.0 * self.scale_cfg["providers_per_type"])
            incremental_objective += self._add_component("financial_cost", operating_cost, w["execution_cost"])
            incremental_objective += self._add_component("backlog", backlog_scaled, w["backlog"])
            incremental_objective += self._add_component("all_order_overdue_exposure", overdue_exposure, w["tardiness"])
            if float(w.get("completion_credit", 0.0)) != 0.0:
                incremental_objective += self._add_component("completion", -completed_delta, w["completion_credit"])
            incremental_objective += self._add_component(
                "performance_loss", 1.0 - performance, w.get("performance_loss", 0.0))
            self.trajectory.append({
                "time": self.time,
                "arrivals": self._arrivals_this_epoch,
                "backlog": backlog,
                "performance": performance,
                "mean_true_health": sum(p.true_health for p in self.providers) / len(self.providers),
                "available_fraction": sum(p.available for p in self.providers) / len(self.providers),
                "mean_failure_probability": sum(p.last_failure_probability for p in self.providers) / len(self.providers),
                "max_failure_probability": max(p.last_failure_probability for p in self.providers),
                "hidden_regime_stress": float(self.hidden_regime == "stress"),
                "decisions_used": self.decision_slots_used,
            })
            self.time += 1
            if self.time >= self.horizon:
                unfinished_orders = sum(1 for order in self.orders.values() if not order.completed)
                remaining_work = self._remaining_work()
                incremental_objective += self._add_component(
                    "terminal_unfinished_order", unfinished_orders,
                    w.get("terminal_unfinished_order", 0.0))
                incremental_objective += self._add_component(
                    "terminal_remaining_work", remaining_work,
                    w.get("terminal_remaining_work", 0.0))
                self.done = True
            else:
                self._begin_epoch()

        self.cumulative_objective += incremental_objective
        # Do not perform an additional belief transition at terminal time; no
        # physical epoch occurs after t = horizon - 1.
        if self.done:
            self._provider_obs_cache_time = self.time
        self._latest_observation = self.observe()
        reward_denominator = max(self.expected_arrival_reference, 1.0)
        reward = -incremental_objective / reward_denominator
        return self._latest_observation, reward, self.done, {
            "incremental_objective": incremental_objective,
            "normalized_incremental_objective": incremental_objective / reward_denominator,
            "physical_epoch_advanced": epoch_advanced,
            "event": event,
            "action_mask": self.action_mask(self._latest_observation) if not self.done else [False] * 6,
        }

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------
    def performance_index(self) -> float:
        backlog = self._backlog_count()
        scale_factor = max(1.0, self.scale_cfg["providers_per_type"] / 2.0)
        backlog_score = 1.0 / (1.0 + backlog / (16.0 * scale_factor))
        availability = sum(p.available for p in self.providers) / len(self.providers)
        health = sum(p.true_health for p in self.providers) / len(self.providers)
        return min(1.0, max(0.0, 0.42 * backlog_score + 0.30 * availability + 0.28 * health))

    def _belief_metrics(self) -> Dict[str, float]:
        if not self.belief_audit:
            return {"belief_rmse": 0.0, "belief_mae": 0.0, "belief_95_coverage": 0.0}
        errors = np.asarray([r["belief_mean"] - r["true_health"] for r in self.belief_audit], dtype=float)
        covered = []
        for r in self.belief_audit:
            radius = 1.96 * math.sqrt(max(float(r["belief_variance"]), 1e-12))
            covered.append(abs(float(r["belief_mean"]) - float(r["true_health"])) <= radius)
        return {
            "belief_rmse": float(np.sqrt(np.mean(errors ** 2))),
            "belief_mae": float(np.mean(np.abs(errors))),
            "belief_95_coverage": float(np.mean(covered)),
        }

    def summary(self) -> Dict[str, float | int | str]:
        arrived = max(self.arrived_orders, 1)
        completed = max(self.completed_orders, 1)
        unfinished = sum(1 for order in self.orders.values() if not order.completed)
        all_tardiness = self._all_order_tardiness(self.horizon)
        provider_epochs = max(1, self.horizon * len(self.providers))
        result: Dict[str, float | int | str] = {
            "scenario": self.scenario,
            "scale": self.scale,
            "seed": self.seed,
            "observability": self.observability,
            "decisions_per_epoch": self.decisions_per_epoch,
            "waiting_mode": self.waiting_mode,
            "review_trigger_mode": self.review_trigger_mode,
            "backup_assignment_mode": self.backup_assignment_mode,
            "expected_arrival_reference": self.expected_arrival_reference,
            "arrived_orders": self.arrived_orders,
            "completed_orders": self.completed_orders,
            "unfinished_orders": unfinished,
            "unfinished_fraction": unfinished / arrived,
            "service_level": self.completed_orders / arrived,
            "completion_fraction": self.completed_orders / arrived,
            # Two distinct delivery metrics are reported.  The first uses all
            # arrived orders in the denominator and is therefore a fulfillment
            # metric.  The second conditions on completion and must not be
            # interpreted as equivalent to the first.
            "on_time_fulfillment_fraction": self.on_time_completed_orders / arrived,
            "on_time_rate_completed": self.on_time_completed_orders / completed,
            # Backward-compatible alias retained only for archived scripts.
            "on_time_completion_rate": self.on_time_completed_orders / arrived,
            "average_tardiness": all_tardiness / arrived,
            "average_tardiness_all_orders": all_tardiness / arrived,
            "horizon_censored_all_order_tardiness": all_tardiness / arrived,
            "average_tardiness_completed": self.total_tardiness_completed / completed,
            "total_overdue_exposure": self.total_overdue_exposure,
            "overdue_exposure_per_arrived_order": self.total_overdue_exposure / arrived,
            "total_cost": self.total_cost,
            "cost_per_arrived_order": self.total_cost / arrived,
            "cost_per_completed_order": self.total_cost / max(self.completed_orders, 1),
            "completed_work_units": sum(sum(op.work for op in order.operations) for order in self.orders.values() if order.completed),
            "productive_work_units": sum(op.cumulative_productive_work for order in self.orders.values() for op in order.operations),
            "cost_per_completed_work_unit": self.total_cost / max(sum(sum(op.work for op in order.operations) for order in self.orders.values() if order.completed), 1e-9),
            "cost_per_productive_work_unit": self.total_cost / max(sum(op.cumulative_productive_work for order in self.orders.values() for op in order.operations), 1e-9),
            "cost_per_on_time_fulfilled_order": self.total_cost / max(self.on_time_completed_orders, 1),
            "provider_switches": self.provider_switches,
            "proactive_provider_switches": self.proactive_provider_switches,
            "failure_provider_switches": self.failure_provider_switches,
            "backup_transfers": self.backup_transfers,
            "backup_initial_assignments": self.backup_initial_assignments,
            "backup_initial_share": self.backup_initial_assignments / max(self.backup_activations, 1),
            "backup_transfer_share": self.backup_transfers / max(self.backup_activations, 1),
            "same_provider_returns": self.same_provider_returns,
            "initial_assignments": self.initial_assignments,
            "keep_actions": self.keep_actions,
            "regular_provider_switches": self.provider_switches,
            "migrations": self.provider_switches + self.backup_transfers,
            "deferrals": self.deferrals,
            "extended_waits": self.extended_waits,
            "forced_idle_steps": self.forced_idle_steps,
            "backup_activations": self.backup_activations,
            "backup_failure_events": self.backup_failure_events,
            "repeated_work_added": self.repeated_work_added,
            "failure_events": self.failure_events,
            "scheduled_failure_events": self.scheduled_failure_events,
            "endogenous_failure_events": self.endogenous_failure_events,
            "failure_events_per_100_provider_epochs": 100.0 * self.failure_events / provider_epochs,
            "provider_switches_per_100_orders": 100.0 * self.provider_switches / arrived,
            "provider_switches_per_100_decisions": 100.0 * self.provider_switches / max(self.decision_count, 1),
            "decision_count": self.decision_count,
            "cumulative_objective": self.cumulative_objective,
            "objective_per_arrived_order": self.cumulative_objective / arrived,
            "remaining_work": self._remaining_work(),
            "remaining_work_per_arrived_order": self._remaining_work() / arrived,
            "repeated_work_per_arrived_order": self.repeated_work_added / arrived,
            "mean_backlog": sum(row["backlog"] for row in self.trajectory) / max(len(self.trajectory), 1),
            "peak_backlog": max([row["backlog"] for row in self.trajectory] or [0]),
            "mean_performance": sum(row["performance"] for row in self.trajectory) / max(len(self.trajectory), 1),
        }
        # Disruption-recovery descriptors are diagnostic resilience metrics, not
        # substitutes for delivery or cost endpoints.
        shock_start = self.plan.get("shock_start")
        shock_end = self.plan.get("shock_end")
        pre_rows = [r for r in self.trajectory if shock_start is not None and r["time"] < int(shock_start)]
        stress_rows = [r for r in self.trajectory if shock_start is not None and int(shock_start) <= r["time"] < int(shock_end or self.horizon)]
        post_rows = [r for r in self.trajectory if shock_end is not None and r["time"] >= int(shock_end)]
        baseline_perf = float(np.mean([r["performance"] for r in pre_rows[-10:]])) if pre_rows else float(result["mean_performance"])
        minimum_perf = float(min([r["performance"] for r in stress_rows] or [baseline_perf]))
        recovery_threshold = 0.95 * baseline_perf
        recovery_time = float(self.horizon - int(shock_end)) if shock_end is not None else 0.0
        if shock_end is not None:
            for r in post_rows:
                if r["performance"] >= recovery_threshold:
                    recovery_time = float(r["time"] - int(shock_end))
                    break
        result["pre_shock_performance"] = baseline_perf
        result["maximum_performance_loss"] = max(0.0, baseline_perf - minimum_perf)
        result["recovery_time"] = recovery_time
        result["cumulative_unmet_demand"] = float(sum(r["backlog"] for r in self.trajectory))
        result["post_shock_recovery_slope"] = (float(post_rows[-1]["performance"] - post_rows[0]["performance"]) / max(1.0, float(post_rows[-1]["time"] - post_rows[0]["time"]))) if len(post_rows) >= 2 else 0.0
        result.update(self._belief_metrics())
        # Emit a stable rectangular schema. Components not activated in an
        # episode are explicit zeros rather than absent CSV cells/NaN values.
        component_names = {
            "financial_cost", "defer_direct", "backup_direct",
            "migration_direct", "backlog", "tardiness", "all_order_overdue_exposure", "completion",
            "performance_loss", "terminal_unfinished_order",
            "terminal_remaining_work",
        } | set(self.objective_components_raw) | set(self.objective_components_weighted)
        for k in sorted(component_names):
            result[f"objective_raw_{k}"] = float(self.objective_components_raw.get(k, 0.0))
            result[f"objective_weighted_{k}"] = float(self.objective_components_weighted.get(k, 0.0))
        return result
