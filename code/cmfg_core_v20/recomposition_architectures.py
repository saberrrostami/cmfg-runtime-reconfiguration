"""Capability contracts and legacy-compatible static policy wrapper for V20."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict
from .information_boundary import InformationBoundaryAdapter


ARCHITECTURES = {
    "static_precommitment": dict(dynamic_initial=False, failure_switch=False, proactive_switch=False,
                                 discretionary_wait=False, elastic_backup=False),
    "online_assignment": dict(dynamic_initial=True, failure_switch=False, proactive_switch=False,
                              discretionary_wait=False, elastic_backup=False),
    "failure_recomposition": dict(dynamic_initial=True, failure_switch=True, proactive_switch=False,
                                  discretionary_wait=False, elastic_backup=False),
    "proactive_recomposition": dict(dynamic_initial=True, failure_switch=True, proactive_switch=True,
                                    discretionary_wait=False, elastic_backup=False),
}


@dataclass
class NestedRecompositionPolicy:
    architecture: str
    information_boundary: str = "current_observation"

    def __post_init__(self) -> None:
        if self.architecture not in ARCHITECTURES:
            raise ValueError(self.architecture)
        self.permissions = ARCHITECTURES[self.architecture]
        self.adapter = InformationBoundaryAdapter(self.information_boundary)

    def choose(self, env: Any, observation: Dict[str, Any], physical_mask: list[bool]) -> int:
        view = self.adapter.transform(env, observation)
        op = observation.get("current_operation")
        if op is None:
            return env.ACTION_DEFER
        candidates = env._provider_candidates(int(op["service_type"]))
        allowed = list(physical_mask)

        if not self.permissions["elastic_backup"]:
            allowed[env.ACTION_BACKUP] = False

        assigned = op.get("assigned_provider")
        previous = op.get("previous_provider")
        target = assigned if assigned is not None else previous
        current_slots = [idx for idx, provider in enumerate(candidates)
                         if target is not None and provider.id == int(target)]
        initial = target is None
        reason = str(op.get("review_reason", "initial"))

        if initial and not self.permissions["dynamic_initial"]:
            static_id = op.get("static_provider_id")
            allowed = [False] * len(allowed)
            for idx, provider in enumerate(candidates):
                if static_id is not None and provider.id == int(static_id) and physical_mask[idx]:
                    allowed[idx] = True
            # A static composition waits if its committed provider is not feasible.
            allowed[env.ACTION_DEFER] = physical_mask[env.ACTION_DEFER]
        elif not initial:
            permit_alternative = (
                reason == "failure" and self.permissions["failure_switch"]
            ) or (
                reason == "proactive" and self.permissions["proactive_switch"]
            )
            if not permit_alternative:
                for idx in range(min(4, len(candidates))):
                    if idx not in current_slots:
                        allowed[idx] = False

        feasible_nonwait = [a for a, ok in enumerate(allowed) if ok and a != env.ACTION_DEFER]
        if not self.permissions["discretionary_wait"] and feasible_nonwait:
            allowed[env.ACTION_DEFER] = False

        feasible = [a for a, ok in enumerate(allowed) if ok]
        if not feasible:
            if physical_mask[env.ACTION_DEFER]:
                return env.ACTION_DEFER
            raise RuntimeError(f"No architecture-feasible action: {self.architecture}")
        return min((env.estimate_action_cost(action, view, oracle=False), action)
                   for action in feasible)[1]
