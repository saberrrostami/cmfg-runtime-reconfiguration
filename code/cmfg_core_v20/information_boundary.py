"""Controlled information boundaries for the V20 policy-library design.

Every boundary maps the same physical observation object into a canonical
policy-facing schema. The common policy then uses identical action scoring,
permissions and fallback logic. This prevents raw health/reliability fields from
leaking into nominally restricted variants.
"""
from __future__ import annotations
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Dict
import copy
import math
import numpy as np

BOUNDARIES = (
    "latent_state_access",
    "approximate_belief",
    "history_window",
    "current_observation",
    "no_prognostic_condition",
)


def _clip(value: float, low: float = 0.02, high: float = 0.999) -> float:
    return min(high, max(low, float(value)))


def _health_from_reliability(reliability: float | None, base_reliability: float,
                             utilization: float) -> float | None:
    if reliability is None:
        return None
    denominator = max(float(base_reliability) * math.exp(-0.025 * max(0.0, utilization)), 1e-6)
    return _clip((float(reliability) / denominator - 0.76) / 0.24)


def _reliability_from_health(health: float, base_reliability: float, utilization: float) -> float:
    return min(float(base_reliability), max(
        0.50,
        float(base_reliability) * (0.76 + 0.24 * _clip(health))
        * math.exp(-0.025 * max(0.0, float(utilization))),
    ))


@dataclass
class InformationBoundaryAdapter:
    boundary: str
    window: int = 4

    def __post_init__(self) -> None:
        if self.boundary not in BOUNDARIES:
            raise ValueError(f"Unknown information boundary: {self.boundary}")
        self._history = defaultdict(lambda: deque(maxlen=int(self.window)))
        self._last_history_epoch: Dict[int, int] = {}

    def _current_estimate(self, row: Dict[str, Any]) -> tuple[float, float]:
        hp = row.get("health_proxy")
        if hp is not None:
            return _clip(float(hp)), 0.0
        indirect = _health_from_reliability(
            row.get("reliability_estimate"), float(row.get("base_reliability", 0.95)),
            float(row.get("utilization", 0.0)),
        )
        if indirect is not None:
            return indirect, 0.08
        return 0.90, 0.10

    def transform(self, env: Any, observation: Dict[str, Any]) -> Dict[str, Any]:
        out = copy.deepcopy(observation)
        out["information_boundary"] = self.boundary
        # Strict policy-facing boundary: remove scenario/regime/experimental labels recursively.
        forbidden = {"scenario", "scenario_family", "experimental_scenario_family", "regime", "shock_start", "shock_end", "shock_multiplier", "scheduled_failure_plan"}
        def scrub(obj):
            if isinstance(obj, dict):
                for key in list(obj):
                    if key in forbidden or any(token in key.lower() for token in ("experimental_scenario", "future_event", "failure_plan")):
                        obj.pop(key, None)
                    else:
                        scrub(obj[key])
            elif isinstance(obj, list):
                for item in obj: scrub(item)
        scrub(out)
        true_provider = {provider.id: provider for provider in env.providers}

        for row in out.get("providers", []):
            pid = int(row["provider_id"])
            provider = true_provider[pid]
            util = float(row.get("utilization", 0.0))
            base_rel = float(row.get("base_reliability", provider.base_reliability))

            if self.boundary == "latent_state_access":
                mean = float(provider.true_health)
                variance = 0.0
                reliability = float(env._runtime_reliability(provider))
                row["workload"] = float(provider.workload)
                row["utilization"] = float(provider.utilization)
                row["recovery_remaining"] = float(provider.recovery_remaining)
                row["health_proxy"] = mean
                row["alarm"] = float(mean < float(env.config["belief_filter"].get("alarm_threshold", 0.62)))
                row["belief_shock_probability"] = float(env.hidden_regime == "stress")
                row["latent_regime"] = env.hidden_regime
                row["true_health"] = mean
            elif self.boundary == "approximate_belief":
                mean = _clip(float(row.get("belief_health_mean", 0.90)))
                variance = max(0.0, min(0.30, float(row.get("belief_health_variance", 0.08))))
                reliability = _reliability_from_health(mean, base_rel, util)
                # Remove raw current-condition measurements from the policy view.
                row["health_proxy"] = None
                row["alarm"] = 0.0
                row.pop("true_health", None)
            elif self.boundary == "history_window":
                current, _ = self._current_estimate(row)
                epoch = int(observation.get("time", 0))
                # The adapter can be consulted once for review timing and again
                # for action selection in the same epoch. Store one measurement
                # per provider and epoch so the history window is not duplicated.
                if self._last_history_epoch.get(pid) != epoch:
                    self._history[pid].append(current)
                    self._last_history_epoch[pid] = epoch
                values = np.asarray(list(self._history[pid]), dtype=float)
                weights = np.arange(1, len(values) + 1, dtype=float)
                weights /= weights.sum()
                mean = float(np.dot(weights, values))
                if len(values) > 1:
                    trend = float(values[-1] - values[0])
                    mean = _clip(mean + 0.35 * min(0.0, trend))
                    variance = float(np.var(values, ddof=1))
                else:
                    variance = 0.025
                variance = max(0.005, min(0.30, variance))
                reliability = _reliability_from_health(mean, base_rel, util)
                row["health_proxy"] = None
                row["alarm"] = 0.0
                row["belief_shock_probability"] = 0.0
                row.pop("true_health", None)
            elif self.boundary == "current_observation":
                mean, variance = self._current_estimate(row)
                reliability = row.get("reliability_estimate")
                if reliability is None:
                    reliability = _reliability_from_health(mean, base_rel, util)
                row["belief_shock_probability"] = 0.0
                row.pop("true_health", None)
            else:  # no_prognostic_condition
                mean = float(env.config["belief_filter"].get("initial_mean", 0.90))
                variance = float(env.config["belief_filter"].get("initial_variance", 0.08))
                reliability = base_rel
                row["health_proxy"] = None
                row["alarm"] = 0.0
                row["measurement_age"] = 0.0
                row["belief_shock_probability"] = 0.0
                row.pop("true_health", None)

            row["belief_health_mean"] = _clip(mean)
            row["belief_health_variance"] = max(0.0, min(0.30, float(variance)))
            row["reliability_estimate"] = float(reliability)
            row["information_boundary"] = self.boundary

        return out

    def review_risk(self, env: Any, observation: Dict[str, Any], provider_id: int) -> float:
        """Representation-specific observable risk for the end-to-end experiment."""
        transformed = self.transform(env, observation)
        row = next(r for r in transformed["providers"] if int(r["provider_id"]) == int(provider_id))
        health_risk = max(0.0, 0.75 - float(row["belief_health_mean"]))
        uncertainty = float(row["belief_health_variance"])
        pressure = min(1.0, float(row.get("utilization", 0.0)) / 1.2)
        return min(1.0, max(0.0, 0.45 * health_risk + 0.25 * uncertainty + 0.30 * pressure))


class SameLogicInformationPolicy:
    """One transparent action scorer used across all information boundaries."""

    def __init__(self, boundary: str, window: int = 4):
        self.adapter = InformationBoundaryAdapter(boundary, window=window)
        self.boundary = boundary

    def choose(self, env: Any, observation: Dict[str, Any], mask: list[bool]) -> int:
        view = self.adapter.transform(env, observation)
        feasible = [action for action, allowed in enumerate(mask) if allowed]
        if not feasible:
            raise RuntimeError("No feasible action under the common mask")
        return min((env.estimate_action_cost(action, view, oracle=False), action)
                   for action in feasible)[1]
