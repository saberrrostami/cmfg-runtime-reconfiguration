"""Delay-aware approximate belief-state estimator for provider health.

This remains an engineered assumed-density Gaussian summary, not an exact
posterior over the full POMDP. Delayed condition measurements are handled with a
fixed-lag innovation correction instead of being assimilated as if they were
current measurements.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Any
import math


def _clip(value: float, low: float, high: float) -> float:
    return min(high, max(low, float(value)))


@dataclass
class HealthBelief:
    mean: float
    variance: float
    shock_probability: float = 0.05
    measurement_age: int = 0


class BeliefTracker:
    """Transparent delay-aware assumed-density filter.

    The state summary contains provider-level Gaussian health moments and a
    demand-shock probability feature. Health and reliability measurements are
    assimilated sequentially. For a delayed measurement, the innovation is
    evaluated against the stored prediction from its source epoch and propagated
    to the current estimate with the persistence coefficient.
    """

    def __init__(self, provider_ids: Iterable[int], config: Mapping[str, Any] | None = None):
        c = dict(config or {})
        self.c = {
            "initial_mean": float(c.get("initial_mean", 0.90)),
            "initial_variance": float(c.get("initial_variance", 0.08)),
            "nominal_health": float(c.get("nominal_health", 0.955)),
            "persistence": float(c.get("persistence", 0.985)),
            "utilization_reference": float(c.get("utilization_reference", 0.45)),
            "utilization_damage": float(c.get("utilization_damage", 0.024)),
            "history_damage": float(c.get("history_damage", 0.010)),
            "rest_recovery": float(c.get("rest_recovery", 0.010)),
            "process_noise_base": float(c.get("process_noise_base", 0.014)),
            "process_noise_history": float(c.get("process_noise_history", 0.010)),
            "variance_min": float(c.get("variance_min", 0.012)),
            "variance_max": float(c.get("variance_max", 0.30)),
            "health_measurement_variance": float(c.get("health_measurement_variance", 0.055)),
            "measurement_age_variance": float(c.get("measurement_age_variance", 0.018)),
            "reliability_measurement_variance": float(c.get("reliability_measurement_variance", 0.075)),
            "alarm_threshold": float(c.get("alarm_threshold", 0.62)),
            "alarm_mean_shift": float(c.get("alarm_mean_shift", 0.12)),
            "alarm_variance_increment": float(c.get("alarm_variance_increment", 0.035)),
            "arrival_ewma_alpha": float(c.get("arrival_ewma_alpha", 0.22)),
            "shock_logistic_slope": float(c.get("shock_logistic_slope", 2.2)),
            "shock_logistic_center": float(c.get("shock_logistic_center", 1.65)),
            "fixed_lag_max": int(c.get("fixed_lag_max", 2)),
        }
        self.providers: Dict[int, HealthBelief] = {
            int(pid): HealthBelief(self.c["initial_mean"], self.c["initial_variance"])
            for pid in provider_ids
        }
        maxlen = max(2, self.c["fixed_lag_max"] + 2)
        self.prediction_history: Dict[int, deque[tuple[float, float]]] = {
            int(pid): deque([(self.c["initial_mean"], self.c["initial_variance"])], maxlen=maxlen)
            for pid in provider_ids
        }
        self.arrival_ewma = 0.0
        self.arrival_variance = 0.08

    def predict(self, provider_id: int, utilization: float, history_pressure: float) -> None:
        b = self.providers[provider_id]
        c = self.c
        u = max(0.0, float(utilization))
        h = max(0.0, float(history_pressure))
        rho = c["persistence"]
        nominal = c["nominal_health"]
        damage = c["utilization_damage"] * max(u - c["utilization_reference"], 0.0) + c["history_damage"] * h
        rest = c["rest_recovery"] * max(nominal - b.mean, 0.0) * max(
            0.0, 1.0 - u / max(c["utilization_reference"], 1e-9)
        )
        b.mean = _clip(rho * b.mean + (1.0 - rho) * nominal - damage + rest, 0.02, 0.999)
        b.variance = _clip(
            b.variance + c["process_noise_base"] + c["process_noise_history"] * h,
            c["variance_min"], c["variance_max"],
        )
        b.measurement_age += 1
        self.prediction_history[provider_id].append((b.mean, b.variance))

    def _delayed_gaussian_update(self, provider_id: int, z: float, variance: float, delay: int) -> None:
        b = self.providers[provider_id]
        c = self.c
        d = min(max(0, int(delay)), c["fixed_lag_max"], len(self.prediction_history[provider_id]) - 1)
        past_mean, past_variance = list(self.prediction_history[provider_id])[-(d + 1)]
        measurement_variance = max(float(variance), 1e-9)
        gain = past_variance / (past_variance + measurement_variance)
        propagation = c["persistence"] ** d
        innovation = float(z) - past_mean
        b.mean = _clip(b.mean + propagation * gain * innovation, 0.02, 0.999)
        variance_reduction = (propagation ** 2) * gain * past_variance
        b.variance = _clip(b.variance - variance_reduction, c["variance_min"], c["variance_max"])

    def update(self, provider_id: int, health_proxy: float | None, alarm: float,
               reliability_estimate: float | None, base_reliability: float,
               utilization: float, measurement_delay: int = 0,
               measurement_utilization: float | None = None) -> None:
        b = self.providers[provider_id]
        c = self.c
        delay = max(0, int(measurement_delay))
        source_utilization = float(utilization if measurement_utilization is None else measurement_utilization)
        if health_proxy is not None:
            self._delayed_gaussian_update(
                provider_id, float(health_proxy), c["health_measurement_variance"], delay
            )
            b.measurement_age = delay
        if reliability_estimate is not None:
            denominator = max(
                float(base_reliability) * math.exp(-0.025 * max(0.0, source_utilization)), 1e-6
            )
            indirect_health = _clip(
                (float(reliability_estimate) / denominator - 0.76) / 0.24, 0.02, 0.999
            )
            self._delayed_gaussian_update(
                provider_id, indirect_health, c["reliability_measurement_variance"], delay
            )
        # Alarm is generated at the current epoch, so it is a current signal.
        if float(alarm) > 0.5:
            b.mean = _clip(min(b.mean, c["alarm_threshold"]) - c["alarm_mean_shift"], 0.02, 0.999)
            b.variance = _clip(
                b.variance + c["alarm_variance_increment"], c["variance_min"], c["variance_max"]
            )

    def update_arrivals(self, arrivals: int, nominal_rate: float) -> None:
        alpha = self.c["arrival_ewma_alpha"]
        self.arrival_ewma = (1.0 - alpha) * self.arrival_ewma + alpha * float(arrivals)
        ratio = self.arrival_ewma / max(float(nominal_rate), 1e-9)
        score = 1.0 / (1.0 + math.exp(
            -self.c["shock_logistic_slope"] * (ratio - self.c["shock_logistic_center"])
        ))
        for belief in self.providers.values():
            belief.shock_probability = score

    def features(self, provider_id: int) -> tuple[float, float, float, float]:
        b = self.providers[provider_id]
        return b.mean, b.variance, b.shock_probability, min(b.measurement_age / 5.0, 1.0)
