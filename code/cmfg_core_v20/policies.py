"""Diagnostic and planner policies for the POMDP prototype.

OracleRollingHorizon is a privileged full-state heuristic diagnostic; it is neither a fair baseline nor a mathematical upper bound.
Estimated planners, BeliefGreedy and learned policies receive only current observations/beliefs and therefore satisfy the same-information comparison rule.
"""
from __future__ import annotations
from typing import Any, Dict, List
import copy
import math


class Policy:
    name = "policy"
    def choose(self, env, observation: Dict[str, Any], mask: List[bool]) -> int:
        raise NotImplementedError


class MemorylessObservationGreedy(Policy):
    name = "memoryless_observation_greedy"
    def choose(self, env, observation, mask):
        op = observation["current_operation"]
        if op is None:
            return 4
        scores = []
        candidates = sorted(
            [p for p in observation["providers"] if int(p["local_index"]) < 4
             and int(p["provider_id"]) // env.scale_cfg["providers_per_type"] == int(op["service_type"])],
            key=lambda row: int(row["local_index"]),
        )
        for action in range(4):
            if not mask[action]:
                continue
            p = candidates[action]
            reliability = float(p["reliability_estimate"] if p["reliability_estimate"] is not None else 0.88)
            runtime = float(p["runtime_time"] if p["runtime_time"] is not None else p["workload"] / max(p["capacity"], 1e-9))
            score = 0.24 * float(p["base_cost"]) + 0.34 * runtime + 0.34 * (1.0 - reliability) + 0.08 * float(p["utilization"])
            scores.append((score, action))
        if mask[5]:
            scores.append((0.92 + 0.06 * max(0, -float(op["slack"])), 5))
        if mask[4]:
            scores.append((0.55 + 0.10 * max(0, -float(op["slack"])), 4))
        return min(scores)[1] if scores else 4


class BeliefGreedy(Policy):
    name = "belief_greedy"
    def choose(self, env, observation, mask):
        scores = []
        for action in range(6):
            if not mask[action]:
                continue
            scores.append((env.estimate_action_cost(action, observation, oracle=False), action))
        return min(scores)[1] if scores else 4


class EstimatedRollingHorizon(Policy):
    name = "estimated_rolling_horizon"
    def __init__(self, horizon: int = 3, mismatch_penalty: float = 0.0):
        self.horizon = int(horizon)
        self.mismatch_penalty = float(mismatch_penalty)

    def choose(self, env, observation, mask):
        op = observation["current_operation"]
        if op is None:
            return 4
        scores = []
        for action in range(6):
            if not mask[action]:
                continue
            immediate = env.estimate_action_cost(action, observation, oracle=False)
            projected = 0.0
            if action < 4:
                candidates = env._provider_candidates(op["service_type"])
                p = candidates[action]
                obs_p = next(row for row in observation["providers"] if int(row["provider_id"]) == p.id)
                health = float(obs_p["belief_health_mean"])
                variance = float(obs_p["belief_health_variance"])
                shock = float(obs_p["belief_shock_probability"])
                workload = float(obs_p["workload"])
                for k in range(1, self.horizon + 1):
                    # Nominal model can be misspecified; this is deliberate.
                    health = max(0.02, health - (0.020 + self.mismatch_penalty) * min(1.5, workload / max(p.capacity * 3.5, 1e-9)) - 0.008 * shock)
                    workload = max(0.0, workload + 0.25 * shock - p.capacity / (1.0 + 0.75 * max(0, 1 - health)))
                    projected += (0.96 ** k) * (0.22 * workload + 0.32 * max(0, 0.65 - health) + 0.12 * variance)
            elif action == 4:
                projected = 0.18 * max(1.0, -float(op["slack"]) + 1.0)
            else:
                projected = 0.16
            scores.append((immediate + projected, action))
        return min(scores)[1] if scores else 4


class OracleRollingHorizon(Policy):
    name = "oracle_rolling_horizon"
    def __init__(self, horizon: int = 3):
        self.horizon = int(horizon)

    def choose(self, env, observation, mask):
        scores = []
        op = observation["current_operation"]
        if op is None:
            return 4
        for action in range(6):
            if not mask[action]:
                continue
            immediate = env.estimate_action_cost(action, observation, oracle=True)
            if action < 4:
                p = env._provider_candidates(op["service_type"])[action]
                health = p.true_health
                workload = p.workload
                projected = 0.0
                for k in range(1, self.horizon + 1):
                    health = max(0.02, health - 0.022 * min(1.5, workload / max(p.capacity * 3.5, 1e-9)))
                    workload = max(0.0, workload - p.capacity / (1.0 + 0.82 * max(0, 1 - health)))
                    projected += (0.96 ** k) * (0.20 * workload + 0.35 * max(0, 0.65 - health))
            else:
                projected = 0.10 if action == 5 else 0.22
            scores.append((immediate + projected, action))
        return min(scores)[1] if scores else 4

class EstimatedSimulationRollout(Policy):
    """Same-information simulation rollout using belief health and a nominal model.

    Future exogenous events are not revealed. This is the strong fair model-based
    comparator for the learned agents.
    """
    name = "estimated_simulation_rollout"
    def __init__(self, horizon: int = 3, discount: float = 0.97):
        self.horizon = int(horizon)
        self.discount = float(discount)

    def choose(self, env, observation, mask):
        if observation.get("current_operation") is None:
            return 4
        scores = []
        fallback = BeliefGreedy()
        for action in range(6):
            if not mask[action]:
                continue
            clone = copy.deepcopy(env)
            # Replace latent health by the common belief estimate.
            beliefs = {int(row["provider_id"]): float(row["belief_health_mean"])
                       for row in observation["providers"]}
            for provider in clone.providers:
                provider.true_health = beliefs.get(provider.id, provider.true_health)
            # Do not reveal scheduled future exogenous failures to the fair planner.
            clone.plan["failures"] = [event for event in clone.plan["failures"]
                                      if int(event["start"]) <= clone.time]
            clone.model_mismatch = 0.0
            clone._latest_observation = copy.deepcopy(observation)
            try:
                next_obs, reward, done, _ = clone.step(action)
            except ValueError:
                continue
            score = -reward
            discount = self.discount
            for _ in range(1, self.horizon):
                if done:
                    break
                next_mask = clone.action_mask(next_obs)
                next_action = fallback.choose(clone, next_obs, next_mask)
                next_obs, next_reward, done, _ = clone.step(next_action)
                score += discount * (-next_reward)
                discount *= self.discount
            scores.append((score, action))
        return min(scores)[1] if scores else 4


class FullInformationSimulationRollout(Policy):
    """Privileged full-information simulation rollout diagnostic.

    It uses latent health and the realized future event plan. It is not part of
    the fair ranking and is not claimed to be a mathematical upper bound.
    """
    name = "full_information_simulation_rollout"
    def __init__(self, horizon: int = 3, discount: float = 0.97):
        self.horizon = int(horizon)
        self.discount = float(discount)

    def choose(self, env, observation, mask):
        if observation.get("current_operation") is None:
            return 4
        scores = []
        fallback = OracleRollingHorizon(horizon=2)
        for action in range(6):
            if not mask[action]:
                continue
            clone = copy.deepcopy(env)
            clone.observability = "full"
            clone._latest_observation = clone.observe()
            try:
                next_obs, reward, done, _ = clone.step(action)
            except ValueError:
                continue
            score = -reward
            discount = self.discount
            for _ in range(1, self.horizon):
                if done:
                    break
                next_mask = clone.action_mask(next_obs)
                next_action = fallback.choose(clone, next_obs, next_mask)
                next_obs, next_reward, done, _ = clone.step(next_action)
                score += discount * (-next_reward)
                discount *= self.discount
            scores.append((score, action))
        return min(scores)[1] if scores else 4

class MonteCarloEstimatedRollingHorizon(Policy):
    """Strong same-information rolling-horizon comparator.

    It receives only the same current observation and belief variables as the learned policies.
    For each feasible current action it performs several short nominal-model
    rollouts, randomizing hidden health around the belief posterior and hiding
    all unrevealed future exogenous events. It is deliberately stronger than the
    earlier single-trajectory analytical planner while remaining non-oracle.
    """
    name = "mc_estimated_rolling_horizon"

    def __init__(self, horizon: int = 4, rollouts: int = 3, discount: float = 0.97,
                 mismatch_assumption: float = 0.08):
        self.horizon = int(horizon)
        self.rollouts = int(rollouts)
        self.discount = float(discount)
        self.mismatch_assumption = float(mismatch_assumption)

    def choose(self, env, observation, mask):
        if observation.get("current_operation") is None:
            return 4
        fallback = BeliefGreedy()
        scored = []
        provider_rows = {int(r["provider_id"]): r for r in observation["providers"]}
        for action in range(6):
            if not mask[action]:
                continue
            rollout_scores = []
            for rep in range(self.rollouts):
                clone = copy.deepcopy(env)
                # Construct a planner-only random field independent of the realized
                # environment field. The same posterior sample is used across
                # candidate actions for a given rollout replicate (CRN within the
                # planner), while no future realized arrival/failure tape is exposed.
                from random_field import IndexedRandomField
                planner_seed = env.random_field.uint64("planner_rollout", env.time, rep)
                planner_field = IndexedRandomField(planner_seed)
                clone.random_field = planner_field
                clone.plan["failures"] = []
                clone.model_mismatch = self.mismatch_assumption
                # Future arrivals are generated online from the planner-only indexed field;
                # no realized or pre-sampled environment arrival tape is copied.
                # Sample latent health from the current posterior, not the truth.
                for provider in clone.providers:
                    row = provider_rows.get(provider.id)
                    if row is None:
                        continue
                    mean = float(row["belief_health_mean"])
                    var = max(1e-5, float(row["belief_health_variance"]))
                    sampled = planner_field.normal(
                        mean, math.sqrt(var), "planner_health", provider.id)
                    provider.true_health = min(0.999, max(0.02, float(sampled)))
                clone._latest_observation = copy.deepcopy(observation)
                try:
                    next_obs, reward, done, _ = clone.step(action)
                except ValueError:
                    continue
                total = -float(reward)
                disc = self.discount
                for _ in range(1, self.horizon):
                    if done:
                        break
                    next_mask = clone.action_mask(next_obs)
                    next_action = fallback.choose(clone, next_obs, next_mask)
                    next_obs, next_reward, done, _ = clone.step(next_action)
                    total += disc * (-float(next_reward))
                    disc *= self.discount
                rollout_scores.append(total)
            if rollout_scores:
                # Mean plus a small risk premium on dispersion.
                mean = sum(rollout_scores) / len(rollout_scores)
                if len(rollout_scores) > 1:
                    variance = sum((x - mean) ** 2 for x in rollout_scores) / (len(rollout_scores) - 1)
                else:
                    variance = 0.0
                scored.append((mean + 0.10 * math.sqrt(max(0.0, variance)), action))
        return min(scored)[1] if scored else 4

class RobustEstimatedRollingHorizon(Policy):
    """Fast same-information robust rolling-horizon planner.

    Uses the shared belief state, multi-step workload/health projections,
    uncertainty penalties, and explicit costs for defer/backup/migration. It is
    stronger than the earlier nominal RH but avoids privileged latent-state access.
    """
    name = 'robust_estimated_rh'
    def __init__(self, horizon: int = 6, discount: float = 0.96, mismatch_radius: float = 0.12):
        self.horizon=int(horizon); self.discount=float(discount); self.mismatch_radius=float(mismatch_radius)
    def choose(self, env, observation, mask):
        op=observation.get('current_operation')
        if op is None:return 4
        candidates=env._provider_candidates(op['service_type'])
        rows={int(r['provider_id']):r for r in observation['providers']}
        scores=[]
        for action in range(6):
            if not mask[action]:continue
            immediate=env.estimate_action_cost(action,observation,oracle=False)
            projected=0.0
            if action<4:
                p=candidates[action];r=rows[p.id]
                health=float(r['belief_health_mean']);var=float(r['belief_health_variance'])
                workload=float(r['workload']);shock=float(r['belief_shock_probability'])
                assigned_current=op.get('assigned_provider')
                migration=float(assigned_current is not None and int(assigned_current)!=p.id)
                for k in range(1,self.horizon+1):
                    util=min(1.5,workload/max(p.capacity*3.5,1e-9))
                    adverse=self.mismatch_radius*(0.5+var+shock)
                    health=max(.02,health-(.018+adverse)*max(0,util-.25)-.010*shock-.012*migration*(k==1))
                    service=p.capacity/(1+.34*util+.82*max(0,1-health))
                    incoming=.18+.28*shock
                    workload=max(0,workload+incoming-service)
                    failure_risk=max(0,.62-health)**2+.08*util**2+.12*var
                    projected+=(self.discount**k)*(.20*workload+.34*failure_risk+.16*max(0,.68-health)+.05*var)
            elif action==4:
                slack=float(op['slack']);vals=[float(row['belief_health_variance']) for row in observation['providers']];unc=sum(vals)/max(len(vals),1)
                projected=.28+.20*max(0,-slack)+.22*max(0,1.5-slack)-.12*unc
            else:
                projected=.20+.08*max(0,-float(op['slack']))
            scores.append((immediate+projected,action))
        return min(scores)[1] if scores else 4
