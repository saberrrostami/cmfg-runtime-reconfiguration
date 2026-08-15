# V20 unified POMDP and simulator specification

## 1. Scope and status

This document is the single scientific specification for V20. It defines the model implemented in `code/cmfg_core_v20`, the effective experimental configuration, the controller-facing observation contract and the reported estimands. The controllers are evaluation instruments; V20 does not claim an exact POMDP solution, a new optimizer or a new learning algorithm.

## 2. Family of finite-horizon POMDPs

For model index θ = (scale, scenario family), the environment is

`M_θ = (S, A, T_θ, R, Ω, O, γ, μ₀, H)`.

The four scenario families are normal, demand shock, disruption and compound. They define a family of kernels through demand-shock availability, scheduled-failure fraction and the endogenous hazard multiplier. The model index is fixed for an episode and is not supplied to ordinary policies.

### 2.1 State separation

The complete simulator state is separated into three scientifically distinct objects.

1. **Physical latent state X_t**: time and decision slot; every order and operation; remaining and completed work; precedence status; ordered ready/provider/backup queues; provider health, availability, recovery clock, workload, utilization and history summaries; backup-pool health and recovery; cooldown, migration count and assignment state.
2. **Persistent hidden exogenous state Z_t**: sampled shock start, shock end and shock multiplier; the remaining scheduled provider-failure events with provider, start time and duration; current hidden regime.
3. **Controller information state I_t**: delayed/noisy measurement history, approximate belief moments and arrival-rate memory. This is not part of physical state and is included only for controllers that use history or belief.

The RNG seed and hash-indexed common-random-number metadata form an audit state only. They are not policy observations.

`S_t = (X_t, Z_t)` is Markov under the hash-indexed innovation process. `I_t` is controller memory derived from past observations.

## 3. Demand and shock process

Arrivals are generated online at each physical epoch:

`N_t ~ Poisson(λ_t)`

where

`λ_t = λ_scale × m_t`,

and `m_t = shock_multiplier` during the hidden shock interval and 1 otherwise. No future-arrival array is sampled or exposed.

For demand-shock and compound episodes, shock start, duration and multiplier are sampled at episode initialization and included in `Z_t`. They are never present in the policy observation.

The reward normalizer is a deterministic ex-ante reference, not the realized number of future arrivals:

`A_ref(θ) = λ_scale × H_A + λ_scale × D_ref × (M_ref − 1)`

for shock scenarios, and `A_ref(θ) = λ_scale × H_A` otherwise, where `D_ref=H_A(d0+d1)/2` and `M_ref=(m0+m1)/2`. This is a deterministic ex-ante reference, not the exact clipped-arrival expectation.

## 4. Provider processing, health and failure

For regular provider p with capacity c_p, utilization u_(p,t) and health h_(p,t), the effective processing rate is

`v_(p,t) = c_p / (1 + α_u min(u_(p,t),1.5) + α_h max(0,1−h_(p,t)))`,

with `α_u = 0.34` and `α_h = 0.82`.

Runtime reliability used in observations is

`r_(p,t) = min(r_p^base, max(0.72, r_p^base × (0.76 + 0.24 h_(p,t)) × exp(−0.025 u_(p,t))))`.

The latent-health transition is

`h_(p,t+1) = clip_[0.02,0.999](ρ h_(p,t) + (1−ρ) h_p^nom − d_(p,t) + q_(p,t) + ε_(p,t))`,

where `ε_(p,t) ~ Normal(0,σ_h²)`, low-utilization rest recovery is

`q_(p,t) = κ_r max(0,h_p^nom−h_(p,t)) max(0,1−u_(p,t)/u_rest)`,

and damage combines current utilization, recent assignment pressure and migration-in pressure:

`d_(p,t) = s_p g_t [κ_u(1+δ)max(0,u_(p,t)−0.35) + κ_H(1+0.75δ)P_(p,t) + κ_M(1+δ)min(2,M_(p,t))]`.

`δ=0.1` is the fixed mismatch factor. `g_t = 1 + (0.35+δ)1{stress} + 0.15 1{recovery}`.

Recent pressure is the implemented finite-history statistic:

`P_(p,t) = Σ_(k=1)^3 a_(p,t−k) + 0.35 Σ_(k=1)^10 a_(p,t−k)`.

Endogenous failure intensity is

`ζ_(p,t) = m_θ(1+1.4δ)[ζ_0 + κ_C max(0,1−r_p^base) + κ_h max(0,0.62−h_(p,t))² + κ_u^F min(u_(p,t),1.5)² + κ_P P_(p,t)²]`,

and the one-epoch failure probability is

`Pr(F_(p,t)=1 | S_t) = 1 − exp(−ζ_(p,t))`.

Repair duration is discrete uniform on the configured bounds. Scheduled disruptions are sampled at initialization and retained in `Z_t` until their start time. Their inclusion in latent state closes the Markov-consistency defect identified in the previous version.

## 5. Operation and migration dynamics

Each order contains three precedence-constrained operations. An operation becomes ready only after its predecessor completes. The focal operation is FIFO among operations whose decision time has arrived.

A resource transfer adds setup and repeated work:

`W_remaining^+ = W_remaining + W_setup + φ_loss × W_processed_since_assignment`.

Work conservation is audited using

`Original work + Migration setup work + Repeated work = Productive work + Remaining work`.

Migration is allowed only for interruptible operations, below the migration cap and outside cooldown. Failure-released operations return to the ready-queue tail. Noninterruptible operations remain with the failed provider until recovery.

## 6. Elastic-capacity mechanisms

The backup pool is finite, delayed and potentially fallible. V20 separates three mechanisms:

- **Overflow-only**: backup is feasible only for never-assigned operations.
- **Transfer-only**: backup is feasible only for previously assigned or failure-released operations.
- **Combined**: both uses are feasible.

A transfer to backup incurs activation cost and, under the effective configuration, migration cost and transfer loss. An initial overflow assignment incurs activation cost but no transfer loss. Initial and transferred uses are recorded separately.

## 7. Observation kernel

The ordinary policy observation contains time, decision-slot fraction, scale, ready/arrival/completion counts, an arrival-rate estimate, the current operation and provider measurements. It contains no scenario label, shock parameter, true health, scheduled event list or future random draw.

For non-full observability, provider measurements are generated with configured Gaussian noise, a delay of 0–2 epochs and Bernoulli missingness. Provider alarm sensitivity and false-positive rate depend on hidden health. The observation kernel therefore maps `S_t` to delayed/noisy provider measurements; the approximate-belief filter is controller memory derived from these observations.

A recursive boundary scrub removes any scenario/regime/future-event/failure-plan keys before information-boundary adaptation. Tests verify the schema and that ordinary controllers do not consume hidden fields.

## 8. Action space and capability permissions

The physical action vector has six entries:

- slots 0–3: assign, keep or migrate to the corresponding provider candidate;
- slot 4: defer an unassigned or failure-released operation by one decision epoch;
- slot 5: activate backup when the active backup mode permits the operation type.

Physical feasibility is common to all policies. Capability permissions then restrict failure reviews, proactive reviews and backup mode.

The proactive primary design uses `shared_periodic` review every 3 physical epochs, up to 3 decision slots per epoch. KEEP is an explicit current-provider action and consumes a decision slot. Infeasible-action fallback is identical across policies.

## 9. Event timing

At the beginning of physical epoch t, the simulator executes:

1. update hidden regime from hidden shock state;
2. activate scheduled failures due at t;
3. sample and release online arrivals;
4. generate delayed/noisy measurements and update controller information state;
5. enqueue eligible periodic proactive reviews;
6. make up to 3 sequential decisions;
7. process regular-provider and backup queues;
8. record operating, activation and migration costs;
9. update health and sample endogenous failures;
10. decrement cooldown and advance to t+1.

At the horizon, unfinished-order and remaining-work penalties are applied. No additional physical transition or belief prediction is performed after termination.

## 10. Realized evaluation objective

The scalar realized objective is secondary. For epoch t,

`J_t = w_c C_t + w_b B_t + w_τ ΔT_t + w_d D_t + w_e E_t + w_m M_t + w_q(1−Performance_t)`

with terminal unfinished-order and remaining-work terms. Coefficients are read only from `config_v20.json`; completion credit is zero. `ΔT_t` is incremental overdue exposure over all arrived orders, including unfinished orders. Normalized reward is

`R_t = −J_t / max(A_ref(θ),1)`.

The controller action score is not the reward. The primary scientific evidence uses raw KPI endpoints rather than this scalarization.

## 11. Controller scoring functions

For a feasible action, the common feature vector includes predicted financial cost `F`, predicted delay `L`, failure-risk proxy `Q`, utilization `U`, migration indicator `M`, slack `S` and workload/lookahead proxy `G`.

- Myopic: `Score = w_c F + w_d L + w_r Q + w_u U + (w_m+h)M`.
- Reliability/slack: `Score = 0.55w_rQ + w_s[max(0,−S)+1/max(1,S+2)] + 0.35w_dL + 0.25w_cF + w_uU + (w_m+h)M`.
- Bounded assignment search: deterministic bounded enumeration of the focal operation and up to two additional ready operations, minimizing the sum of `w_cF + w_dL + w_rQ + w_gG + w_uU + (w_m+h)M`.

For proactive switching, a new action must pass both the configured current-risk threshold and minimum net-gain threshold.

## 12. Matched contrasts and benchmark contrasts

For each controller family × scale, one anchor parameter vector is selected before holdout and held fixed across seven capabilities. The matched-static counterpart uses the same scorer, anchor, action logic and information boundary but freezes provider rows at the first decision. Online assignment uses current provider rows. Thus the primary A contrast estimates the performance change from frozen to runtime-updated provider state within the evaluated controller family.

Capacity-balanced, equal-share and reliability-capacity static plans are retained as separate engineered benchmark comparisons. They are not described as pure capability effects.

## 13. Primary endpoints

1. `cost_per_completed_work_unit = total cost / original work of completed orders`;
2. `completion_fraction = completed orders / arrived orders`;
3. `horizon_censored_all_order_tardiness = Σ_j max(0,min(C_j,H)−d_j) / arrived orders`, where unfinished orders use H;
4. `on_time_fulfillment_fraction = orders completed by due date / arrived orders`.

Secondary metrics include cost per completed order, cost per on-time fulfilled order, remaining work, on-time rate among completed orders, migration and repeated work, backup use decomposition, maximum performance loss, recovery time and cumulative unmet demand.

## 14. Inference and boundaries

Thirty fresh master seeds are independent resampling units. Twelve scale × regime cells remain fixed and equally weighted within each seed. Effects are paired B−A contrasts. Pointwise 95% BCa intervals use deterministic SHA-256 seeds with a deterministic percentile fallback for degenerate contrasts. Monte Carlo sign-flip P values are Holm-adjusted within prespecified confirmatory families. The intervals are pointwise and are not multiplicity-adjusted.

The information analysis is secondary and estimates only best observed performance within the evaluated finite policy library. Robustness points are prespecified illustrative stress points and remain exploratory.


## V20.1 clarification: arrival and information-state boundaries

- `H_A=round(0.8H)` is the arrival horizon; arrivals are generated online only for `t < H_A`.
- `H_C=H-H_A` is an arrival-free clearance horizon during which processing, repair, migration, backup activation, and KPI accounting continue.
- The deterministic objective normalizer uses `H_A`: `A_ref=lambda_scale H_A + lambda_scale D_ref(M_ref-1)` for shock models, with `D_ref=H_A(d0+d1)/2`. It is not described as the exact expected realized arrival count.
- `B_env_t`, the generated-measurement buffer needed by the delayed-observation kernel, belongs to the augmented Markov state. Policy-retained history, arrival-rate memory, and approximate-belief moments form the separate controller information state `I_t`.
- Static-matched freezes only first-decision provider measurement rows. Time, orders, queues, operations, and other observable summaries continue to evolve.

## V20.2 secondary diagnostic extensions (primary design unchanged)

The primary V20 experiment, controller anchors, confirmatory contrasts, 30 master seeds, and 12 scale-regime cells are unchanged. Two bounded secondary diagnostics were added only to test interpretation of the existing mechanism results.

1. **Clearance-horizon diagnostic.** The realized arrival stream, arrival cutoff `H_A`, hidden shock clocks, scheduled failures, controller anchors, and all policy parameters remain fixed. Only the post-arrival evaluation horizon is extended from the primary `H_C` to `H_C+0.2H` and `H_C+0.4H`. This distinguishes persistent migration/congestion effects from a purely finite-horizon truncation artefact. It uses four focal shock-loaded cells, three controller families, three policies, three clearance levels, and ten fresh diagnostic seeds, yielding 1,080 successful episodes.
2. **Transfer-only one-factor diagnostic.** Relative to the executed Transfer-only baseline, exactly one factor is changed at a time: activation delay (0 or 3 epochs), backup capacity (80% or 120% of baseline), or activation cost (50% or 200% of baseline). All other controller and environment settings remain fixed. The design uses the same four focal cells, three controller families, seven conditions, and ten robustness seeds, yielding 840 successful episodes.

These diagnostics are secondary, use pointwise paired intervals, introduce no new confirmatory multiplicity family, and were not used for controller selection, retuning, or expansion of the main claim scope.
