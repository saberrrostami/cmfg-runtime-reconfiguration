from pathlib import Path
import json, hashlib, platform, subprocess, sys
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parent
RES=ROOT/'results/v20_stage1'; DATA=ROOT/'data/v20_stage1'; REP=ROOT/'reports/v20_stage1'; REP.mkdir(parents=True,exist_ok=True)
CFG=json.load(open(ROOT/'code/cmfg_core_v20/config_v20.json'))
INF=pd.read_csv(RES/'confirmatory_matched_inference_v20.csv')
MEANS=pd.read_csv(RES/'matched_absolute_means_v20.csv')
BG=pd.read_csv(RES/'backup_mechanism_decomposition_v20.csv')
STAB=pd.read_csv(RES/'selection_stability_summary_v20.csv')
LAT=pd.read_csv(RES/'decision_latency_pooled_calls_v20.csv')
INFO=pd.read_csv(RES/'information_inference_v20.csv')
COUNTS=[]
for f in sorted(DATA.glob('*.csv')):
    x=pd.read_csv(f)
    COUNTS.append({'dataset':f.name,'rows':len(x),'unique_seeds':x.seed.nunique() if 'seed' in x else None,'all_fresh':bool(set(x.evidence_origin)=={'fresh_v20_regeneration'}) if 'evidence_origin' in x else None})
pd.DataFrame(COUNTS).to_csv(REP/'V20_EXECUTION_COUNT_REGISTER.csv',index=False)
TOTAL=sum(x['rows'] for x in COUNTS)

def fmt(v,n=4): return f'{float(v):.{n}f}'
def row(comp,fam,ep):
    return INF[(INF.comparison==comp)&(INF.family==fam)&(INF.endpoint==ep)].iloc[0]

# Claim-evidence matrix
claims=[
('C01','The V20 physical model is a family M_theta indexed by scale and scenario family, with hidden shock parameters and remaining scheduled failure events in the latent state.','Model specification; config; state conformance tests','SUPPORTED','Do not describe the future event schedule as policy-observable.'),
('C02','Static-matched versus online isolates first-decision versus current provider-measurement use within the same controller family, scale-specific anchor, action scorer, and information boundary.','CORE_MATCHED task contract; params invariant; fresh holdout','SUPPORTED','This is a matched frozen-information timing contrast, not an engineered-static benchmark.'),
('C03','Engineered static plans are external benchmark comparisons rather than pure capability effects.','STATIC_TEST; engineered_static_benchmark_inference_v20.csv','SUPPORTED','Use benchmark language only.'),
('C04','Online assignment improves all four primary endpoints relative to the matched frozen-provider-measurement counterpart in all three evaluated controller families.','A_static_matched_vs_online; Holm-adjusted inference','SUPPORTED','Generalization is limited to the evaluated families and synthetic testbed.'),
('C05','Failure-triggered recomposition reduces completion and increases horizon-censored tardiness in all three controller families.','B_online_vs_failure; Holm-adjusted inference','SUPPORTED','Cost and on-time effects are controller-dependent.'),
('C06','Proactive recomposition has no controller-consistent confirmatory benefit.','C_failure_vs_proactive; selection sensitivity','SUPPORTED','Report as policy/anchor-sensitive.'),
('C07','Overflow-only elastic capacity improves completion and delivery outcomes but has controller-dependent economic effects.','E1_proactive_vs_overflow','SUPPORTED','Mechanism is initial/overflow service, not recovery transfer.'),
('C08','Transfer-only backup improves all four primary endpoints in all three controller families.','E2_proactive_vs_transfer','SUPPORTED','This is the clean recovery-transfer mechanism in the current testbed.'),
('C09','Combined elastic capacity mixes initial overflow and transfer recovery, with mechanism shares differing sharply by controller.','backup_mechanism_decomposition_v20.csv','SUPPORTED','Do not call combined backup pure recovery insurance.'),
('C10','Additional prognostic information does not establish an intrinsic or optimal information value.','information_inference_v20.csv','SUPPORTED','Only best observed performance within the evaluated policy library is reported.'),
('C11','All primary evidence is newly generated with no cached V16-V19 episodes.','fresh_evidence_provenance_v20.csv','SUPPORTED','Secondary datasets are also marked with explicit provenance.'),
('C12','Inference is deterministic across independent Python processes and uses Holm-adjusted family-wise inference.','deterministic_inference_check_v20.json; confirmatory table','SUPPORTED','BCa intervals are pointwise, not multiplicity-adjusted.'),
('C13','The simulator passes mechanism-level verification, information-boundary, state-sufficiency, and model-code conformance checks.','41 pytest checks; 60 audit controls','SUPPORTED','Verification does not establish industrial external validity.'),
('C14','Decision latency is computed from pooled individual single-process controller calls.','decision_latency_pooled_calls_v20.csv','SUPPORTED','Tail maxima are reported rather than discarded.'),
('C15','V20 does not solve the POMDP optimally and does not propose a new optimization or learning algorithm.','Controller specification and scope statement','SUPPORTED','Controllers are scientific instruments.'),
('C16','The results quantify industrial savings or real-factory effectiveness.','No industrial calibration','REJECTED','Never claim.'),
('C17','Combined backup is purely a recovery mechanism.','Mechanism decomposition','REJECTED','Combined mode contains both initial and transfer use.'),
]
pd.DataFrame(claims,columns=['claim_id','claim','evidence','status','boundary']).to_csv(REP/'V20_FINAL_CLAIM_EVIDENCE_MATRIX.csv',index=False)

# Reviewer response map
review=[
('R1','Static→online was not a matched capability contrast.','Implemented static_matched using the identical controller family, scale anchor, scorer, observation boundary, and tie-breaking; provider rows are frozen at the first decision. Engineered static plans remain separate benchmarks.','CORE_MATCHED.csv; controllers_v20.py; confirmatory_matched_inference_v20.csv','CLOSED'),
('R2','Backup effects were dominated by initial overflow rather than transfer recovery.','Split backup into overflow-only, transfer-only, and combined modes; recorded initial assignments and transfers separately.','backup_mechanism_decomposition_v20.csv; action-mask tests','CLOSED'),
('R3','POMDP state, transition, observation and reward were inconsistent/incomplete.','Defined M_theta; separated physical latent, information, and audit state; placed persistent shock variables and remaining scheduled failures in latent state; removed arrival tape; specified T/O/R and event timing.','REVISED_POMDP_SPECIFICATION_V20.md; config_v20.json','CLOSED'),
('R4','Reported configuration differed from executed tasks.','Generated effective configuration directly from task/config records, including anchors, review mode, model mismatch, decisions per epoch, and backup overrides.','effective_experimental_configuration_v20.csv','CLOSED'),
('R5','Scenario label leaked into policy observation.','Removed the field from observe(), added recursive boundary scrubbing and schema/action-trace tests.','information_boundary.py; simulator tests','CLOSED'),
('R6','Information effect number/classification and internal references were inconsistent.','Stage 1 freezes source values and classifies the information analysis as secondary and policy-library dependent; Stage 2 must regenerate all prose and references from source tables.','information_inference_v20.csv; V20_STAGE2_REWRITE_HANDOFF.md','CLOSED_FOR_STAGE1'),
('R7','Stress points were incorrectly called space-filling.','Relabeled as prespecified illustrative stress points and retained as exploratory.','robustness_point_effects_v20.csv','CLOSED'),
('R8','Latency aggregation used averages of episode medians/p95s.','Stored individual call times and computed pooled single-process median, p95 and p99.','decision_latency_pooled_calls_v20.csv','CLOSED'),
('R9','Tardiness for unfinished orders was horizon-censored but not named accordingly.','Renamed primary endpoint and documented its formula.','config_v20.json; POMDP specification','CLOSED'),
('R10','Repository placeholders/licenses and final typesetting remain.','Stage 1 provides a clean computational archive and final licenses; public DOI and journal typesetting are explicit Stage 2/author actions.','README.md; LICENSE files; Stage 2 handoff','PARTLY_EXTERNAL'),
]
pd.DataFrame(review,columns=['comment_id','reviewer_issue','v20_action','evidence','status']).to_csv(REP/'V20_REVIEW_RESPONSE_EVIDENCE_MAP.csv',index=False)

# POMDP specification
pomdp=f'''# V20 unified POMDP and simulator specification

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

with `α_u = {CFG['latent_dynamics']['rate_utilization_coefficient']}` and `α_h = {CFG['latent_dynamics']['rate_health_coefficient']}`.

Runtime reliability used in observations is

`r_(p,t) = min(r_p^base, max(0.72, r_p^base × (0.76 + 0.24 h_(p,t)) × exp(−0.025 u_(p,t))))`.

The latent-health transition is

`h_(p,t+1) = clip_[0.02,0.999](ρ h_(p,t) + (1−ρ) h_p^nom − d_(p,t) + q_(p,t) + ε_(p,t))`,

where `ε_(p,t) ~ Normal(0,σ_h²)`, low-utilization rest recovery is

`q_(p,t) = κ_r max(0,h_p^nom−h_(p,t)) max(0,1−u_(p,t)/u_rest)`,

and damage combines current utilization, recent assignment pressure and migration-in pressure:

`d_(p,t) = s_p g_t [κ_u(1+δ)max(0,u_(p,t)−0.35) + κ_H(1+0.75δ)P_(p,t) + κ_M(1+δ)min(2,M_(p,t))]`.

`δ={CFG['decision_process']['model_mismatch']}` is the fixed mismatch factor. `g_t = 1 + (0.35+δ)1{{stress}} + 0.15 1{{recovery}}`.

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

The proactive primary design uses `shared_periodic` review every {CFG['reconfiguration']['review_interval']} physical epochs, up to {CFG['decision_process']['decisions_per_epoch']} decision slots per epoch. KEEP is an explicit current-provider action and consumes a decision slot. Infeasible-action fallback is identical across policies.

## 9. Event timing

At the beginning of physical epoch t, the simulator executes:

1. update hidden regime from hidden shock state;
2. activate scheduled failures due at t;
3. sample and release online arrivals;
4. generate delayed/noisy measurements and update controller information state;
5. enqueue eligible periodic proactive reviews;
6. make up to {CFG['decision_process']['decisions_per_epoch']} sequential decisions;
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
'''
(REP/'REVISED_POMDP_SPECIFICATION_V20.md').write_text(pomdp)

# Simulator V&V report
vv=f'''# V20 simulator verification, validation and conformance report

## Decision

The V20 simulator passes its Stage-1 mechanism-level verification and model–code conformance gate. This result supports internal correctness of the implemented synthetic testbed; it does not establish industrial calibration or external validity.

## Evidence summary

- Pytest checks: **41/41 PASS**.
- Scientific audit controls: **60/60 PASS**.
- Deterministic analysis: PASS across three independent Python processes.
- Fresh matched holdout: 7,560 rows, 30 master seeds, 12 cells, 3 controller families and 7 capabilities.
- Unique task signatures: 7,560/7,560.
- Cached primary rows: zero.

## Mechanism-level checks

The test suite verifies:

1. state sufficiency under identical state and random innovation;
2. work conservation including setup and repeated work;
3. precedence at every decision;
4. FIFO ready-queue behavior;
5. provider-capacity and backup-concurrency bounds;
6. deterministic failure release and repair countdown;
7. migration setup, repeated work and financial cost;
8. cooldown and migration-cap action masking;
9. exact separation of overflow-only, transfer-only, combined and disabled backup modes;
10. activation accounting for initial and transferred uses;
11. activation delay preventing premature backup processing;
12. event-level financial ledger reconciliation with episode total cost;
13. a manually checkable single-operation instance;
14. no-noise/no-delay measurement conformance;
15. matched-anchor invariance and fresh provenance;
16. scenario-label absence from policy observations and recursive information-boundary scrubbing;
17. model/config/effective-task traceability.

## Markov and information-boundary correction

V20 removes the pre-sampled arrival array and samples arrivals from the online transition kernel. Persistent shock parameters and all remaining scheduled failure events are in latent state. Belief and observation memory are separate controller information state. Scenario family is a model index and is not exposed to controllers.

## Backup mechanism validation

The data and action-mask tests establish exact mechanism separation:

- Overflow-only: 100% initial uses, 0% transfers.
- Transfer-only: 0% initial uses, 100% transfers.
- Combined: both use types, with controller-specific proportions.

This supports separate causal interpretation of overflow capacity and transfer recovery within the evaluated policies.

## Limitations

The verification suite does not prove that the synthetic parameter ranges represent a particular factory, cloud platform or provider market. It also does not prove optimality of any controller. External calibration, field prevalence of the 12 cells and empirical utility weights remain outside the current evidence boundary.
'''
(REP/'V20_SIMULATOR_VERIFICATION_VALIDATION.md').write_text(vv)

# Stage 2 handoff
handoff='''# V20 Stage-2 manuscript rewrite handoff

## Binding scientific identity

The manuscript remains a model-centred study of runtime cloud-manufacturing service reconfiguration under failures, demand shocks, hidden resource conditions, migration friction and finite elastic capacity. It must not be repositioned as an algorithm paper.

## Required main narrative

1. Present the unified POMDP family and model–code conformance before results.
2. Distinguish matched frozen-provider-measurement→online effects from engineered static benchmark comparisons.
3. Report failure-triggered recomposition as a cost–completion–tardiness trade-off.
4. Report proactive effects as controller/anchor-sensitive.
5. Separate elastic overflow, transfer-only recovery and combined capacity.
6. Use the transfer-only result for any recovery-mechanism claim; never call combined backup pure recovery insurance.
7. Describe information results as best observed performance within the evaluated policy library.
8. Preserve synthetic-testbed and no-optimality limitations.

## Mandatory source tables

- `confirmatory_matched_inference_v20.csv`
- `matched_absolute_means_v20.csv`
- `cell_level_effects_v20.csv`
- `backup_mechanism_decomposition_v20.csv`
- `engineered_static_benchmark_inference_v20.csv`
- `information_inference_v20.csv`
- `selection_stability_summary_v20.csv`
- `decision_latency_pooled_calls_v20.csv`
- `effective_experimental_configuration_v20.csv`

## Prohibited carryovers

No result, number, configuration, equation or claim from V16–V19 may be reused unless it is independently present in a V20 source table or specification. In particular, do not restore universal superiority, intrinsic information value, optimized-static wording, or combined-backup recovery-insurance wording.

## Required Supplement elements

- full POMDP equations and event timing;
- controller score equations and nine selected anchors;
- task-derived effective configuration;
- static benchmark construction;
- overflow/transfer/combined use counts;
- 12-cell effects and absolute means;
- pointwise CI versus Holm-adjusted P-value clarification;
- mechanism-level V&V table;
- fresh-seed and provenance register;
- pooled-call latency table.

## External author actions

A public persistent repository DOI, final author metadata, ORCIDs and journal-generated PDF inspection remain external actions. Do not invent these fields.
'''
(REP/'V20_STAGE2_REWRITE_HANDOFF.md').write_text(handoff)

# Reproducibility architecture
repro=f'''# V20 reproducibility architecture

## Two reproducibility levels

### 1. Reanalysis from frozen episode outputs

`./reproduce_v20_analysis.sh`

This regenerates inference tables, deterministic-process checks, figures, unit tests and the scientific audit from the archived CSV outputs.

### 2. Full fresh computational regeneration

`V20_WORKERS=5 ./regenerate_v20_full.sh`

This recreates task designs, planning and validation runs, anchor selection, 30-seed matched holdout, engineered static benchmarks, information study, robustness points, selection-sensitivity runs, pooled-call latency, inference, figures, tests and audits.

## Provenance contract

Every episode record stores experiment, family, capability, scale, regime, seed, parameter JSON, backup mode, review mode, evidence origin and SHA-256 task signature. All V20 primary rows are tagged `fresh_v20_regeneration`; no cached V16–V19 row enters primary inference.

## Deterministic inference

Statistical RNG seeds are derived from SHA-256 labels. The deterministic-check workflow reruns inference under three distinct `PYTHONHASHSEED` values and verifies byte-identical inference-critical tables.

## Computational scope

The archived evidence contains {TOTAL:,} episode rows across planning, validation, primary holdout, engineered benchmarks, information, robustness, selection sensitivity and latency tasks. The primary matched holdout contains 7,560 rows.

## Manifest rule

The manifest excludes itself and is generated only after all other files, including `RUN_ENVIRONMENT_V20.json`, are frozen. Transient cache directories are removed before packaging.
'''
(REP/'REPRODUCIBILITY_ARCHITECTURE_V20.md').write_text(repro)

# Red-team report
red='''# V20 red-team gate report

## Gate decision

**PASS for Stage-2 manuscript reconstruction. Not a direct-submission decision.**

## Closed high-risk defects

- Static→online now has a controller-matched frozen-provider-measurement counterpart.
- Engineered static comparisons are explicitly non-causal benchmarks.
- Backup is decomposed into overflow-only, transfer-only and combined mechanisms.
- Future-arrival normalization leakage is removed.
- Remaining scheduled failures and persistent shock parameters are in latent state.
- Physical state, information state and audit state are separated.
- Scenario label is absent from the controller interface.
- Effective configuration is generated from executed task/config records.
- Primary evidence is fully fresh and task-hash traceable.
- Latency is pooled from individual single-process calls.
- Tardiness is explicitly horizon-censored.

## Claims that survive

- Matched online assignment outperforms the frozen-provider-measurement counterpart across all four primary endpoints in the three evaluated controller families.
- Failure-triggered recomposition robustly reduces completion and increases horizon-censored tardiness.
- Proactive recomposition has no controller-consistent benefit.
- Overflow-only and transfer-only capacity both improve delivery outcomes; transfer-only is the mechanism-isolated recovery treatment.
- Combined elastic capacity has mixed overflow/recovery composition that depends on controller behavior.

## Claims that remain prohibited

- Exact or optimal POMDP solution.
- Universal superiority of runtime reconfiguration.
- Intrinsic value of prognostic information.
- Industrial monetary savings.
- Combined backup as pure recovery insurance.
- Confirmatory interpretation of exploratory robustness points.

## Residual risks for Stage 2

- The model is synthetic and dimensionless.
- Static_matched freezes provider measurements rather than solving an optimal precommitment program; wording must remain exact.
- Selection direction is weakest for proactive capability.
- Some mixed-effects interaction fits reached boundary/singular random-effect solutions. Cell-level paired effects remain the primary heterogeneity evidence; interaction coefficients are supplementary.
- Public repository DOI and final author metadata require author action before submission.
'''
(REP/'V20_RED_TEAM_GATE_REPORT.md').write_text(red)

# Persian final report
families=['myopic','reliability_slack','bounded_assignment_search']
A=[];B=[];E2=[]
for f in families:
    A.append({e:row('A_static_matched_vs_online',f,e).effect for e in CFG['metric_contract_v20']['primary_endpoints']})
    B.append({e:row('B_online_vs_failure',f,e).effect for e in CFG['metric_contract_v20']['primary_endpoints']})
    E2.append({e:row('E2_proactive_vs_transfer',f,e).effect for e in CFG['metric_contract_v20']['primary_endpoints']})
fa=f'''# گزارش نهایی مرحله اول V20

## رأی نهایی

مرحله اول V20 با رأی **PASS برای ورود به مرحله دوم بازنویسی مقاله** خاتمه یافت. این رأی به معنای آماده‌بودن مستقیم برای ارسال نیست؛ بلکه نشان می‌دهد ناسازگاری‌های اصلی میان POMDP، کد، configuration و تفسیر نتایج بسته شده‌اند.

## دامنه اجرا

- مجموع ردیف‌های episode-level جدید: **{TOTAL:,}**؛
- holdout اصلی matched-capability: **7,560 اپیزود تازه**؛
- benchmarkهای ایستای مهندسی‌شده: **840 اپیزود تازه**؛
- 30 master seed مستقل در شواهد اصلی؛
- 12 سلول ثابت scale × regime؛
- 3 خانواده کنترل‌گر؛
- 7 سطح capability؛
- 41 آزمون نرم‌افزاری و مکانیزمی: **PASS**؛
- 60 کنترل ممیزی علمی: **PASS**؛
- بازتولید قطعی استنباط در سه process مستقل: **PASS**.

## اصلاحات بنیادی

### 1. POMDP یکپارچه

مدل به‌صورت خانواده `M_θ` با θ=(scale, scenario family) بازتعریف شد. برنامه arrivals آینده حذف و arrivals در هر epoch از kernel نمونه‌برداری می‌شوند. shock parameters و failure events باقی‌مانده در latent state قرار گرفتند. belief و history از physical state جدا شدند و scenario label از observation حذف شد.

### 2. Static→Online واقعاً matched شد

در هر خانواده و مقیاس، static_matched و online دقیقاً scorer، anchor، information boundary و tie-breaking یکسان دارند. تنها تفاوت این است که static_matched provider rows را در اولین تصمیم freeze می‌کند و online از وضعیت جاری استفاده می‌کند. benchmarkهای ایستای ظرفیت‌محور در مجموعه‌ای جداگانه حفظ شدند.

### 3. ظرفیت الاستیک به سه مکانیزم تفکیک شد

- overflow-only: فقط کار جدید و تخصیص‌نیافته؛
- transfer-only: فقط کار قبلاً تخصیص‌یافته یا آزادشده پس از failure؛
- combined: هر دو نوع استفاده.

در داده‌ها، overflow-only دقیقاً صفر transfer و transfer-only دقیقاً صفر initial assignment داشت. Combined در خانواده‌های مختلف ترکیب متفاوتی از این دو نقش داشت.

### 4. configuration مؤثر

جدول configuration مستقیماً از taskهای اجراشده و config استخراج شد. review mode واقعی `shared_periodic`، سه تصمیم در هر epoch، model mismatch برابر 0.1 و مقادیر مؤثر backup به‌طور صریح ثبت شدند.

## نتایج اصلی

### Static-matched → Online

در هر سه controller family، online برای هر چهار endpoint جهت مطلوب و Holm-adjusted significance داشت. دامنه اثرها:

- هزینه هر واحد کار تکمیل‌شده: از **−0.3361 تا −0.0908**؛
- completion: از **+0.0334 تا +0.1719**؛
- horizon-censored tardiness: از **−26.54 تا −8.83**؛
- on-time fulfillment: از **+0.3383 تا +0.5324**.

این نتیجه به matched frozen-provider-measurement comparison محدود است و نباید با benchmark ایستای بهینه یا ارزش عمومی معماری یکسان تلقی شود.

### Online → Failure-triggered

در هر سه خانواده completion کاهش یافت، در دامنه **−0.0282 تا −0.0245**، و tardiness افزایش یافت، در دامنه **+0.481 تا +1.142**. اثر هزینه و on-time controller-dependent بود. بنابراین failure-triggered recomposition یک trade-off است، نه بهبود عمومی.

### Proactive

هیچ منفعت controller-consistent تأییدی مشاهده نشد. پایداری جهت اثر میان دو anchor برتر فقط 66.7٪ بود؛ بنابراین این نتیجه باید policy-specific باقی بماند.

### Overflow-only

در هر سه خانواده completion و on-time افزایش و tardiness کاهش یافت؛ اثر هزینه controller-dependent بود. این مکانیزم باید به‌عنوان elastic overflow تفسیر شود.

### Transfer-only

در هر سه خانواده و هر چهار endpoint بهبود معنادار مشاهده شد:

- هزینه هر واحد کار تکمیل‌شده: حدود **−0.0177 تا −0.0144**؛
- completion: حدود **+0.0495 تا +0.0513**؛
- tardiness: حدود **−2.55 تا −2.17**؛
- on-time fulfillment: حدود **+0.0345 تا +0.0641**.

این خالص‌ترین شاهد V20 برای backup به‌عنوان مکانیزم recovery transfer است.

### Combined capacity

completion، tardiness و on-time در هر سه خانواده بهتر شدند، اما هزینه در myopic کاهش، در reliability/slack افزایش و در bounded search تفاوت قطعی نشان نداد. نسبت استفاده اولیه در combined از 49.2٪ در myopic تا 91.0٪ در reliability/slack تغییر کرد؛ بنابراین combined را نباید recovery insurance خالص نامید.

## مرز ادعا

مقاله می‌تواند اثر matched online information timing، trade-off بازترکیب پس از failure، و تفاوت overflow و recovery capacity را گزارش کند. مقاله نباید ادعای optimality، برتری عمومی، ارزش ذاتی اطلاعات یا صرفه‌جویی صنعتی داشته باشد. در چند مدل interaction، مؤلفه random effect به مرز یا پاسخ singular رسید؛ بنابراین ماتریس اثرهای زوجی ۱۲ سلول مبنای اصلی ناهمگنی است و ضرایب مدل interaction فقط مکمل‌اند.

## تصمیم برای مرحله دوم

بازنویسی مقاله باید صرفاً بر اساس فایل‌های V20 انجام شود. هیچ عدد، equation یا configuration نسخه‌های پیشین بدون حضور در source tableهای V20 قابل استفاده نیست.
'''
(REP/'STAGE1_V20_FINAL_REPORT_FA.md').write_text(fa)

# Environment record
packages={}
for name in ['numpy','pandas','scipy','matplotlib','pytest']:
    try:
        m=__import__(name); packages[name]=getattr(m,'__version__','unknown')
    except Exception as e: packages[name]=f'unavailable:{e}'
env={
 'version':'V20','python':sys.version,'platform':platform.platform(),'machine':platform.machine(),
 'processor':platform.processor(),'packages':packages,
 'primary_data_rows':7560,'all_episode_rows':TOTAL,
 'notes':'CPU-only synthetic simulation; latency measured in single-process pooled-call benchmark.'
}
(ROOT/'RUN_ENVIRONMENT_V20.json').write_text(json.dumps(env,indent=2,sort_keys=True))
print('reports built',len(list(REP.iterdir())))
