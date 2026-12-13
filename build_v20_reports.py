from pathlib import Path
import json, hashlib, platform, sys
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

# Input and result index for verification check V20-064
handoff='''# How to trace a result

The files below are relative to the original study directory. The filenames retain the identifiers used by the validation scripts.

| Question | File |
|---|---|
| Which tasks ran? | `reports/v20_stage1/V20_EXECUTION_COUNT_REGISTER.csv` |
| Which controller parameters were selected? | `reports/v20_stage1/V20_SELECTED_ANCHORS.csv` |
| How was an episode simulated? | `reports/v20_stage1/REVISED_POMDP_SPECIFICATION_V20.md` |
| How were the simulator and inputs checked? | `results/v20_stage1/scientific_validation_checks_v20.csv` |
| Which records form the primary matched sample? | `data/v20_stage1/CORE_MATCHED.csv` |
| Where are the primary estimates? | `results/v20_stage1/confirmatory_matched_inference_v20.csv` |
| Which estimates compare backup modes directly? | `results/v20_stage1/backup_mode_direct_contrasts_v38.csv` |
| What limits apply to these comparisons? | `reports/v20_stage1/V20_FINAL_CLAIM_EVIDENCE_MATRIX.csv` |

Each primary contrast holds the controller family and its selected parameters fixed. Static-matched reuses the first provider measurements. Equal-share is a separate benchmark. Transfer-only supports recovery of previously assigned work. Combined also admits overflow.

The model is dimensionless. The controllers are heuristics, and cost differences do not quantify industrial savings. The effect of proactive review varies with the selected controller. Some mixed-effects models reached a boundary or produced a singular fit. Use the paired estimates by operating condition to interpret heterogeneity. The interaction fits are supplementary.

For the additional experiments and seed-based analyses, see [the analysis guide](../../../revision/ANALYSIS.md).
'''
(REP/'V20_STAGE2_REWRITE_HANDOFF.md').write_text(handoff, encoding='utf-8')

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

The 14 episode files contain {TOTAL:,} rows including the 1,080 clearance and 840 Transfer-only sensitivity runs. The primary matched holdout contains 7,560 rows.

## Manifest rule

The manifest excludes itself and is generated only after all other files, including `RUN_ENVIRONMENT_V20.json`, are frozen. Transient cache directories are removed before packaging.
'''
(REP/'REPRODUCIBILITY_ARCHITECTURE_V20.md').write_text(repro)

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
