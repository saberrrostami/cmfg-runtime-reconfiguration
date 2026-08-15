# V20 simulator verification, validation and conformance report

## Decision

The V20 simulator passes its Stage-1 mechanism-level verification and model–code conformance gate. This result supports internal correctness of the implemented synthetic testbed; it does not establish industrial calibration or external validity.

## Evidence summary

- Pytest checks: **46/46 PASS** (41 original mechanism/analysis checks plus 5 V20.2 secondary-diagnostic checks).
- Scientific audit controls: **70/70 PASS**.
- Deterministic analysis: PASS across three independent Python processes.
- Fresh matched holdout: 7,560 rows, 30 master seeds, 12 cells, 3 controller families and 7 capabilities.
- Unique task signatures: 7,560/7,560.
- Cached primary rows: zero.
- Bounded secondary diagnostics: **1,920/1,920 successful episodes** (1,080 clearance-horizon; 840 Transfer-only one-factor).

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


## V20.2 diagnostic verification

The added tests verify that the clearance diagnostic keeps the arrival cutoff and exogenous event design fixed while changing only the post-arrival evaluation horizon; that the Transfer-only design changes exactly one factor per condition; that row counts and paired keys are complete; and that the default simulator path remains identical to the primary V20 behavior when no diagnostic override is supplied. These checks extend verification without changing the primary controller-selection or confirmatory design.
