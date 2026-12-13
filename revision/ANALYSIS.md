# Additional experiments

Use [the environment for the original study](../README.md#repeat-the-analyses). Each heading below links to the directory for that experiment. Run each block **from that directory**. The analysis blocks read saved data and write new tables to a separate `reproduced` directory. Start with a fresh working copy.

## Tables S14 and S35–S36 · [Benchmarks and transfers](benchmark_transfer_price/)

```bash
python analyze_audits.py ../.. reproduced --replays data/revision_replays.jsonl
```

The [benchmark table](benchmark_transfer_price/analysis/benchmark_absolute_means.csv) identifies the number of episodes per policy. Equal-share covers four Medium scenarios and 30 seeds. The [event file](benchmark_transfer_price/analysis/receiving_provider_events.csv) contains 9,859 transfers from 360 episodes. Waiting time is conditional on starting work at the destination. The [summary](benchmark_transfer_price/analysis/receiving_provider_summary.csv) reports transfers without a start separately. The same replay checks whether changing activation prices affects the decisions.

## Tables S25–S26 and S31–S34 · [Measurements, decision slots and sensitivity](observation_and_seed_analyses/)

```bash
python analyze_revision.py ../.. reproduced --episodes data/revision_episodes.csv
python verify_example.py ../.. reproduced/operation_trace.csv
python backup_capacity_by_seed.py --frozen ../.. --output reproduced/backup_capacity_by_seed.csv
```

The [design file](observation_and_seed_analyses/analysis/analysis_design.json) lists the seed groups and run counts. For each sensitivity estimate, 120 paired differences are averaged within 10 seed blocks before the 20,000 bootstrap draws. The [decision counts](observation_and_seed_analyses/analysis/decision_slot_summary.csv) separate initial assignments, failure recovery and scheduled reviews. The numerical example in the Methods uses illustrative values. See S39 below for an observed simulation trace.

To redraw Figures S2 and S3, install `reportlab` and `pypdfium2` and run `python plot_revision.py reproduced` after the analysis.

## Table S37 · [Regular provider pool](regular_capacity_migration/)

```bash
python analyze_factorial.py --frozen ../.. --episodes factorial_episodes.csv --output reproduced/factorial_contrasts.csv
```

The two capacity settings are 100% and 125% of baseline. Each is paired with standard or zero migration work in Small systems under Demand shock and Compound. Each matched comparison uses the same exogenous inputs.

## Tables S32 and S38 · [Receiving capacity and review outcomes](receiving_capacity_and_reviews/)

```bash
python analyze_destination.py ../.. ../regular_capacity_migration/factorial_episodes.csv destination_episodes.csv review_episodes.csv reproduced
```

S38 adds capacity only where a queue contains work transferred after failure. The [review breakdown](receiving_capacity_and_reviews/review_reasons.csv) distinguishes the current provider ranking first, no eligible alternative, and failure to meet a risk or net-gain criterion. These counts come from the separate 1,080-episode Proactive replay.

## Tables S39 and S32 · [Trace and denominators](reporting_details/)

```bash
python reproduce_reporting.py ../.. reproduced
```

The [trace for order 15, operation 3](reporting_details/matched_order_trace.csv) compares Online and Failure-triggered. The [slot counts](reporting_details/proactive_slot_denominators.csv) distinguish all epochs from epochs with a review. The script also compares interval calculations for S25 and S26.

## Tables S40–S40A · [Capacity and migration grid](extended_destination_sensitivity/)

```bash
python analyze_extension.py ../receiving_capacity_and_reviews/destination_episodes.csv new_episodes.csv reproduced
python analyze_s40_adjusted.py reproduced/expanded_episodes.csv reproduced/S40_adjusted.csv
```

The grid contains 1,440 records from S38, 1,620 additional runs and 1,260 reused Online controls. In [the adjustment table](extended_destination_sensitivity/results/S40_adjusted.csv), compare `holm_p` for the family of 48 pooled contrasts with `global_holm_p` for all 972 contrasts. The paired t tests use 29 degrees of freedom.

## Table S41 · [Decision budget and review frequency](proactive_budget_cadence/)

Create a new `reproduced` folder, copy `episodes.csv` into it, then run

```bash
python analyze_budget.py reproduced
python analyze_multiplicity.py reproduced
```

The [pooled file](proactive_budget_cadence/S41_pooled_adjusted.csv) includes 36 matched differences and 32 changes in those differences. Four reference rows are excluded from testing. The sign-flip test enumerates all 1,024 sign patterns for the ten seeds. Separate families cover 476 subgroup tests and 64 changes in absolute outcomes. Pointwise bootstrap intervals use 20,000 draws.

## Table S42 · [Workload updates](workload_bookkeeping/)

```bash
python analyze_workload.py episodes.csv reproduced --expected-seeds 30
```

The 4,320 records include 720 observations from S41. The controller updates its workload estimate using only changes from earlier assignments in the same epoch. Both policies use a three-epoch review interval.

## Tables S43–S43A · [Assignment eligibility and pacing](dispatch_pacing/)

```bash
python analyze_dispatch.py frozen_reference.csv gate.csv paced.csv reproduced
```

The combined rule limits each receiving provider to one new assignment per epoch. KEEP does not count toward that limit. The [pooled file](dispatch_pacing/pooled_inference.csv) separates the 30-seed family of 108 comparisons from the 10-seed family of 92. Filter on `paced_minus_frozen` for the 24 comparisons in S43A. The 30-seed tests use 100,000 sign patterns with a Monte Carlo correction. Sign-flip inference assumes symmetry of the paired differences. These experiments are exploratory.

## Regenerating episode files

The commands above use the archived episodes. To run a simulation again, use the corresponding command below in its experiment directory, then pass the new file to the analysis command. Use new output names on repeated runs. The budget, workload and dispatch scripts import the same helper from `observation_and_seed_analyses`, so keep these directories together.

```bash
# benchmark_transfer_price
python replay_audits.py ../.. fresh.jsonl --workers 4

# observation_and_seed_analyses
python run_revision.py ../.. fresh.csv --workers 4

# regular_capacity_migration
python run_factorial.py --frozen ../.. --output fresh.csv --workers 4

# receiving_capacity_and_reviews
python run_destination.py ../.. destination fresh_destination.csv --workers 4
python run_destination.py ../.. reviews fresh_reviews.csv --workers 4

# extended_destination_sensitivity
python run_extension.py ../.. fresh.csv --workers 4

# proactive_budget_cadence
python run_budget.py ../.. fresh.csv --workers 4

# workload_bookkeeping
python run_workload.py ../.. ../proactive_budget_cadence/episodes.csv fresh.csv --seeds 30 --workers 4

# dispatch_pacing
python run_gate.py ../.. ../proactive_budget_cadence/episodes.csv fresh_gate.csv --seeds 10 --workers 4
python run_paced.py ../.. ../proactive_budget_cadence/episodes.csv fresh_paced.csv --seeds 30 --workers 4
```

## Figure files

[Figure 1](figure_source/Figure_1.png) is the diagram embedded in the manuscript. [Figure 4](figure_source/Figure_4.svg) uses the activation shares in [the decomposition table](../results/v20_stage1/backup_mechanism_decomposition_v20.csv) and the completion and tardiness effects relative to Proactive in [the primary estimates](../results/v20_stage1/confirmatory_matched_inference_v20.csv). The intervals in the figure are pointwise 95% BCa intervals.
