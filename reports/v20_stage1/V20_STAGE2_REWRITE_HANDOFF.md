# How to trace a result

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
