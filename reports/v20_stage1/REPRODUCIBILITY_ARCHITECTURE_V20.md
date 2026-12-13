# V20 reproducibility architecture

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

The archived evidence contains 20,204 episode rows across planning, validation, primary holdout, engineered benchmarks, information, robustness, selection sensitivity and latency tasks. The two additional sensitivity datasets contain 1,080 clearance runs and 840 Transfer-only runs. The 14 episode files together contain 22,124 rows, including 7,560 primary matched holdout episodes.

## Manifest rule

The manifest excludes itself and is generated only after all other files, including `RUN_ENVIRONMENT_V20.json`, are frozen. Transient cache directories are removed before packaging.
