#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
W=${V20_WORKERS:-5}
rm -rf tasks_v20 data/v20_stage1 results/v20_stage1 figures/v20_stage1 reports/v20_stage1
mkdir -p data/v20_stage1 results/v20_stage1 figures/v20_stage1 reports/v20_stage1
python v20_pipeline.py design
python v20_engine.py tasks_v20/S_PLAN.jsonl data/v20_stage1/S_PLAN.csv --workers "$W"
python v20_engine.py tasks_v20/C_PLAN.jsonl data/v20_stage1/C_PLAN.csv --workers "$W"
python v20_pipeline.py validation
python v20_engine.py tasks_v20/S_VAL.jsonl data/v20_stage1/S_VAL.csv --workers "$W"
python v20_engine.py tasks_v20/C_VAL.jsonl data/v20_stage1/C_VAL.csv --workers "$W"
python v20_pipeline.py test
python v20_engine.py tasks_v20/STATIC_TEST.jsonl data/v20_stage1/STATIC_TEST.csv --workers "$W"
python v20_engine.py tasks_v20/CORE_MATCHED.jsonl data/v20_stage1/CORE_MATCHED.csv --workers "$W"
python v20_pipeline.py info_design
python v20_engine.py tasks_v20/I_PLAN.jsonl data/v20_stage1/I_PLAN.csv --workers "$W"
python v20_pipeline.py info_validation
python v20_engine.py tasks_v20/I_VAL.jsonl data/v20_stage1/I_VAL.csv --workers "$W"
python v20_pipeline.py info_test
python v20_engine.py tasks_v20/I_TEST.jsonl data/v20_stage1/I_TEST.csv --workers "$W"
python v20_pipeline.py robustness
python v20_engine.py tasks_v20/ROBUSTNESS.jsonl data/v20_stage1/ROBUSTNESS.csv --workers "$W"
python v20_pipeline.py selection_sensitivity
python v20_engine.py tasks_v20/SELECTION_SENSITIVITY.jsonl data/v20_stage1/SELECTION_SENSITIVITY.csv --workers "$W"
python v20_pipeline.py latency
python v20_engine.py tasks_v20/LATENCY_SINGLE_PROCESS.jsonl data/v20_stage1/LATENCY_SINGLE_PROCESS.csv --workers 1
python build_remaining_sensitivity_tasks_v20.py
python v20_engine.py tasks_v20/CLEARANCE_SENSITIVITY.jsonl data/v20_stage1/CLEARANCE_SENSITIVITY.csv --workers "$W"
python v20_engine.py tasks_v20/TRANSFER_SENSITIVITY.jsonl data/v20_stage1/TRANSFER_SENSITIVITY.csv --workers "$W"
python analyze_v20_stage1.py
python analyze_v20_mechanism_heterogeneity.py
python analyze_remaining_sensitivities_v20.py
python verify_deterministic_inference_v20.py
python build_v20_figures.py
python build_v20_reports.py
pytest -q
find . -type d \( -name __pycache__ -o -name .pytest_cache \) -prune -exec rm -rf {} +
PYTHONDONTWRITEBYTECODE=1 python audit_v20_stage1.py
python build_manifest_v20.py
