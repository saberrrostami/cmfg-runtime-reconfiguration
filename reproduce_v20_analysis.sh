#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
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
