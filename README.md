# Runtime Service Reconfiguration in Cloud Manufacturing — Reproducibility Repository

This repository contains the computational code, executed task definitions, episode-level data, analysis scripts, tests, source tables, and reproducibility workflows supporting the study:

**Runtime service reconfiguration in cloud manufacturing: A mechanism-level analysis under resource failures, demand shocks, and partial observability**

## Authors

- Saber Rostami
- Mohammad Reza Mohammad Aliha
- Mohammad Reza Rasouli
- Farnaz Barzinpour

School of Industrial Engineering, Iran University of Science and Technology (IUST), Tehran, Iran.

## Scope

The repository supports a finite-horizon cloud-manufacturing simulation study with online arrivals, hidden provider condition, failures and repair, noisy/delayed observations, migration friction, finite backup capacity, and matched mechanism comparisons.

The public release is intentionally not assigned a manuscript-style version label. Internal filenames containing `v20` are preserved because they are part of the frozen computational workflow and are referenced by scripts, tests, manifests, and archived outputs. Renaming them would unnecessarily alter the reproducibility package.

## Main evidence

The archive contains:

- 7,560 primary matched holdout runs;
- 1,080 clearance-horizon diagnostic runs;
- 840 Transfer-only parameter-sensitivity runs;
- three controller families;
- three system scales;
- four operating scenarios;
- seven operational configurations.

## Environment

### Conda

```bash
conda env create -f environment.yml
conda activate cmfg-v20-stage1
```

### Python / pip

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

## Reanalyse the archived outputs

```bash
./reproduce_v20_analysis.sh
```

This reruns the statistical analysis, mechanism heterogeneity analysis, sensitivity summaries, deterministic-inference verification, evidence figures, tests, scientific audit, and manifest generation using the archived episode-level outputs.

On Windows, run the shell script through Git Bash or WSL.

## Full fresh regeneration

```bash
V20_WORKERS=5 ./regenerate_v20_full.sh
```

The full workflow regenerates planning/validation tasks, anchor selection, the primary matched holdout, engineered static benchmarks, information and robustness studies, selection sensitivity, controller latency, and the two secondary diagnostics.

## Repository structure

- `code/cmfg_core_v20/` — simulator, controllers, information-boundary logic, configuration
- `data/v20_stage1/` — episode-level executed outputs
- `tasks_v20/` — executed task definitions
- `results/v20_stage1/` — analysis tables and structured outputs
- `figures/v20_stage1/` — generated evidence figures
- `reports/v20_stage1/` — model specification, validation, effective configuration, and reproducibility documentation
- `tests/` — simulator and analysis validation tests
- `reproduce_v20_analysis.sh` — archived-output reanalysis workflow
- `regenerate_v20_full.sh` — complete fresh-regeneration workflow
- `requirements.txt`, `requirements-lock.txt`, `environment.yml` — software environment
- `CITATION.cff` — citation metadata
- `SHA256_MANIFEST.csv` — file integrity hashes

## Mechanism definitions

- `static_matched`: same controller and anchor as Online, but provider measurements from the first decision epoch are reused
- `online_assignment`: current provider measurements, without transfer permission
- `failure_recomposition`: failure-triggered transfer
- `proactive_recomposition`: periodic proactive review
- `backup_overflow`: finite backup for never-assigned work
- `backup_transfer`: finite backup for previously assigned or failure-released work
- `backup_combined`: both backup uses

## Reproducibility note

The scientific manuscript uses reader-facing configuration names such as Static-matched, Online, Failure-triggered, Proactive, Overflow-only, Transfer-only, and Combined. The code retains the corresponding internal identifiers used during execution. The archived outputs and scripts are frozen so that reported results can be regenerated without reinterpretation or retuning.

## Licensing

- **Code:** MIT License (`LICENSE` and `LICENSE-CODE`)
- **Data and non-code evidence:** Creative Commons Attribution 4.0 International (`LICENSE-DATA`)

## Persistent identifier

After the Zenodo record is published, add the final DOI here and in the manuscript Data Availability / Code Availability statements.

**Zenodo DOI:** _to be added after deposit_
