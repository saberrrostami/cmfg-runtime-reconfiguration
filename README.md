# Runtime service reconfiguration in cloud manufacturing

Saber Rostami, Mohammad Reza Mohammad Aliha, Mohammad Reza Rasouli and Farnaz Barzinpour

## Check a result

Download the repository as a ZIP and extract it, or clone it with Git. From the repository root, run

```bash
python check_results.py --table4
```

This command uses Python 3.9 or later and its standard library. It verifies the files listed in [the manifest](SHA256_MANIFEST.csv), prints the nine rows of Table 4 and checks selected results against the archived episodes. Run this check before regenerating any files. It does not install software, write output files or run the simulator. Omit `--table4` for the short summary.

For example, the first row compares Transfer-only with Overflow-only under Myopic. The script pairs observations by seed, scale and scenario and averages the differences across 30 seeds and 12 operating conditions. The expected change in completion is **+0.58 percentage points**.

## Find the data

| Result | Data or instructions |
|---|---|
| Tables 2 and 3 | [Primary comparisons](results/v20_stage1/confirmatory_matched_inference_v20.csv) and [operating conditions](results/v20_stage1/cell_level_effects_v20.csv) |
| Table 4 and Table S29 | [Backup comparisons](results/v20_stage1/backup_mode_direct_contrasts_v38.csv) and [matched episodes](data/v20_stage1/CORE_MATCHED.csv) |
| Additional experiments and sensitivity analyses | [Guide to the supplementary tables](revision/ANALYSIS.md) |
| Simulator, configuration and tests | [Original study](#original-study) |

Completion and on-time fulfillment appear as fractions in the source files. Table 4 reports differences in percentage points, first mode minus second. The cost measure is in simulation units.

## Original study

The simulation uses three controller families, three system scales and four scenarios. For each family and scale we select the controller parameters before the holdout runs. The primary data contain 7,560 episodes, one for each combination of 30 seeds, 12 operating conditions, three families and seven configurations.

### Data and code

- [Simulation code and configuration](code/cmfg_core_v20/)
- [Task definitions](tasks_v20/) and [episode data](data/v20_stage1/)
- [Selection and inference tables](results/v20_stage1/)
- [Model specification](reports/v20_stage1/REVISED_POMDP_SPECIFICATION_V20.md) and [verification report](reports/v20_stage1/V20_SIMULATOR_VERIFICATION_VALIDATION.md)
- [Index of source tables](reports/v20_stage1/V20_STAGE2_REWRITE_HANDOFF.md)

The filenames retain the identifiers used by the scripts and the checks listed in Supplementary Table S20. In the source data, `static_matched` means that measurements are held at their first observed values. The engineered Equal-share benchmark has its own data. Backup modes are coded as `backup_overflow`, `backup_transfer` and `backup_combined`.

## Repeat the analyses

Use a **working copy** of this folder. The scripts write to the same locations as the stored results. The archived [environment](RUN_ENVIRONMENT_V20.json) used Python 3.13.5. From this folder, install the pinned packages in a virtual environment and run the checks.

```bash
python -m pip install -r requirements-lock.txt
python -m pytest -q
python audit_v20_stage1.py
```

To rebuild the original statistical results and plots from the saved episodes, run the following in Bash with the environment activated. The second command calculates the direct backup contrasts, the additional uncertainty estimates and the robustness checks.

```bash
bash reproduce_v20_analysis.sh
python analyze_v38_revision_hardening.py
```

The plotting script writes both PNG and PDF versions. For the later experiments, use the [supplementary analysis guide](revision/ANALYSIS.md).

## Start from a fresh simulation

Use a separate, disposable copy. The full script **deletes and rebuilds** the task, data, result, figure and report directories in its working tree. In the copy, run `V20_WORKERS=5 bash regenerate_v20_full.sh`. Run `python analyze_v38_revision_hardening.py` afterwards for the additional contrasts. Runtime measurements will depend on the machine.

## Citation and licenses

The [original study archive](https://doi.org/10.5281/zenodo.21945059) contains the runs that underlie the primary comparisons. The [additional experiments](revision/ANALYSIS.md) and the [direct comparisons of the three backup modes](results/v20_stage1/backup_mode_direct_contrasts_v38.csv) accompany the revised manuscript.

[Code license (MIT)](LICENSE-CODE) · [Data license (CC BY 4.0)](LICENSE-DATA) · [Citation](CITATION.cff)
