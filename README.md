# Finite-sample bias in inverse-probability-weighted restricted mean lifetime estimation under condition-based replacement

Manuscript, code, archived results, and figure source data for the paper of the same title. The paper studies the finite-sample bias of inverse-probability-of-censoring-weighted (IPCW) estimates of marginal restricted mean lifetime when preventive replacement depends on condition, using MATR battery cells, XJTU-SY bearings, and two simulation studies.

Table, figure, and section numbers refer to `manuscript.pdf` and `supporting_information.pdf` (prefix S).

## Contents

| File or folder | Content |
| --- | --- |
| `manuscript.tex`, `manuscript.pdf` | main manuscript |
| `supporting_information.tex`, `supporting_information.pdf` | Supporting Information, Tables S1-S37 and Figures S1-S5 |
| `code/` | analysis scripts, `reproduce.py`, shared modules in `code/src/`, tests in `code/tests/` |
| `results/` | derived trajectories, run-level results, and summaries |
| `figure_source_data/` | source data of Figures 4B-C and S1-S4; the other figures are drawn directly from `results/` |
| `figures/` | Figures 1-5 and S1-S5 as PDF |
| `additional_analyses.pdf` | secondary analyses, Tables A1-A8 (source: `additional_analyses.tex`) |
| `validation/` | report of the MATR cohort reconstruction |
| `MANIFEST.sha256` | SHA-256 checksums of all files in `results/`, `figure_source_data/`, and `validation/` |

## Installation

```
conda env create -f environment.yml
conda activate ipcw-rmst
```

or, with Python 3.11, `pip install -r requirements.txt`. All commands are run from the repository root and work on Windows, macOS, and Linux.

## Quick start (no raw data)

```
python code/reproduce.py check      # tests, summary tables recomputed from run-level results, checksums (about 1 min)
python code/reproduce.py figures    # figure source data, Figures 1-5 and S1-S5
```

`python code/reproduce.py <mode> --dry-run` prints the commands of a mode; `--only NAME` runs the steps whose name contains NAME.

| Mode | Needs | Runs |
| --- | --- | --- |
| `check`, `figures` | archived results | see above |
| `simulation` | nothing | Simulation Studies 1 and 2 |
| `matr-derived` | `results/derived_trajectories.npz` | MATR analyses based on the derived signals, including the calculations of Section 6 (`--only assessment` runs these alone) |
| `xjtu-derived` | `results/derived_trajectories.npz` | XJTU-SY policies on scaled signals |
| `matr-raw` | MATR files | cohort reconstruction and the MATR analyses that read the raw files |
| `bootstrap` | MATR files | cell bootstrap, 4,000 x 32 replications (long; can be split, see `matr_bootstrap_run.py`) |
| `xjtu-raw` | XJTU-SY files | XJTU-SY leave-one-unit-out analyses |
| `export` | both | rebuilds `results/derived_trajectories.npz` |

A run writes to the archived locations in `results/`. Work in a copy of the repository to keep the archived files, or run `python code/reproduce.py manifest` afterwards to rewrite the checksums.

## Compiling the manuscript

```
latexmk -pdf manuscript.tex
latexmk -pdf supporting_information.tex
latexmk -pdf additional_analyses.tex
```

Run from the repository root; the figures are read from `figures/`. The two documents cite each other by fixed numbers (`\SIref` and `\MSref`), so a change of numbering in one has to be carried over to the other.

## Data

The raw data are public and are not redistributed.

* **MATR** (Severson et al., 2019, https://data.matr.io/1/): one folder with the four files `2017-05-12_batchdata_updated_struct_errorcorrect.mat`, `2017-06-30_...`, `2018-04-12_...`, and `2019-01-24_...`. The last file is used only in Table A7.
* **XJTU-SY** (Wang et al., 2020): the dataset root, either with `bearing1.mat` ... `bearing15.mat` or with one CSV file per record in condition and bearing folders.

`results/derived_trajectories.npz` holds, per unit, the end-of-life time, the batch or condition, and the derived signals (log IR ratio, IR, Tmax, horizontal RMS). It contains no raw records. Load it with `numpy.load(path, allow_pickle=True)`.

## From tables and figures to scripts, files, and seeds

Files are in `results/`. "Raw" marks scripts that read the public raw data.

### Main manuscript

| Item | Script | Files | Seed |
| --- | --- | --- | --- |
| Table 1 | `matr_data.py`, `matr_endpoint_reconstruction.py`, `matr_primary_analysis.py`, `matr_policy_checks.py` (raw) | `matr_cohort/`, `matr_primary/policy_design.json`, `matr_policy_checks/replacement_fractions.csv` | folds 20261001 |
| Table 2 | `matr_estimators.py` | `matr_estimators/known_probability_precise.csv` | 20261219 (20,000 replications) |
| Table 3 | `run_mechanism_checks.py --part mech` | `mechanism_checks/matr_riskset_vs_odds.csv`, `matr_event_contributions.csv`, `matr_influence.csv` | 20261601; contributions [20261224, 3, 0, batch] (200,000 replications) |
| Table 4 | `run_battery_diagnostics.py`; bias: as Table S15 | `battery_diagnostics/summary.csv`, `replicates.csv.gz` | 20260730 + 10000019 r (2,000 replications) |
| Table 5 | `simulation_inference.py`, `run_mechanism_checks.py --part infer` | `simulation_inference/`, `mechanism_checks/sim1_inference_benchmarks.csv` | 20261501-20261504, 20261604 |
| Table 6 | `run_bias_by_horizon.py`; ranges: `run_bias_by_policy.py --part audit` | `rule_checks/bias_by_horizon.csv` | beta=1 policy at 40%: 20261219 (the draws of Table 2); other policies: [20261801, k] (the draws of Table S15); ranges: [20261803, k] |
| Section 5.2, error by whether the two June failures that contribute most to the bias are observed | `run_replication_checks.py` | `audit_checks/june_error_split.csv` | 777003 |
| Section 5.2, share of the bias from failures whose censoring odds exceed one tenth of the number at risk | `run_large_censoring_odds.py` | `masked_failures/` | see Table S14 |
| Section 5.6 | `simulation_inference.py`, `run_mechanism_checks.py --part infer` | `simulation_inference/`, `mechanism_checks/sim1_inference_benchmarks.csv` | 20261501-20261504, 20261604 |
| Figure 1 | `build_figures.py` | schematic; Panel D: `mechanism_checks/matr_event_contributions.csv` | none; the odds are exact |
| Figure 2A | `run_mechanism_checks.py --part mech` | `mechanism_checks/matr_event_contributions.csv` | [20261224, 3, 0, batch] (200,000 replications) |
| Figure 2B | `run_bias_by_policy.py --part loss` | `rule_checks/single_failure_loss.csv` | 20261802 |
| Figure 3A-B | `run_bias_by_policy.py --part rules`; known weights under the beta=1 policy: `matr_estimators.py` | `rule_checks/rules.csv`; `matr_estimators/known_probability_precise.csv` | [20261801, k]; 20261219 |
| Figure 3A, periodic policies | `run_inspection_schedule.py` | `inspection_schedule/schedule_summary.csv` | [20261902, beta, interval, first inspection - 51, batch] |
| Figure 3C | `run_mechanism_checks.py --part scale` | `mechanism_checks/sim1_bias_vs_N.csv` | 20261602 |
| Figure 3D | `run_mechanism_checks.py --part mech`; one copy: `matr_estimators.py` | `mechanism_checks/matr_cell_replication.csv`; `matr_estimators/known_probability_precise.csv` | 20261601; 20261219 |
| Figure 4A | `run_mechanism_checks.py --part scale`; bias of the naive estimator in two settings: `simulation_supplement.py` | `mechanism_checks/sim1_bias_vs_N.csv`, `sim1_bias_origin.csv`; `simulation_supplement/sim_bias_approximation.csv` | 20261602; 20261217-20261222 |
| Figure 4B-C | `simulation_supplement.py` | `simulation_supplement/sim_corner_diagnostics_summary.csv` | 20261219-20261223 |
| Figure 5 | `run_bias_by_horizon.py`; bands: `run_bias_by_policy.py --part audit` | `rule_checks/bias_by_horizon.csv` | as Table 6 |

All figures are drawn by `build_figures.py`, whose docstring lists the file read for each panel.

### Supporting Information

| Item | Script | Files | Seed |
| --- | --- | --- | --- |
| Section S2.3 | `matr_policy_checks.py` (raw) | `matr_policy_checks/calibration_check.csv` | 20261218 |
| Section S2.3, synthetic paths | `tests/test_oracle_calibration.py` | none | in the test |
| Section S7.3, threshold | `matr_policy_threshold.py` (raw) | `matr_policy_threshold/` | 20260827 |
| Section S10.1, replication noise | `run_replication_checks.py` | `audit_checks/june_replication_noise.csv` | 777001, 777002 |
| Tables S2 and S3 | none | lists of scenarios and analyses | none |
| Tables S4, A4, and A5 | `simulation_supplement.py` | `simulation_supplement/` | 20261217-20261222 |
| Table S5 | `matr_endpoint_rules.py`; Panel C: `matr_capacity_screening.py` (raw) | `matr_endpoint_rules/`, `matr_capacity_screening/` | none |
| Table S6 | `simulation_benchmark.py --design comparison` | `simulation/comparison_summary.csv`, `simulation/`, `simulation_ridge16/` | 20260811-20260813 |
| Tables S7 and S27 | `simulation_benchmark.py --design sweep` | `simulation_expanded/` | 20260811-20260813 |
| Table S8 | `first_passage_simulation.py` | `first_passage/` | 20261218-20261223 |
| Table S9 | `matr_estimators.py`, `matr_insample_fits.py` | `matr_estimators/`, `matr_insample_fits/matr_insample_replicates.csv` | 20261002 (200 paired replications), 20261219 (20,000 replications with known weights) |
| Table S10 | `matr_horizon_covariates.py`, `matr_insample_specification.py` | `matr_horizon_covariates/june_horizon_*`, `matr_insample_specification/june_horizon_*` | 20261002, 20261219 |
| Table S11 | `matr_ridge_caps.py` (raw); `matr_estimators.py` | `matr_ridge_caps/bias_approximation.csv`, `matr_estimators/known_probability_precise.csv` | 20261002, 20261219 |
| Table S12 | `matr_primary_analysis.py` (raw) | `matr_primary/restricted_time_estimands.csv` | exact values |
| Tables S13, S20, S21, S29, and S35 | `run_mechanism_checks.py` | `mechanism_checks/` | 20261601 (`mech`), [20261224, 3, 0, batch] (Table S13, Panel B), 20261602 (`scale`), 20261603 (`wiener`), 20261501-20261504 and 20261604 (`infer`), 20261002 (`paired`), 20261606 (`boot`) |
| Table S14 | `run_large_censoring_odds.py` | `masked_failures/` | [20261224, 3, rule, batch]; 20261602; 20261603 and [20261224, 6, scenario, sample, horizon] |
| Table S15, Panel A | `run_bias_by_policy.py --part rules`; first row: `matr_estimators.py` | `rule_checks/rules.csv`; `matr_estimators/known_probability_precise.csv` | [20261801, k]; 20261219 |
| Table S15, Panel B | `run_inspection_schedule.py` | `inspection_schedule/` | [20261902, beta, interval, first inspection - 51, batch] |
| Table S20, Panel C | `run_mechanism_checks.py --part mech`; one copy: `matr_estimators.py` | `mechanism_checks/matr_cell_replication.csv` | 20261601; 20261219 |
| Figure S5; Table S29, Panel A; Table S36, Panel B | `run_candidates_20000.py` | `candidates_20000/` | 20261002 (20,000 paired replications) |
| Table S16 | `matr_baseline_policy_checks.py` | `matr_baseline_policy_checks/matr_policy_rules_expanded.csv` | 20260730 |
| Tables S17 and S18 | `matr_replacement_intensity.py`, `matr_replacement_intensity_insample.py` | `matr_replacement_intensity/intensity_summary.csv` | 20261002 |
| Table S19 | `matr_estimators.py`, `matr_insample_fits.py`; `matr_horizon_eol_sensitivity.py` (raw) | `matr_insample_fits/matr_horizon_multipenalty_summary.csv`, `matr_horizon_exact_gaps.csv`, `matr_horizon_eol/horizon_*` | 20261002 |
| Table S22 | `matr_horizon_eol_sensitivity.py` (raw), `run_mechanism_checks.py --part eol` | `matr_horizon_eol/eol_*`, `mechanism_checks/matr_eol_with_known_weights.csv` | 20260801 |
| Table S23 | `xjtu_support_diagnostics.py`, `xjtu_known_weights.py` (raw) | `xjtu_support/R5000/` (Panels A-C), `xjtu_support/R1000/` (Panel D), `xjtu_known_weights/` | 20260715 + r |
| Table S24 | `xjtu_penalized_fits.py` (raw) | `xjtu_penalized_fits/` | 20260715 + r |
| Table S25 | `xjtu_bias_approximation.py` (raw) | `xjtu_bias_approximation/` | 20260715 + r |
| Table S26 | `xjtu_scaled_policy.py` | `xjtu_scaled_policy/` | 20260715 + r |
| Table S28 | `simulation_supplement.py` | `simulation_supplement/sim_corner_diagnostics_summary.csv` | 20261219-20261223 |
| Table S30 | Panel A: `matr_horizon_covariates.py`, `matr_insample_specification.py`; Panel B: `matr_ridge_grid.py`, `matr_covariate_omission.py` (raw) | `*/covariate_omission_*`; `matr_ridge_grid/` | 20261002; 20260724 |
| Table S31 | `matr_baseline_policy_checks.py` | `matr_baseline_policy_checks/matr_tv_baseline_and_inference.csv` | 20261002 |
| Table S32 | `matr_estimators.py`, `matr_insample_specification.py` | `matr_estimators/estimator_summary.csv` (arms `noise_*`, `lag10_*`, `inspect25_*`), `matr_insample_specification/measurement_error_*` | 20261002 |
| Table S33 | `simulation_inference.py` | `simulation_inference/sim1_time_varying_baseline.csv` | 20261401-20261403 |
| Table S34 | `simulation_inference.py` | `simulation_inference/sim1_bootstrap_ci_coverage.csv`, `sim1_decision_regret.csv` | 20261501-20261504 |
| Table S36, Panel A | `run_bias_by_policy.py --part audit` | `rule_checks/audit_by_rule_and_horizon.csv` | [20261803, k] |
| Table S37 | none | list of seeds and scripts | none |
| Table A1 | `matr_ridge_grid.py` (raw) | `matr_ridge_grid/` | 20261002 |
| Table A2 | `matr_nested_ridge.py` (raw) | `matr_nested_ridge/` | 20260725 |
| Table A3 | `matr_fold_rescaling.py` (raw) | `matr_fold_rescaling/scores_and_positivity.csv`, `log_weight_caps/` | 20261002 |
| Table A6 | `matr_bootstrap_*.py` (raw) | `matr_bootstrap/redesign_summary.csv`, `cell_composition.csv` | 20261201, 20261211, 20261221 |
| Table A7 | `matr_tmax_units.py`, `matr_tmax_policy.py` (raw) | `matr_tmax_policy/` | 20260725 |
| Table A8 | `matr_estimators.py`, `matr_insample_fits.py`, `matr_ridge_caps.py` (raw) | `matr_estimators/`, `matr_insample_fits/`, `matr_ridge_caps/` | 20261002 |
| Figure S1 | `simulation_benchmark.py --design comparison` | `simulation/` | 20260811-20260813 |
| Figure S2 | `matr_primary_analysis.py` (raw), `matr_estimators.py` | `matr_primary/restricted_time_estimands.csv`, `matr_estimators/paired_differences.csv` | exact values; 20261002 |
| Figure S3 | `matr_estimators.py`, `matr_insample_fits.py` | `matr_estimators/estimator_summary.csv` | 20261002 |
| Figure S4 | `matr_horizon_covariates.py`, `matr_insample_specification.py` | `*/covariate_omission_*` | 20261002 |

Output files, folders, and columns, and the `--part` options that write them, keep the terms of an earlier version of the paper: `rule` is a replacement policy, `masked` marks a failure whose censoring odds exceed one tenth of the number at risk, `audit` is the calculation before a policy is implemented (Section 6), `passing` means that a horizon meets the tolerance, `ratio` and `loss` in `rule_checks/single_failure_loss.csv` are the ratio of the censoring odds to the number at risk and the relative downward bias of the hazard increment, `net_rmst` is marginal RMST, and `oper` or `operating` is the restricted mean time to failure or preventive replacement.

`summarize_results.py` recomputes the summaries that are not written by an analysis script (its docstring lists them) and the files in `figure_source_data/` from the run-level files. The files in `mechanism_checks/`, `audit_checks/`, `rule_checks/`, `masked_failures/`, `inspection_schedule/`, and `candidates_20000/` are written by their own scripts.

## Names used in code and result files

| Name | Meaning in the paper |
| --- | --- |
| `naive`, `naive_km` | naive Kaplan-Meier |
| `H0`, `H_over_H0` | reference horizon H_ref (batch median lifetime), and horizon as a fraction of H_ref |
| `oracle_*`, `known_pl`, `pl` | IPCW-KM with known weights |
| `known_ht`, `oracle_ht_rmst`, `ht` | IPCW-HT with known weights |
| `insample_*`, `same_sample_*` | censoring model fitted in sample |
| `crossfit_*`, `cf_*`, or no prefix | five-fold unit-level cross-fitted censoring model |
| `ridge4`, `rho4`, ... | ridge penalty rho on the slopes |
| `firth` | Jeffreys-prior penalty |
| `loou` | leave-one-unit-out |
| `crude`, `any_exit` | H - RMTL_1(H), restricted mean time to failure or preventive replacement |
| `*_gap_pct`, `signed_pct`, `bias_pct` | relative error in percent of complete-data RMST |
| `MATR-05-12`, `MATR-06-30`, `MATR-04-12`, `MATR-CLO` | May 2017, June 2017, April 2018, and fourth batch |
| `fp_*` | scenarios of Simulation Study 2 |

## Notes on the archived files

* `rule_checks/longest_passing_horizon.csv` and the batch biases in `audit_by_rule_and_horizon.csv` rest on separate draws and are no longer read by a table or figure of the main manuscript; `bias_by_horizon.csv` gives all horizons on the draws of Tables 2 and S15.
* In `audit_checks/`, the June files are used in Sections 5.2 and S10.1. `audit_resampling*.csv` and `candidates_by_horizon*.csv` belong to an earlier version of the calculation in Section 6, at other horizons, and no table reads them; the current ones are in `rule_checks/`.
* The first 2,000 replications in `candidates_20000/` are those of `mechanism_checks/matr_paired_2000_replicates.csv`, and the first 200 of both are the 200 paired replications of the sensitivity analyses.
* In `simulation/`, the arm `ipcw_tv_crossfit_ridge` was run with ridge 0; `simulation_ridge16/` repeats the design with ridge 16.
* The N = 500 row of Table S7 uses the runs of Table S6.
* `matr_ridge_grid/ridge_16/` has no `primary/` folder because that run is the one in `matr_primary/`.
* `matr_bootstrap/replicate_estimates.csv.gz` keeps the three estimates of all 384,000 replications. The weight diagnostics of the single replications are summarized in `support_summary.csv`; `matr_bootstrap_run.py` writes them again.
* `matr_fold_rescaling/log_weight_caps/` compiles runs of `matr_fold_rescaling.py --weight-cap` at exp(10), exp(20), and exp(30).
* Files ending in `.csv.gz` are gzip-compressed CSV files; pandas reads them directly. A new run writes the uncompressed `.csv` next to them, and `summarize_results.py` then uses the `.csv`.
* In `matr_horizon_eol/report.json`, the status `REVIEW_REQUIRED` means only that no batch reached the "not estimable" boundary of the 40% replacement target.
* In `matr_fold_rescaling/weight_diagnostics.csv`, the columns `weight_median`, `weight_p95`, and `weight_p99` interpolate quantiles on the weight scale, whereas the current code interpolates log weights. These columns are not used in the paper.
* Refits agree with the archived values up to optimizer tolerance (relative differences up to about 1e-6 for the simulation benchmark).
