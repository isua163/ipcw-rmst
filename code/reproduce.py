#!/usr/bin/env python3
"""
Run the analyses with the settings reported in the paper.

    python code/reproduce.py check                                  tests, summary tables, checksums (no raw data)
    python code/reproduce.py figures                                figure source data, Figures 1-5 and S1-S5 (no raw data)
    python code/reproduce.py simulation                             simulation studies (no raw data)
    python code/reproduce.py matr-derived                           MATR analyses from derived trajectories
    python code/reproduce.py xjtu-derived                           XJTU-SY analyses from derived trajectories
    python code/reproduce.py matr-raw  --matr DATA/MATR             MATR analyses from the raw files
    python code/reproduce.py bootstrap --matr DATA/MATR             MATR cell bootstrap (4,000 x 32; days on one core)
    python code/reproduce.py xjtu-raw  --xjtu DATA/XJTU-SY          XJTU-SY analyses from the raw files
    python code/reproduce.py manifest                               rewrite MANIFEST.sha256
    python code/reproduce.py export    --matr DATA/MATR --xjtu DATA/XJTU-SY    rebuild derived_trajectories.npz

Options: --dry-run prints the commands; --only NAME runs the steps whose name contains NAME.

Runs from the repository root write to the archived locations in results/. Use a copy of the repository to
keep the archived files. Each step writes logs/<step>.log and the run stops at the first failure.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = "results"
NPZ = f"{RES}/derived_trajectories.npz"
SEEDS = "20260811,20260812,20260813"
LOG_CAPS = ["22026.465794806718", "485165195.4097903", "10686474581524.463"]  # exp(10), exp(20), exp(30)
FIRST_PASSAGE = ["fp_reference", "fp_heterogeneous", "fp_heavy", "fp_heavy_heterogeneous", "fp_small", "fp_proxy"]  # seeds 20261218, ...


def steps(mode: str, matr: str, xjtu: str) -> list[tuple[str, list[str]]]:
    m = ["--root", ".", "--matr", matr]
    if mode == "check":
        return [("tests", ["-m", "pytest", "-q", "-p", "no:cacheprovider", "code/tests"]),
                ("summaries", ["code/summarize_results.py", "--check"])]
    if mode == "figures":
        return [("summaries", ["code/summarize_results.py"]), ("build_figures", ["code/build_figures.py"])]
    if mode == "simulation":
        bench = ["code/simulation_benchmark.py", "--reps", "100", "--seeds", SEEDS]
        return [("simulation", [*bench, "--design", "comparison", "--ridge-slope", "0", "--out-dir", f"{RES}/simulation"]),
                ("simulation_ridge16", [*bench, "--design", "comparison", "--ridge-slope", "16", "--out-dir", f"{RES}/simulation_ridge16"]),
                ("simulation_expanded", [*bench, "--design", "sweep", "--ridge-slope", "16", "--out-dir", f"{RES}/simulation_expanded"]),
                ("simulation_supplement", ["code/simulation_supplement.py"]),
                ("simulation_inference", ["code/simulation_inference.py", "--R", "300", "--B-boot", "250"]),
                *[(f"first_passage_{s}", ["code/first_passage_simulation.py", "--scenario", s, "--seed", str(20261218 + i),
                                           "--out", f"{RES}/first_passage/{s}.csv"]) for i, s in enumerate(FIRST_PASSAGE)],
                ("mechanism_simulation", ["code/run_mechanism_checks.py", "--part", "scale", "wiener", "infer"]),
                ("large_censoring_odds", ["code/run_large_censoring_odds.py", "--part", "study1", "study2"]),
                ("summaries", ["code/summarize_results.py"])]
    if mode == "matr-derived":
        chunks = [("intensity_%03d" % i, ["code/matr_replacement_intensity.py", "--part", "intensity", "--rep-start", str(i), "--rep-stop", str(i + 50)])
                  for i in range(0, 200, 50)]
        return [("endpoint_rules", ["code/matr_endpoint_rules.py"]),
                ("estimators", ["code/matr_estimators.py", "--root", ".", "--npz", NPZ, "--out", f"{RES}/matr_estimators"]),
                ("insample_fits", ["code/matr_insample_fits.py", "--root", ".", "--npz", NPZ]),
                ("horizon_covariates", ["code/matr_horizon_covariates.py", "--root", ".", "--npz", NPZ, "--out", f"{RES}/matr_horizon_covariates"]),
                ("insample_specification", ["code/matr_insample_specification.py"]),
                *chunks,
                ("intensity_summary", ["code/matr_replacement_intensity.py", "--part", "summarize"]),
                ("intensity_insample", ["code/matr_replacement_intensity_insample.py"]),
                ("baseline_policy_checks", ["code/matr_baseline_policy_checks.py"]),
                ("mechanism_matr", ["code/run_mechanism_checks.py", "--part", "mech", "eol", "paired", "boot"]),
                ("assessment_replication_checks", ["code/run_replication_checks.py"]),
                ("assessment_candidate_estimators", ["code/run_candidate_estimators.py"]),
                ("assessment_bias_by_policy", ["code/run_bias_by_policy.py"]),
                ("assessment_bias_by_horizon", ["code/run_bias_by_horizon.py"]),
                ("battery_diagnostics", ["code/run_battery_diagnostics.py"]),
                ("assessment_candidates_20000", ["code/run_candidates_20000.py"]),
                ("inspection_schedule", ["code/run_inspection_schedule.py"]),
                ("large_censoring_odds", ["code/run_large_censoring_odds.py", "--part", "batteries"]),
                ("summaries", ["code/summarize_results.py"])]
    if mode == "xjtu-derived":
        return [("scaled_policy", ["code/xjtu_scaled_policy.py", "--npz", NPZ, "--out", f"{RES}/xjtu_scaled_policy/replicates.csv", "--R", "1000"]),
                ("summaries", ["code/summarize_results.py"])]
    if mode == "matr-raw":
        r = ["--R", "200", "--ridge-slope", "16"]
        return [("data", ["code/matr_data.py", *m]), ("endpoint_reconstruction", ["code/matr_endpoint_reconstruction.py", *m]),
                ("prepare_cohort", ["code/matr_prepare_cohort.py", *m]),
                ("capacity_screening", ["code/matr_capacity_screening.py", *m]),
                ("primary", ["code/matr_primary_analysis.py", *m, *r, "--out-dir", f"{RES}/matr_primary"]),
                ("policy_checks", ["code/matr_policy_checks.py", *m, "--R", "10000"]),
                ("ridge_caps", ["code/matr_ridge_caps.py", *m, "--R", "200"]),
                ("ridge_grid", ["code/matr_ridge_grid.py", *m, "--ridges", "4", "16", "64", "--R", "200"]),
                ("nested_ridge", ["code/matr_nested_ridge.py", *m, "--R", "200", "--ridges", "4", "16", "64"]),
                ("fold_rescaling", ["code/matr_fold_rescaling.py", *m, *r]),
                *[(f"fold_rescaling_logcap{k}", ["code/matr_fold_rescaling.py", *m, *r, "--weight-cap", cap,
                                                 "--out-dir", f"{RES}/matr_fold_rescaling/log_weight_caps/logcap_{k}"])
                  for k, cap in zip((10, 20, 30), LOG_CAPS)],
                ("policy_threshold", ["code/matr_policy_threshold.py", *m, *r, "--threshold-quantiles", "0.60", "0.70", "0.80",
                                      "--replacement-targets", "0.40", "--baseline-multipliers", "0.50", "1.00", "2.00",
                                      "--log-weight-caps", "10", "20", "30"]),
                ("horizon_eol", ["code/matr_horizon_eol_sensitivity.py", *m, *r]),
                ("tmax_units", ["code/matr_tmax_units.py", *m]), ("tmax_policy", ["code/matr_tmax_policy.py", *m, *r])]
    if mode == "bootstrap":
        d = f"{RES}/matr_bootstrap"
        return [("bootstrap_design", ["code/matr_bootstrap_design.py", "--root", ".", "--B", "4000", "--R-inner", "32", "--out-dir", d]),
                ("bootstrap_run", ["code/matr_bootstrap_run.py", *m, "--outer-manifest", f"{d}/outer_manifest.csv", "--seed-manifest", f"{d}/overlay_seed_manifest.csv",
                                   "--output", f"{d}/replicate_results.csv", "--outer-start", "0", "--outer-stop", "4000",
                                   "--inner-start", "1", "--inner-stop", "32", "--beta", "1", "--checkpoint-every", "10"]),
                ("bootstrap_summarize", ["code/matr_bootstrap_summarize.py", "--root", "."]),
                ("bootstrap_validate", ["code/matr_bootstrap_validate.py", "--root", "."])]
    if mode == "xjtu-raw":
        x = ["--xjtu", xjtu]
        diag = ["code/xjtu_support_diagnostics.py", *x, "--diagnostic-log-threshold", "30"]
        return [("support_R5000", [*diag, "--R-diagnostics", "5000", "--weight-caps", *LOG_CAPS, "--out-dir", f"{RES}/xjtu_support/R5000"]),
                ("support_R1000", [*diag, "--R-diagnostics", "1000", "--betas", "1", "--checkpoint-every", "50", "--weight-caps",
                                   "--out-dir", f"{RES}/xjtu_support/R1000"]),
                ("known_weights", ["code/xjtu_known_weights.py", *x, "--R", "5000"]),
                ("penalized_fits", ["code/xjtu_penalized_fits.py", *x, "--R", "1000"]),
                ("bias_approximation", ["code/xjtu_bias_approximation.py", *x, "--R", "5000"])]
    if mode == "export":
        return [("export", ["code/export_derived_trajectories.py", *m, "--xjtu", xjtu])]
    raise ValueError(mode)


def write_manifest() -> None:
    files = sorted(p for d in ("figure_source_data", "results", "validation") for p in (ROOT / d).rglob("*") if p.is_file())
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT).as_posix()}\n" for p in files]
    (ROOT / "MANIFEST.sha256").write_text("".join(lines), encoding="utf-8", newline="\n")
    print(f"wrote MANIFEST.sha256 ({len(lines)} files)")


def check_manifest() -> bool:
    """Compare every file listed in MANIFEST.sha256 with its stored checksum."""
    bad = []
    lines = (ROOT / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines()
    for line in lines:
        digest, name = line.split("  ", 1)
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            bad.append(name)
    print(f"checksums: {len(lines) - len(bad)}/{len(lines)} match")
    for name in bad:
        print("  differs or missing:", name)
    return not bad


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["check", "figures", "simulation", "matr-derived", "xjtu-derived", "matr-raw", "bootstrap", "xjtu-raw", "export", "manifest"])
    p.add_argument("--matr", type=Path, help="folder with the four MATR .mat files")
    p.add_argument("--xjtu", type=Path, help="folder with the XJTU-SY data")
    p.add_argument("--only", default="", help="run only steps whose name contains this text")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if a.mode == "manifest":
        write_manifest()
        return 0
    for flag, path, modes in (("--matr", a.matr, ("matr-raw", "bootstrap", "export")), ("--xjtu", a.xjtu, ("xjtu-raw", "export"))):
        if a.mode in modes and not a.dry_run and not (path and path.is_dir()):
            p.error(f"{flag} must point to an existing folder for {a.mode}")
    env = dict(os.environ, PYTHONHASHSEED="0", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    logs = ROOT / "logs"
    todo = steps(a.mode, str(a.matr.resolve() if a.matr else "DATA/MATR"), str(a.xjtu.resolve() if a.xjtu else "DATA/XJTU-SY"))
    for name, args in (s for s in todo if a.only in s[0]):
        print(f"[{name}] python {' '.join(args)}", flush=True)
        if a.dry_run:
            continue
        logs.mkdir(exist_ok=True)
        log = logs / f"{a.mode}_{name}.log"
        with log.open("w", encoding="utf-8") as f:
            code = subprocess.run([sys.executable, *args], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        if code:
            print(f"FAILED ({code}); see {log}")
            return code
    if a.mode == "check" and not a.dry_run:
        return 0 if check_manifest() else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
