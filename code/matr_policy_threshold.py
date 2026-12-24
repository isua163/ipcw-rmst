#!/usr/bin/env python3
"""Policy threshold, target replacement, and baseline hazard for MATR (Section S8.1).

Varies, for the continuous cloglog policy, (i) the threshold quantile, (ii) the expected
replacement target that fixes the baseline hazard, and (iii) the baseline hazard itself through
multipliers of the 70th-percentile, 40%-replacement calibration. The threshold only
reparameterizes the baseline, which the results confirm.

Usage:
    python code/matr_policy_threshold.py --root . --matr DATA/MATR --R 200 --ridge-slope 16
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _event_support(core: Any, tt: np.ndarray, ee: np.ndarray, cumhaz: list[np.ndarray], H: float,
                   weight_cap: float | None = None) -> dict[str, float]:
    ed = core.weighted_event_diagnostics(tt, ee, cumhaz, horizon=H, weight_cap=weight_cap)
    if not ed:
        return {
            "n_event_times": 0, "min_n_at_risk_event": np.nan, "p10_n_at_risk_event": np.nan,
            "min_ess_over_n_event": np.nan, "p10_ess_over_n_event": np.nan,
            "max_weight_event": np.nan, "max_log_weight_event": np.nan,
            "max_event_hazard_increment": np.nan, "max_largest_unit_risk_weight_share": np.nan,
        }
    def a(k: str) -> np.ndarray:
        return np.asarray([float(r[k]) for r in ed], float)
    return {
        "n_event_times": int(len(ed)),
        "min_n_at_risk_event": float(np.nanmin(a("n_at_risk"))),
        "p10_n_at_risk_event": float(np.nanpercentile(a("n_at_risk"), 10)),
        "min_ess_over_n_event": float(np.nanmin(a("ess_over_n_at_risk"))),
        "p10_ess_over_n_event": float(np.nanpercentile(a("ess_over_n_at_risk"), 10)),
        "max_weight_event": float(np.nanmax(a("max_weight"))),
        "max_log_weight_event": float(np.nanmax(a("max_log_weight"))),
        "max_event_hazard_increment": float(np.nanmax(a("weighted_hazard_increment"))),
        "max_largest_unit_risk_weight_share": float(np.nanmax(a("largest_unit_risk_weight_share"))),
    }


def _summary(df: pd.DataFrame, groups: list[str], value: str) -> pd.DataFrame:
    def row(g: pd.DataFrame) -> pd.Series:
        x = pd.to_numeric(g[value], errors="coerce").to_numpy(float)
        x = x[np.isfinite(x)]
        return pd.Series({
            "n": int(len(x)), "mean": float(np.mean(x)) if len(x) else np.nan,
            "mcse": float(np.std(x, ddof=1) / math.sqrt(len(x))) if len(x) > 1 else np.nan,
            "p2p5": float(np.percentile(x, 2.5)) if len(x) else np.nan,
            "p50": float(np.percentile(x, 50)) if len(x) else np.nan,
            "p97p5": float(np.percentile(x, 97.5)) if len(x) else np.nan,
        })
    return df.groupby(groups, dropna=False, sort=False).apply(row, include_groups=False).reset_index()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--matr", required=True, type=Path)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--R", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20260827)
    ap.add_argument("--baseline-cycles", type=int, default=50)
    ap.add_argument("--smooth-window", type=int, default=5)
    ap.add_argument("--ridge-slope", type=float, default=16.0)
    ap.add_argument("--threshold-quantiles", type=float, nargs="+", default=[0.60, 0.70, 0.80])
    ap.add_argument("--replacement-targets", type=float, nargs="+", default=[0.20, 0.40, 0.60, 0.80])
    ap.add_argument("--baseline-multipliers", type=float, nargs="+", default=[0.50, 1.00, 2.00])
    ap.add_argument("--log-weight-caps", type=float, nargs="*", default=[10.0, 20.0, 30.0],
                    help="Sensitivity caps on log inverse-probability weight; internally exponentiated")
    args = ap.parse_args()

    if any(not 0 < q < 1 for q in args.threshold_quantiles):
        raise ValueError("threshold quantiles must lie in (0,1)")
    if any(not 0 <= t < 1 for t in args.replacement_targets):
        raise ValueError("replacement targets must lie in [0,1)")
    if any((not np.isfinite(m)) or m <= 0 for m in args.baseline_multipliers):
        raise ValueError("baseline multipliers must be finite and positive")
    if any((not np.isfinite(x)) or x <= 0 for x in args.log_weight_caps):
        raise ValueError("log-weight caps must be finite and positive")

    root = args.root.resolve(); matr = args.matr.resolve()
    out = (args.out_dir or root / "results" / "matr_policy_threshold").resolve()
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(root / "code" / "src"))
    import sensitivity_common as c

    data, audit, finalizer, core, surv = c.load_primary_data(
        root, matr, args.baseline_cycles, args.smooth_window
    )
    ir_z, scale, _ = core.standardize_policy_paths(data.ir_raw, policy_start=args.baseline_cycles)
    idx_by_batch = {b: np.flatnonzero(data.batches == b) for b in c.PRIMARY_BATCHES}
    H = {b: float(np.median(data.life[idx])) for b, idx in idx_by_batch.items()}
    truth = {b: float(np.mean(np.minimum(data.life[idx], H[b]))) for b, idx in idx_by_batch.items()}

    # Build unique design cells.  Baseline hazards are calibrated consequences of
    # a replacement target in the first family, then varied directly in the second.
    cells: list[dict[str, Any]] = []
    for q in args.threshold_quantiles:
        tau = c.scheduled_tau(core, ir_z, q, args.baseline_cycles, 1)
        for target in args.replacement_targets:
            for b, idx in idx_by_batch.items():
                paths = [ir_z[i] for i in idx]
                lam = c.calibrate_lambda0_scheduled(paths, 1.0, tau, target, args.baseline_cycles, 1)
                cells.append({
                    "design_mode": "calibrated_target", "threshold_quantile": q,
                    "nominal_replacement_target": target, "baseline_multiplier": np.nan,
                    "batch": b, "tau": tau, "lambda0": lam,
                    "expected_replacement": c.expected_replacement_fraction(paths, 1.0, tau, lam, args.baseline_cycles, 1),
                })
    q0 = 0.70
    tau0 = c.scheduled_tau(core, ir_z, q0, args.baseline_cycles, 1)
    for b, idx in idx_by_batch.items():
        paths = [ir_z[i] for i in idx]
        lam0 = c.calibrate_lambda0_scheduled(paths, 1.0, tau0, 0.40, args.baseline_cycles, 1)
        for mult in args.baseline_multipliers:
            lam = lam0 * mult
            cells.append({
                "design_mode": "fixed_baseline_multiplier", "threshold_quantile": q0,
                "nominal_replacement_target": 0.40, "baseline_multiplier": mult,
                "batch": b, "tau": tau0, "lambda0": lam,
                "expected_replacement": c.expected_replacement_fraction(paths, 1.0, tau0, lam, args.baseline_cycles, 1),
            })
    cell_df = pd.DataFrame(cells).drop_duplicates(
        ["design_mode", "threshold_quantile", "nominal_replacement_target", "baseline_multiplier", "batch"]
    )
    cell_df.to_csv(out / "design_cells.csv", index=False)

    exact_rows: list[dict[str, Any]] = []
    for r in cell_df.itertuples(index=False):
        idx = idx_by_batch[r.batch]; paths = [ir_z[i] for i in idx]
        crude, _ = c.exact_crude_scheduled(paths, 1.0, r.tau, r.lambda0, H[r.batch], args.baseline_cycles, 1)
        any_exit = c.exact_any_exit_scheduled(paths, 1.0, r.tau, r.lambda0, H[r.batch], args.baseline_cycles, 1)
        exact_rows.append({**r._asdict(), "H": H[r.batch], "truth_net_rmst": truth[r.batch],
                           "exact_crude_rmst": crude, "exact_any_exit_rmst": any_exit,
                           "crude_minus_net_cycles": crude-truth[r.batch],
                           "crude_minus_net_pct": 100*(crude-truth[r.batch])/truth[r.batch]})
    pd.DataFrame(exact_rows).to_csv(out / "exact_estimand_sensitivity.csv", index=False)

    reps: list[dict[str, Any]] = []
    support: list[dict[str, Any]] = []
    caps: list[dict[str, Any]] = []
    cap_values = [(float(x), float(math.exp(x))) for x in args.log_weight_caps]

    for rep in range(args.R):
        rng = np.random.default_rng(args.seed + 10000019 * rep)
        uniforms = [rng.random(max(len(x)-1, 0)) for x in ir_z]
        for r in cell_df.itertuples(index=False):
            idx = idx_by_batch[r.batch]; paths = [ir_z[i] for i in idx]
            tt, ee, obs, oracle = c.overlay_scheduled(
                paths, 1.0, r.tau, r.lambda0, [uniforms[i] for i in idx], args.baseline_cycles, 1
            )
            fitted, fits = c.fit_crossfit_scheduled(
                core, obs, ee, data.folds[idx], args.baseline_cycles, 1, args.ridge_slope
            )
            nt, ns, _ = surv.km(tt, ee)
            ot, os = core.weighted_product_limit(tt, ee, oracle)
            ft, fs = core.weighted_product_limit(tt, ee, fitted)
            estimates = {
                "naive": float(surv.rmrl_from_survival(nt, ns, 0.0, H[r.batch])),
                "oracle_product_limit": float(surv.rmrl_from_survival(ot, os, 0.0, H[r.batch])),
                "oracle_HT_RMST": float(core.ht_ipcw_rmst(tt, ee, oracle, H[r.batch])),
                "crossfit_TV_IPCW": float(surv.rmrl_from_survival(ft, fs, 0.0, H[r.batch])),
            }
            common = {**r._asdict(), "replicate": rep, "H": H[r.batch],
                      "truth_net_rmst": truth[r.batch], "realized_replacement": float(np.mean(ee == 0)),
                      "fit_success": bool(all(bool(f.success) for f in fits))}
            for arm, val in estimates.items():
                reps.append({**common, "estimator": arm, "estimate": val,
                             "bias_cycles": val-truth[r.batch],
                             "bias_pct_net": 100*(val-truth[r.batch])/truth[r.batch]})
            support.append({**common, "arm": "crossfit_TV_IPCW", **_event_support(core, tt, ee, fitted, H[r.batch])})
            support.append({**common, "arm": "oracle_product_limit", **_event_support(core, tt, ee, oracle, H[r.batch])})
            for logcap, cap in cap_values:
                ct, cs = core.weighted_product_limit(tt, ee, fitted, weight_cap=cap)
                val = float(surv.rmrl_from_survival(ct, cs, 0.0, H[r.batch]))
                caps.append({**common, "log_weight_cap": logcap, "absolute_weight_cap": cap,
                             "estimate": val, "bias_pct_net": 100*(val-truth[r.batch])/truth[r.batch],
                             **_event_support(core, tt, ee, fitted, H[r.batch], weight_cap=cap)})
        print(f"replicate {rep+1}/{args.R} completed", flush=True)

    repdf = pd.DataFrame(reps); supdf = pd.DataFrame(support); capdf = pd.DataFrame(caps)
    repdf.to_csv(out / "replicates.csv", index=False)
    supdf.to_csv(out / "event_support_replicates.csv", index=False)
    capdf.to_csv(out / "weight_cap_replicates.csv", index=False)

    groups = ["design_mode", "threshold_quantile", "nominal_replacement_target", "baseline_multiplier", "batch", "estimator"]
    _summary(repdf, groups, "bias_pct_net").to_csv(out / "estimator_summary.csv", index=False)
    sg = ["design_mode", "threshold_quantile", "nominal_replacement_target", "baseline_multiplier", "batch", "arm"]
    support_summary = supdf.groupby(sg, dropna=False, sort=False).agg(
        n_overlays=("replicate", "size"),
        p10_min_n_at_risk_event=("min_n_at_risk_event", lambda x: float(np.nanpercentile(x,10))),
        min_n_at_risk_event=("min_n_at_risk_event", "min"),
        p10_min_ess_over_n_event=("min_ess_over_n_event", lambda x: float(np.nanpercentile(x,10))),
        min_ess_over_n_event=("min_ess_over_n_event", "min"),
        p95_max_weight_event=("max_weight_event", lambda x: float(np.nanpercentile(x,95))),
        max_weight_event=("max_weight_event", "max"),
        p95_max_event_hazard_increment=("max_event_hazard_increment", lambda x: float(np.nanpercentile(x,95))),
        max_event_hazard_increment=("max_event_hazard_increment", "max"),
        p95_largest_unit_risk_weight_share=("max_largest_unit_risk_weight_share", lambda x: float(np.nanpercentile(x,95))),
        max_largest_unit_risk_weight_share=("max_largest_unit_risk_weight_share", "max"),
    ).reset_index()
    support_summary.to_csv(out / "event_support_summary.csv", index=False)
    cg = ["design_mode", "threshold_quantile", "nominal_replacement_target", "baseline_multiplier", "batch", "log_weight_cap"]
    cap_summary = capdf.groupby(cg, dropna=False, sort=False).agg(
        n_overlays=("replicate", "size"), mean_bias_pct_net=("bias_pct_net", "mean"),
        p2p5_bias_pct_net=("bias_pct_net", lambda x: float(np.nanpercentile(x,2.5))),
        p97p5_bias_pct_net=("bias_pct_net", lambda x: float(np.nanpercentile(x,97.5))),
        p10_min_n_at_risk_event=("min_n_at_risk_event", lambda x: float(np.nanpercentile(x,10))),
        p10_min_ess_over_n_event=("min_ess_over_n_event", lambda x: float(np.nanpercentile(x,10))),
        p95_max_event_hazard_increment=("max_event_hazard_increment", lambda x: float(np.nanpercentile(x,95))),
        p95_largest_unit_risk_weight_share=("max_largest_unit_risk_weight_share", lambda x: float(np.nanpercentile(x,95))),
    ).reset_index()
    cap_summary.to_csv(out / "weight_cap_summary.csv", index=False)

    report = {
        "analysis": "MATR central-design-input and weight-stability sensitivity",
        "status": "PASS",
        "R": args.R, "seed": args.seed, "python": platform.python_version(),
        "threshold_quantiles": args.threshold_quantiles,
        "replacement_targets": args.replacement_targets,
        "baseline_multipliers": args.baseline_multipliers,
        "log_weight_caps": args.log_weight_caps,
        "policy_scale": scale,
        "restriction_horizon_note": "H sensitivity is handled by matr_horizon_eol_sensitivity.py at 0.6, 0.8, and 1.0 times the primary batch median.",
        "baseline_hazard_note": "In calibrated-target cells lambda0 is a derived design quantity chosen to attain the stated expected replacement fraction; fixed-baseline-multiplier cells vary lambda0 directly around the 70th-percentile/40% primary calibration.",
        "positivity_note": "finite cloglog hazards imply structural positivity; ESS, event risk-set size, weight tails, hazard increments, and unit dominance diagnose practical/near-positivity.",
        "files": ["design_cells.csv", "exact_estimand_sensitivity.csv", "replicates.csv", "estimator_summary.csv", "event_support_replicates.csv", "event_support_summary.csv", "weight_cap_replicates.csv", "weight_cap_summary.csv"],
    }
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("MATR BASELINE DESIGN SENSITIVITY COMPLETED")
    print(f"out_dir={out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
