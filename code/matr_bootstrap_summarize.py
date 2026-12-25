#!/usr/bin/env python3
"""Summarize the MATR bootstrap (Section S13.7, Table S43).

Relative errors use the complete-data RMST of each outer resample. Percentile ranges describe
the variation over resamples of cells and are not confidence intervals.

Reads replicate_results.csv, the full output of matr_bootstrap_run.py, and also writes
replicate_estimates.csv.gz, which keeps the estimates and drops the weight diagnostics. The
repository stores only this compact file. With it as --input every table is
recomputed except support_summary.csv, which needs the diagnostics.

Usage:
    python code/matr_bootstrap_summarize.py --root .
    python code/matr_bootstrap_summarize.py --root . --input results/matr_bootstrap/replicate_estimates.csv.gz --out-dir OUT
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = ("naive", "oracle_tv_ipcw", "crossfit_tv_ipcw")
STAT_MAP = {
    "naive": "naive_signed_gap_pct",
    "oracle_tv_ipcw": "oracle_tv_ipcw_signed_gap_pct",
    "crossfit_tv_ipcw": "crossfit_tv_ipcw_signed_gap_pct",
}


def corrected_summary(values: np.ndarray, inner_var: np.ndarray, r_inner: int):
    sd = float(np.std(values, ddof=1))
    mean_inner = float(np.mean(inner_var))
    residual = mean_inner / max(r_inner, 1)
    variance = max(sd * sd - residual, 0.0)
    se = math.sqrt(variance)
    return sd, mean_inner, residual, variance, se


def prepare_bootstrap_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Validate and add truth-relative signed and absolute errors."""
    required = {
        "outer_b", "batch_label", "beta", "inner_r", "arm", "estimate",
        "truth_net_rmst", "exact_crude_rmst", "fit_success",
    }
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(f"missing columns: {missing}")

    d = raw[(raw.beta.astype(float) == 1.0) & raw.arm.isin(ARMS)].copy()
    d = d[d.fit_success.astype(bool)].copy()
    if d.empty:
        raise ValueError("no successful beta=1 bootstrap rows")

    for col in ("estimate", "truth_net_rmst", "exact_crude_rmst"):
        d[col] = pd.to_numeric(d[col], errors="coerce")
    if not np.isfinite(d[["estimate", "truth_net_rmst", "exact_crude_rmst"]].to_numpy(float)).all():
        raise ValueError("estimate, truth_net_rmst, and exact_crude_rmst must be finite")
    if (d.truth_net_rmst <= 0).any():
        raise ValueError("truth_net_rmst must be positive")

    # The finite-cohort truth must be identical across arms and inner overlays
    # within an outer resample/batch, but may differ across outer resamples.
    truth_nunique = d.groupby(["outer_b", "batch_label"])["truth_net_rmst"].nunique()
    if int(truth_nunique.max()) != 1:
        bad = truth_nunique[truth_nunique != 1]
        raise ValueError(f"inconsistent resample truth within outer/batch: {bad.index.tolist()[:5]}")
    crude_nunique = d.groupby(["outer_b", "batch_label"])["exact_crude_rmst"].nunique()
    if int(crude_nunique.max()) != 1:
        bad = crude_nunique[crude_nunique != 1]
        raise ValueError(f"inconsistent exact crude functional within outer/batch: {bad.index.tolist()[:5]}")

    d["signed_gap_pct"] = 100.0 * (d.estimate - d.truth_net_rmst) / d.truth_net_rmst
    d["absolute_gap_pct"] = d.signed_gap_pct.abs()
    return d


def _row(
    *, batch: str, statistic: str, vals: np.ndarray, inner_var: np.ndarray,
    r_inner: int, b_outer: int, point: float,
) -> dict[str, object]:
    sd, mean_inner, residual, variance, se = corrected_summary(vals, inner_var, r_inner)
    lo = float(np.percentile(vals, 2.5))
    hi = float(np.percentile(vals, 97.5))
    return {
        "prefix_B": b_outer,
        "R_inner": r_inner,
        "batch_label": batch,
        "beta": 1.0,
        "statistic": statistic,
        "outer_mean": float(vals.mean()),
        "raw_outer_sd": sd,
        "mean_inner_variance": mean_inner,
        "residual_inner_mc_variance_of_mean": residual,
        "descriptive_percentile_lo": lo,
        "descriptive_percentile_hi": hi,
        "full_cohort_reference_point": point,
        "redesign_center_minus_reference": float(vals.mean() - point),
        "n_outer": int(len(vals)),
    }


def summarize(raw: pd.DataFrame, point_table: pd.DataFrame) -> pd.DataFrame:
    d = prepare_bootstrap_data(raw)
    r_inner = int(d.inner_r.nunique())
    b_outer = int(d.outer_b.nunique())
    batches = list(dict.fromkeys(d.batch_label.astype(str)))

    point = point_table[
        (point_table.beta.astype(float) == 1.0) & point_table.arm.isin(ARMS)
    ].set_index(["scope", "arm"])["mean_signed_gap_pct"].astype(float).to_dict()

    grouped = d.groupby(["outer_b", "batch_label", "arm"])["signed_gap_pct"].agg(
        ["mean", "var", "count"]
    ).reset_index()
    rows: list[dict[str, object]] = []

    for batch in batches:
        gb = grouped[grouped.batch_label == batch]
        for arm in ARMS:
            g = gb[gb.arm == arm].sort_values("outer_b")
            vals = g["mean"].to_numpy(float)
            inner_var = g["var"].fillna(0.0).to_numpy(float)
            rows.append(_row(
                batch=batch,
                statistic=STAT_MAP[arm],
                vals=vals,
                inner_var=inner_var,
                r_inner=r_inner,
                b_outer=b_outer,
                point=float(point[(batch, arm)]),
            ))

        piv = d[d.batch_label == batch].pivot_table(
            index=["outer_b", "inner_r"], columns="arm", values="signed_gap_pct"
        ).reset_index()
        required_arms = {"naive", "crossfit_tv_ipcw"}
        if not required_arms.issubset(piv.columns):
            raise ValueError(f"paired arms missing for {batch}")
        piv["signed_error_diff_pp"] = piv.crossfit_tv_ipcw - piv.naive
        piv["absolute_error_diff_pp"] = piv.crossfit_tv_ipcw.abs() - piv.naive.abs()

        paired_points = {
            "crossfit_minus_naive_signed_error_pp": float(
                point[(batch, "crossfit_tv_ipcw")] - point[(batch, "naive")]
            ),
            "crossfit_minus_naive_absolute_error_pp": float(
                abs(point[(batch, "crossfit_tv_ipcw")]) - abs(point[(batch, "naive")])
            ),
        }
        for statistic, column in (
            ("crossfit_minus_naive_signed_error_pp", "signed_error_diff_pp"),
            ("crossfit_minus_naive_absolute_error_pp", "absolute_error_diff_pp"),
        ):
            outer = piv.groupby("outer_b")[column].agg(["mean", "var"]).reset_index().sort_values("outer_b")
            rows.append(_row(
                batch=batch,
                statistic=statistic,
                vals=outer["mean"].to_numpy(float),
                inner_var=outer["var"].fillna(0.0).to_numpy(float),
                r_inner=r_inner,
                b_outer=b_outer,
                point=paired_points[statistic],
            ))

    return pd.DataFrame(rows).sort_values(["batch_label", "statistic"]).reset_index(drop=True)


def estimand_scale_diagnostic(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare two distinct contrasts only on a common engineering scale.

    The estimand contrast changes the target (exact cause-1-free crude functional
    minus finite-cohort net RMST).  The estimator contrast changes the procedure
    for the same net-RMST target (cross-fitted TV-IPCW minus naive KM).  Their
    ratio is explicitly descriptive; it is not a test, confidence interval, or
    estimator/estimand ranking.
    """
    required={"outer_b","batch_label","beta","inner_r","arm","estimate",
              "truth_net_rmst","exact_crude_rmst","fit_success"}
    missing=sorted(required-set(raw.columns))
    if missing:
        raise ValueError(f"missing columns for scale diagnostic: {missing}")
    x=raw[(pd.to_numeric(raw.beta,errors="coerce")==1.0) & raw.arm.isin(ARMS)].copy()
    for col in ("estimate","truth_net_rmst","exact_crude_rmst"):
        x[col]=pd.to_numeric(x[col],errors="coerce")
    x["fit_success_bool"]=x.fit_success.astype(str).str.lower().isin({"true","1","yes"})
    # The target contrast is deterministic within each outer resample/batch.
    target=(x.groupby(["outer_b","batch_label"],as_index=False)
              .agg(truth_net_rmst=("truth_net_rmst","first"),
                   exact_crude_rmst=("exact_crude_rmst","first"),
                   truth_nunique=("truth_net_rmst","nunique"),
                   crude_nunique=("exact_crude_rmst","nunique")))
    if (target.truth_nunique!=1).any() or (target.crude_nunique!=1).any():
        raise ValueError("target quantities vary within outer/batch")
    target["estimand_contrast_cycles"]=target.exact_crude_rmst-target.truth_net_rmst
    target["estimand_contrast_pct_net"]=100*target.estimand_contrast_cycles/target.truth_net_rmst

    good=x[x.fit_success_bool].copy()
    piv=good.pivot_table(index=["outer_b","batch_label","inner_r"],columns="arm",values="estimate").reset_index()
    if not {"naive","crossfit_tv_ipcw"}.issubset(piv.columns):
        raise ValueError("paired naive/crossfit estimates are missing")
    piv=piv.dropna(subset=["naive","crossfit_tv_ipcw"]).copy()
    piv["estimator_movement_cycles"]=piv.crossfit_tv_ipcw-piv.naive
    movement=(piv.groupby(["outer_b","batch_label"],as_index=False)
                .agg(estimator_movement_cycles=("estimator_movement_cycles","mean"),
                     estimator_movement_inner_sd=("estimator_movement_cycles","std"),
                     n_paired_inner=("estimator_movement_cycles","size")))
    d=target.merge(movement,on=["outer_b","batch_label"],how="left",validate="one_to_one")
    d["estimator_movement_pct_net"]=100*d.estimator_movement_cycles/d.truth_net_rmst
    denom=d.estimator_movement_cycles.abs()
    d["abs_estimand_to_estimator_scale_ratio"]=np.where(
        denom>1e-12,d.estimand_contrast_cycles.abs()/denom,np.inf)
    d["ratio_gt_1"]=d.abs_estimand_to_estimator_scale_ratio>1.0
    d["interpretation"]="descriptive common-unit scale diagnostic; contrasts answer different inferential questions"

    rows=[]
    for batch,g in d.groupby("batch_label",sort=False):
        ratio=g.abs_estimand_to_estimator_scale_ratio.to_numpy(float)
        finite=ratio[np.isfinite(ratio)]
        def q(v,p): return float(np.percentile(v,p)) if len(v) else np.nan
        rows.append({
            "batch_label":batch,"n_outer":int(len(g)),
            "mean_estimand_contrast_cycles":float(g.estimand_contrast_cycles.mean()),
            "p2p5_estimand_contrast_cycles":q(g.estimand_contrast_cycles.to_numpy(float),2.5),
            "p97p5_estimand_contrast_cycles":q(g.estimand_contrast_cycles.to_numpy(float),97.5),
            "mean_estimator_movement_cycles":float(g.estimator_movement_cycles.mean()),
            "p2p5_estimator_movement_cycles":q(g.estimator_movement_cycles.dropna().to_numpy(float),2.5),
            "p97p5_estimator_movement_cycles":q(g.estimator_movement_cycles.dropna().to_numpy(float),97.5),
            "median_abs_scale_ratio":float(np.median(finite)) if len(finite) else np.inf,
            "p2p5_abs_scale_ratio":q(finite,2.5),"p97p5_abs_scale_ratio":q(finite,97.5),
            "fraction_ratio_gt_1":float(np.mean(g.ratio_gt_1)),
            "interpretation":"descriptive redesign distribution; not an inferential commensurability claim or ranking",
        })
    return d,pd.DataFrame(rows)


def support_summary_from_raw(raw: pd.DataFrame, b_outer: int) -> pd.DataFrame:
    """Summarize support without deleting failed fits before failure counting."""
    x=raw[(pd.to_numeric(raw.beta,errors="coerce")==1.0) & raw.arm.isin(ARMS)].copy()
    x["fit_success_bool"]=x.fit_success.astype(str).str.lower().isin({"true","1","yes"})
    numeric=["max_weight","min_ess_over_risk","min_n_at_risk_at_failure",
             "max_weighted_hazard_increment","max_largest_unit_risk_weight_share"]
    for col in numeric:
        if col in x.columns: x[col]=pd.to_numeric(x[col],errors="coerce")
    rows=[]
    for (batch,beta,arm),g in x.groupby(["batch_label","beta","arm"],sort=False):
        ok=g[g.fit_success_bool]
        def pct(col,p):
            if col not in ok.columns: return np.nan
            v=ok[col].to_numpy(float); v=v[np.isfinite(v)]
            return float(np.percentile(v,p)) if len(v) else np.nan
        def ext(col,kind):
            if col not in ok.columns: return np.nan
            v=ok[col].to_numpy(float); v=v[np.isfinite(v)]
            if not len(v): return np.nan
            return float(np.max(v) if kind=="max" else np.min(v))
        rows.append({
            "prefix_B":b_outer,"batch_label":batch,"beta":float(beta),"arm":arm,
            "n_rows":int(len(g)),"n_successful":int(len(ok)),
            "fit_failure_fraction":float(1.0-g.fit_success_bool.mean()),
            "p95_max_weight":pct("max_weight",95),"p99_max_weight":pct("max_weight",99),
            "max_weight":ext("max_weight","max"),
            "p10_min_ess":pct("min_ess_over_risk",10),"p01_min_ess":pct("min_ess_over_risk",1),
            "min_ess":ext("min_ess_over_risk","min"),
            "p10_min_n_at_risk_at_failure":pct("min_n_at_risk_at_failure",10),
            "min_n_at_risk_at_failure":ext("min_n_at_risk_at_failure","min"),
            "p95_max_weighted_hazard_increment":pct("max_weighted_hazard_increment",95),
            "max_weighted_hazard_increment":ext("max_weighted_hazard_increment","max"),
            "p95_largest_unit_risk_weight_share":pct("max_largest_unit_risk_weight_share",95),
            "max_largest_unit_risk_weight_share":ext("max_largest_unit_risk_weight_share","max"),
            "exp_clipping_fraction":float(pd.to_numeric(ok.get("exp_clipping",pd.Series(dtype=float)),errors="coerce").mean()) if "exp_clipping" in ok else np.nan,
            "solver_fallback_fraction":float(ok.solver_fallback.astype(str).str.lower().isin({"true","1","yes"}).mean()) if "solver_fallback" in ok else np.nan,
        })
    return pd.DataFrame(rows)


COMPACT_KEYS = ["outer_b", "batch_label", "inner_r"]
COMPACT_TRUTH = ["truth_net_rmst", "exact_crude_rmst"]


def to_compact(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per outer resample, batch, and inner replication; one column per arm."""
    d = raw[(raw.beta.astype(float) == 1.0) & raw.arm.isin(ARMS)]
    wide = d.pivot(index=COMPACT_KEYS, columns="arm", values="estimate")[list(ARMS)]
    first = d[d.arm == "naive"].set_index(COMPACT_KEYS)[COMPACT_TRUTH]
    return first.join(wide).reset_index()


def from_compact(wide: pd.DataFrame) -> pd.DataFrame:
    long = wide.melt(id_vars=COMPACT_KEYS + COMPACT_TRUTH, value_vars=list(ARMS), var_name="arm", value_name="estimate")
    return long.assign(beta=1.0, fit_success=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    root = args.root.resolve()
    out = (args.out_dir or root / "results" / "matr_bootstrap").resolve()
    out.mkdir(parents=True, exist_ok=True)
    inp = (args.input or out / "replicate_results.csv").resolve()

    raw = pd.read_csv(inp)
    compact = "arm" not in raw.columns
    if compact:
        raw = from_compact(raw)
    else:
        to_compact(raw).to_csv(out / "replicate_estimates.csv.gz", index=False)
    point_table = pd.read_csv(root / "results" / "matr_primary" / "estimator_summary.csv")
    intervals = summarize(raw, point_table)
    intervals.to_csv(out / "redesign_summary.csv", index=False)

    d = prepare_bootstrap_data(raw)
    b_outer = int(d.outer_b.nunique())
    r_inner = int(d.inner_r.nunique())
    if not compact:
        support_summary_from_raw(raw, b_outer).to_csv(out / "support_summary.csv", index=False)

    scale_rows, scale_summary = estimand_scale_diagnostic(raw)
    scale_rows.to_csv(out / "estimand_estimator_scale_replicates.csv", index=False)
    scale_summary.to_csv(out / "estimand_estimator_scale_summary.csv", index=False)

    truth_by_outer = d.groupby(["outer_b", "batch_label"])["truth_net_rmst"].first().reset_index()
    truth_by_outer.to_csv(out / "resample_truth_audit.csv", index=False)

    report = {
        "analysis": "MATR joint cell-and-policy redesign with resample-specific endpoint truth",
        "status": "PASS",
        "B": b_outer,
        "R_inner": r_inner,
        "n_input_rows": int(len(raw)),
        "n_interval_rows": int(len(intervals)),
        "truth_source": "truth_net_rmst stored for each outer_b and batch_label",
        "policy_resampling_mode": "adaptive_redesign",
        "range_interpretation": "descriptive cell-and-policy redesign distribution; not a confidence interval and not evaluated by a zero threshold",
        "paired_statistics": [
            "crossfit_minus_naive_signed_error_pp",
            "crossfit_minus_naive_absolute_error_pp",
        ],
        "scale_diagnostic": {
            "files": ["estimand_estimator_scale_replicates.csv", "estimand_estimator_scale_summary.csv"],
            "interpretation": "descriptive common-unit scale diagnostic; target and estimator contrasts answer different inferential questions and are not treated as statistically commensurate",
        },
        "support_failure_accounting": "fit failures are counted from unfiltered beta=1 raw rows; support quantiles use successful rows only",
    }
    (out / "summary_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("MATR BOOTSTRAP SUMMARY COMPLETED")
    print("status=PASS")
    print(f"B={b_outer}; R_inner={r_inner}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
