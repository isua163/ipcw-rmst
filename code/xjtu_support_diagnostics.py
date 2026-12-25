#!/usr/bin/env python3
"""XJTU-SY leave-one-unit-out fits on raw RMS: errors and weight diagnostics (Table S23).

For every replication (seed 20260715 + r) the script fits the unpenalized censoring model in
sample and leave-one-unit-out, and writes the RMST errors with and without weight caps
(Panels A-C, 5,000 replications) and the risk-set and weight diagnostics at 0.25 H, 0.5 H, and H
(Panel D, 1,000 replications). The exact commands are in reproduce.py.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from src._survival import rmrl_from_survival  # noqa: E402
from src.arms.base import Dataset  # noqa: E402
from src.arms.ipcw_correction import (  # noqa: E402
    TimeVaryingIPCWArm,
    _cumhaz_before_times,
    _fit_cloglog,
    _person_period,
)
from src.data_xjtu import health_threshold, infer_xjtu_conditions, load_all_hi  # noqa: E402
from src.xjtu_policy import overlay  # noqa: E402
from src.weights import (  # noqa: E402
    effective_logweights, ess_from_relative_weights, relative_weights,
    safe_exp_quantiles, safe_exp_scalar, validate_weight_cap,
)


def atomic_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def crossfit_cumhaz(ds):
    """Fit one censoring model per held-out unit and return cumulative hazards."""
    n = len(ds.unit_id)
    cum = []
    for i in range(n):
        keep = np.arange(n) != i
        train = Dataset(
            ds.unit_id[keep],
            ds.Ttil[keep],
            ds.event[keep],
            ds.x_obs[keep],
            [ds.hi_obs[k] for k in np.flatnonzero(keep)],
        )
        x, y = _person_period(train.hi_obs, train.event)
        fit = _fit_cloglog(x, y)
        cum.append(_cumhaz_before_times(ds.hi_obs[i], fit.intercept, fit.slope))
    return cum


def diagnostics_from_cumhaz(ds, cumhaz, times, weight_cap=None,
                             diagnostic_log_threshold=30.0):
    cap = validate_weight_cap(weight_cap)
    rows = []
    for label, u0 in times:
        u = int(max(1, round(float(u0))))
        idx = np.flatnonzero(ds.Ttil >= u)
        if len(idx) == 0:
            rows.append(dict(
                checkpoint=label, time=u, n_at_risk=0, ess=0.0,
                ess_over_n_at_risk=np.nan, weight_median=np.nan,
                weight_p95=np.nan, weight_p99=np.nan, max_weight=np.nan,
                max_log_weight=np.nan, max_weight_unit=-1,
                n_logweight_above_threshold=0,
                fraction_logweight_above_threshold=np.nan,
                diagnostic_log_threshold=float(diagnostic_log_threshold),
                n_exp_clipped=0, exponent_clip_fraction=0.0,
                weight_cap=(np.nan if cap is None else cap),
            ))
            continue
        raw_logw = np.asarray([
            cumhaz[i][min(u, len(cumhaz[i]) - 1)] for i in idx
        ], dtype=float)
        effective = effective_logweights(raw_logw, cap)
        w = relative_weights(raw_logw, cap)
        ess = ess_from_relative_weights(w)
        imax = int(np.argmax(effective))
        q = safe_exp_quantiles(effective, [0.50, 0.95, 0.99])
        above = raw_logw > float(diagnostic_log_threshold)
        rows.append(dict(
            checkpoint=label, time=u, n_at_risk=int(len(idx)), ess=ess,
            ess_over_n_at_risk=ess / len(idx), weight_median=q[0],
            weight_p95=q[1], weight_p99=q[2],
            max_weight=safe_exp_scalar(float(effective[imax])),
            max_log_weight=float(effective[imax]), max_weight_unit=int(idx[imax]),
            n_logweight_above_threshold=int(above.sum()),
            fraction_logweight_above_threshold=float(above.mean()),
            diagnostic_log_threshold=float(diagnostic_log_threshold),
            n_exp_clipped=0, exponent_clip_fraction=0.0,
            weight_cap=(np.nan if cap is None else cap),
        ))
    return rows


def rmst_from_cumhaz(ds, cumhaz, H, weight_cap=None):
    """Weighted product-limit RMST with exact log normalization and optional cap."""
    cap = validate_weight_cap(weight_cap)
    fails = np.unique(ds.Ttil[ds.event == 1])
    surv = 1.0
    times, vals = [], []
    event_max_logw = -np.inf
    max_increment = 0.0
    for u0 in fails:
        u = int(round(float(u0)))
        idx = np.flatnonzero(ds.Ttil >= u0)
        raw = np.asarray([cumhaz[i][min(u, len(cumhaz[i]) - 1)] for i in idx], float)
        if raw.size:
            event_max_logw = max(event_max_logw, float(np.max(raw)))
        w = relative_weights(raw, cap)
        denom = float(w.sum())
        if denom <= 0:
            continue
        dead = (ds.Ttil[idx] == u0) & (ds.event[idx] == 1)
        increment = float(w[dead].sum() / denom)
        max_increment = max(max_increment, increment)
        surv *= max(0.0, 1.0 - increment)
        times.append(float(u0)); vals.append(float(surv))
    estimate = float(H) if not times else float(rmrl_from_survival(np.asarray(times), np.asarray(vals), 0.0, H))
    return estimate, float(event_max_logw), float(max_increment)


def run_weight_diagnostics(args, trajs, conditions, H, tau):
    rows = []
    rmst_rows = []
    times = [("p25", 0.25 * H), ("p50", 0.50 * H), ("H", H)]
    caps = [None] + sorted(set(float(x) for x in args.weight_caps))
    start = time.time()
    for r in range(args.R_diagnostics):
        seed = args.seed + r
        for beta in args.betas:
            rng = np.random.default_rng(seed)
            ds, lam0 = overlay(trajs, beta, args.sigma, args.c, tau, rng)
            same = TimeVaryingIPCWArm().fit(ds)
            cross = crossfit_cumhaz(ds)
            zero_cumhaz = [np.zeros(len(hi) + 1, float) for hi in ds.hi_obs]
            naive_estimate, _, naive_max_increment = rmst_from_cumhaz(ds, zero_cumhaz, H, None)
            truth = float(np.mean(np.minimum([len(h) for h in trajs], H)))
            rmst_rows.append(dict(
                replicate=r, seed=seed, beta=beta, arm="naive",
                weight_cap=np.nan, cap_label="not_applicable",
                estimate=naive_estimate, truth=truth,
                signed_error_pct=100.0 * (naive_estimate - truth) / truth,
                absolute_error_pct=abs(100.0 * (naive_estimate - truth) / truth),
                censor_fraction=float(np.mean(ds.event == 0)),
                no_censoring_overlay=bool(np.all(ds.event == 1)),
                event_max_log_weight=0.0,
                exceeds_diagnostic_log_threshold=False,
                max_weighted_hazard_increment=naive_max_increment,
            ))
            for arm, cumhaz in (("tv_same_sample", same.cumhaz_before_),
                                ("tv_crossfit", cross)):
                for cap in caps:
                    estimate, event_max_logw, max_increment = rmst_from_cumhaz(ds, cumhaz, H, cap)
                    rmst_rows.append(dict(
                        replicate=r, seed=seed, beta=beta, arm=arm,
                        weight_cap=(np.nan if cap is None else cap),
                        cap_label=("uncapped" if cap is None else f"{cap:.12g}"),
                        estimate=estimate, truth=truth,
                        signed_error_pct=100.0 * (estimate - truth) / truth,
                        absolute_error_pct=abs(100.0 * (estimate - truth) / truth),
                        censor_fraction=float(np.mean(ds.event == 0)),
                        no_censoring_overlay=bool(np.all(ds.event == 1)),
                        event_max_log_weight=event_max_logw,
                        exceeds_diagnostic_log_threshold=bool(event_max_logw > args.diagnostic_log_threshold),
                        max_weighted_hazard_increment=max_increment,
                    ))
                    for d in diagnostics_from_cumhaz(
                        ds, cumhaz, times, weight_cap=cap,
                        diagnostic_log_threshold=args.diagnostic_log_threshold,
                    ):
                        max_unit = int(d.pop("max_weight_unit"))
                        rows.append(dict(
                            replicate=r, seed=seed, beta=beta, arm=arm,
                            lambda0=lam0,
                            censor_fraction=float(np.mean(ds.event == 0)),
                            max_weight_unit=max_unit,
                            max_weight_condition=(str(conditions[max_unit]) if max_unit >= 0 else ""),
                            **d,
                        ))
        if (r + 1) % args.checkpoint_every == 0 or r + 1 == args.R_diagnostics:
            print(f"diagnostics: {r+1}/{args.R_diagnostics}; elapsed={(time.time()-start)/60:.1f} min", flush=True)

    rep = pd.DataFrame(rows)
    atomic_csv(rep, args.out_dir / "weight_diagnostics.csv")
    group = ["beta", "arm", "weight_cap", "checkpoint", "time"]
    summary = (
        rep.groupby(group, dropna=False)
        .agg(
            n_rows=("replicate", "count"),
            n_at_risk_median=("n_at_risk", "median"),
            n_at_risk_p10=("n_at_risk", lambda x: x.quantile(0.10)),
            ess_ratio_median=("ess_over_n_at_risk", "median"),
            ess_ratio_p10=("ess_over_n_at_risk", lambda x: x.quantile(0.10)),
            max_log_weight_p95=("max_log_weight", lambda x: x.quantile(0.95)),
            max_log_weight_max=("max_log_weight", "max"),
            max_weight_p95=("max_weight", lambda x: x.quantile(0.95)),
            max_weight_max=("max_weight", "max"),
            logweight_threshold_exceedance_fraction=("fraction_logweight_above_threshold", "mean"),
            exponent_clip_fraction=("exponent_clip_fraction", "mean"),
        ).reset_index()
    )
    atomic_csv(summary, args.out_dir / "weight_diagnostics_summary.csv")

    rmst_rep = pd.DataFrame(rmst_rows)
    atomic_csv(rmst_rep, args.out_dir / "rmst_weight_cap_replicates.csv")
    rmst_summary = (
        rmst_rep.groupby(["beta", "arm", "weight_cap", "cap_label"], dropna=False)
        .agg(
            n_overlays=("replicate", "count"),
            mean_signed_error_pct=("signed_error_pct", "mean"),
            mean_absolute_error_pct=("absolute_error_pct", "mean"),
            p025_signed_error_pct=("signed_error_pct", lambda x: x.quantile(0.025)),
            p975_signed_error_pct=("signed_error_pct", lambda x: x.quantile(0.975)),
            boundary_hit_fraction=("exceeds_diagnostic_log_threshold", "mean"),
            no_censoring_overlay_fraction=("no_censoring_overlay", "mean"),
            max_uncapped_log_weight=("event_max_log_weight", "max"),
            p95_max_hazard_increment=("max_weighted_hazard_increment", lambda x: x.quantile(0.95)),
            max_hazard_increment=("max_weighted_hazard_increment", "max"),
        ).reset_index()
    )
    atomic_csv(rmst_summary, args.out_dir / "rmst_weight_cap_summary.csv")

    dominance = (
        rep[rep.max_weight_unit >= 0]
        .groupby(["beta", "arm", "weight_cap", "checkpoint", "max_weight_unit", "max_weight_condition"], dropna=False)
        .size().rename("times_maximum_weight").reset_index()
        .sort_values(["beta", "arm", "checkpoint", "times_maximum_weight"],
                     ascending=[True, True, True, False])
    )
    atomic_csv(dominance, args.out_dir / "weight_unit_dominance.csv")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--xjtu", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("results/xjtu_support"))
    ap.add_argument("--sigma", type=float, default=0.5)
    ap.add_argument("--c", type=float, default=0.4)
    ap.add_argument("--tau-percentile", type=float, default=70.0)
    ap.add_argument("--horizon-quantile", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=20260715)
    ap.add_argument("--R-diagnostics", type=int, default=5000)
    ap.add_argument("--betas", type=float, nargs="+", default=[0.0, 1.0],
                    help="selection-strength values")
    ap.add_argument("--checkpoint-every", type=int, default=10)
    ap.add_argument("--diagnostic-log-threshold", type=float, default=30.0,
                    help="report, but do not clip, log-weights above this value")
    ap.add_argument("--weight-caps", type=float, nargs="*", default=[100.0, 10000.0, 1000000.0],
                    help="absolute IPC weight caps for labeled sensitivity rows")
    return ap.parse_args()


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    trajs, names = load_all_hi(str(args.xjtu))
    conditions = infer_xjtu_conditions(names)
    H = float(np.quantile([len(h) for h in trajs], args.horizon_quantile))
    tau = float(health_threshold(trajs, args.tau_percentile, "unit"))
    print(f"loaded {len(trajs)} trajectories; H={H:g}; tau={tau:g}", flush=True)

    run_weight_diagnostics(args, trajs, conditions, H, tau)


if __name__ == "__main__":
    main()
