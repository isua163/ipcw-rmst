#!/usr/bin/env python3
"""XJTU-SY penalized leave-one-unit-out fits on scaled RMS (Section S8.3, Table S24).

Arms, on the replications of xjtu_support_diagnostics.py (seed 20260715 + r):

* ``naive``               Kaplan-Meier;
* ``loou_raw``            the unpenalized fit on raw RMS of Table S23;
* ``loou_scaled_rho{r}``  fit on RMS divided by the unit-weighted IQR of the training
                          bearings, with ridge r on the slope (default 0, 1, 4, 16).

Each fitted arm is evaluated without truncation and with weights truncated at 10, 20, and exp(10).

Usage:
    python code/xjtu_penalized_fits.py --xjtu DATA/XJTU-SY --R 1000
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import xjtu_support_diagnostics as SD  # noqa: E402
from src.arms.ipcw_correction import _cumhaz_before_times, _person_period  # noqa: E402
from src.matr_ipcw import fit_cloglog_fast, unit_equal_iqr_scale  # noqa: E402
from src.xjtu_policy import overlay  # noqa: E402


def loou_scaled_ridge(ds, rho: float):
    """LOOU cumulative hazards from a ridge-penalized cloglog fit on IQR-scaled RMS."""
    n = len(ds.unit_id)
    cum, slopes, fails = [], [], 0
    for i in range(n):
        keep = np.flatnonzero(np.arange(n) != i)
        train = [np.asarray(ds.hi_obs[k], float) for k in keep]
        scale = unit_equal_iqr_scale(train)
        x, y = _person_period([h / scale for h in train], ds.event[keep])
        fit = fit_cloglog_fast(x, y, ridge_slope=float(rho))
        if not fit.success:
            fails += 1
        slopes.append(float(fit.slope) / scale)          # slope per raw RMS unit
        cum.append(_cumhaz_before_times(np.asarray(ds.hi_obs[i], float) / scale, fit.intercept, fit.slope))
    return cum, float(np.mean(slopes)), fails


def n_at_risk(ds, t: float) -> int:
    return int(np.sum(ds.Ttil >= t))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xjtu", required=True, type=Path)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--R", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20260715)
    ap.add_argument("--sigma", type=float, default=0.5)
    ap.add_argument("--c", type=float, default=0.4)
    ap.add_argument("--tau-percentile", type=float, default=70.0)
    ap.add_argument("--horizon-quantile", type=float, default=0.5)
    ap.add_argument("--ridges", type=float, nargs="+", default=[0.0, 1.0, 4.0, 16.0])
    ap.add_argument("--caps", type=float, nargs="*", default=[10.0, 20.0, math.exp(10.0)])
    ap.add_argument("--log-threshold", type=float, default=30.0)
    ap.add_argument("--checkpoint-every", type=int, default=50)
    ap.add_argument("--quick-check", action="store_true", help="3 replicates, to test the setup")
    a = ap.parse_args()

    root = HERE.parent
    out = (a.out_dir or root / "results" / "xjtu_penalized_fits").resolve()
    out.mkdir(parents=True, exist_ok=True)
    rep_path = out / "replicates.csv"

    trajs, names = SD.load_all_hi(str(a.xjtu))
    H = float(np.quantile([len(h) for h in trajs], a.horizon_quantile))
    tau = float(SD.health_threshold(trajs, a.tau_percentile, "unit"))
    truth = float(np.mean(np.minimum([len(h) for h in trajs], H)))
    print(f"loaded {len(trajs)} trajectories; H={H:g}; tau={tau:g}; truth={truth:.3f}", flush=True)
    R = 3 if a.quick_check else int(a.R)

    done: set[int] = set()
    rows: list[dict] = []
    if rep_path.exists() and not a.quick_check:
        old = pd.read_csv(rep_path)
        rows = old.to_dict("records")
        done = set(int(r) for r in old.replicate.unique())
        print(f"resuming: {len(done)} replicates already in {rep_path}", flush=True)

    t0 = time.time()
    for r in range(R):
        if r in done:
            continue
        seed = a.seed + r
        rng = np.random.default_rng(seed)
        ds, lam0 = overlay(trajs, 1.0, a.sigma, a.c, tau, rng)
        base = {"replicate": r, "seed": seed, "censor_fraction": float(np.mean(ds.event == 0)),
                "n_at_risk_H": n_at_risk(ds, H)}

        def add(arm, cap, est, mlw=np.nan, inc=np.nan, extra=None):
            gap = 100.0 * (est - truth) / truth if np.isfinite(est) else np.nan
            rows.append({**base, "arm": arm, "cap": ("none" if cap is None else f"{cap:g}"),
                         "estimate": est, "signed_pct": gap, "abs_pct": abs(gap) if np.isfinite(gap) else np.nan,
                         "event_max_logw": mlw, "exceeds_log_threshold": bool(np.isfinite(mlw) and mlw > a.log_threshold),
                         "max_hazard_increment": inc, **(extra or {})})

        zero = [np.zeros(len(hi) + 1, float) for hi in ds.hi_obs]
        est, _, inc = SD.rmst_from_cumhaz(ds, zero, H, None)
        add("naive", None, est, 0.0, inc)

        arms = []
        try:
            arms.append(("loou_raw", SD.crossfit_cumhaz(ds), {}))
        except Exception as exc:
            add("loou_raw", None, np.nan, extra={"fit_error": f"{type(exc).__name__}: {exc}"})
        for rho in a.ridges:
            try:
                cum, slope, fails = loou_scaled_ridge(ds, rho)
                arms.append((f"loou_scaled_rho{rho:g}", cum, {"mean_slope_raw_units": slope, "failed_fits": fails}))
            except Exception as exc:
                add(f"loou_scaled_rho{rho:g}", None, np.nan, extra={"fit_error": f"{type(exc).__name__}: {exc}"})
        for arm, cum, extra in arms:
            for cap in [None, *a.caps]:
                est, mlw, inc = SD.rmst_from_cumhaz(ds, cum, H, cap)
                add(arm, cap, est, mlw, inc, extra)

        if (r + 1) % a.checkpoint_every == 0 or r + 1 == R:
            pd.DataFrame(rows).to_csv(rep_path, index=False)
            print(f"replicate {r + 1}/{R}; elapsed {(time.time() - t0) / 60:.1f} min", flush=True)

    rep = pd.DataFrame(rows)
    rep.to_csv(rep_path, index=False)
    summ = (rep.groupby(["arm", "cap"], sort=False)
            .agg(n_valid=("signed_pct", "count"),
                 n_failed=("signed_pct", lambda s: int(s.isna().sum())),
                 mean_signed_pct=("signed_pct", "mean"),
                 mcse_signed=("signed_pct", lambda s: s.std(ddof=1) / math.sqrt(max(s.count(), 1))),
                 mean_abs_pct=("abs_pct", "mean"),
                 p2p5_signed=("signed_pct", lambda s: s.quantile(0.025)),
                 p97p5_signed=("signed_pct", lambda s: s.quantile(0.975)),
                 frac_log_weight_over_threshold=("exceeds_log_threshold", "mean"),
                 max_event_logw=("event_max_logw", "max"))
            .reset_index())
    summ.to_csv(out / "summary.csv", index=False)
    (out / "report.json").write_text(json.dumps({
        "R": R, "seed": a.seed, "sigma": a.sigma, "c": a.c, "H": H, "tau": tau, "truth": truth,
        "ridges": a.ridges, "caps": a.caps,
        "note": "loou_raw without truncation equals the first R replications of Table S23",
    }, indent=2), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(summ.to_string(index=False))
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
