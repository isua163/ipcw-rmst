#!/usr/bin/env python3
"""XJTU-SY known-weight IPCW-KM and IPCW-HT on the replications of Table S27.

Repeats the policy draws of xjtu_support_diagnostics.py (seed 20260715 + r, beta = 1,
sigma = 0.5, 40% expected replacement, unit-weighted 70th-percentile threshold, H = median
trajectory length) and adds the exact censoring survival G_i(u-). For every replication it
reports naive Kaplan-Meier, IPCW-KM and IPCW-HT with the exact G, and the expected fraction of
bearings replaced before min(T_i, H) and over the whole trajectory. The observed times and
failure indicators are checked against src.xjtu_policy.overlay.

Usage:
    python code/xjtu_known_weights.py --xjtu DATA/XJTU-SY --R 5000
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


from src.data_xjtu import calibrate_lambda0, health_threshold, load_all_hi  # noqa: E402
from src.xjtu_policy import overlay  # noqa: E402
from xjtu_support_diagnostics import rmst_from_cumhaz  # noqa: E402


def overlay_exact(trajs, beta, sigma, c, tau, rng):
    """Same random stream and policy as src.xjtu_policy.overlay, plus exact log G.

    Returns the observed data and, per unit, before[k] = -log G_i(k-) for
    k = 0..T_i, i.e. the cumulative policy hazard over eligible records with
    recorded time < k (record index j has time j + 1; eligible j = 0..T_i - 2).
    """
    noises = [rng.standard_normal(len(h)) for h in trajs]
    uniforms = [rng.random(len(h)) for h in trajs]
    observed = [np.asarray(h, float) * np.exp(sigma * z) for h, z in zip(trajs, noises)]
    lam0 = calibrate_lambda0(observed, beta, tau, c)
    tt, ev, before = [], [], []
    for hobs, u in zip(observed, uniforms):
        n = len(hobs)
        haz = lam0 * np.exp(np.clip(beta * (hobs - tau), -700, 700))
        hz = np.minimum(haz, 745.0)          # -log(1 - p) of the overlay's p
        p = -np.expm1(-hz)
        fired = np.flatnonzero(u[: max(n - 1, 0)] < p[: max(n - 1, 0)])
        L = int(fired[0] + 1) if len(fired) else n
        tt.append(L)
        ev.append(0 if len(fired) else 1)
        b = np.zeros(n + 1, float)
        if n >= 2:
            b[2:] = np.cumsum(hz[: n - 1])
        before.append(b)
    return np.asarray(tt, float), np.asarray(ev, int), before, lam0


def summarize(rep: pd.DataFrame, truth: float) -> pd.DataFrame:
    rows = []
    for arm, g in rep.groupby("arm", sort=False):
        e = g["signed_pct"].to_numpy(float)
        rows.append({
            "arm": arm, "n_draws": len(e),
            "mean_signed_error_pct": e.mean(),
            "mcse_signed_error_pct": e.std(ddof=1) / math.sqrt(len(e)),
            "mean_absolute_error_pct": np.abs(e).mean(),
            "p025_signed_error_pct": np.quantile(e, 0.025),
            "p975_signed_error_pct": np.quantile(e, 0.975),
            "truth_net_rmst": truth,
        })
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xjtu", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=HERE.parent / "results" / "xjtu_known_weights")
    ap.add_argument("--R", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20260715)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--sigma", type=float, default=0.5)
    ap.add_argument("--c", type=float, default=0.4)
    ap.add_argument("--tau-percentile", type=float, default=70.0)
    ap.add_argument("--horizon-quantile", type=float, default=0.5)
    ap.add_argument("--check-draws", type=int, default=-1,
                    help="number of draws checked against src.xjtu_policy.overlay (default: all)")
    a = ap.parse_args()
    out = a.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    trajs, names = load_all_hi(str(a.xjtu))
    H = float(np.quantile([len(h) for h in trajs], a.horizon_quantile))
    tau = float(health_threshold(trajs, a.tau_percentile, "unit"))
    T = np.array([len(h) for h in trajs], float)
    truth = float(np.mean(np.minimum(T, H)))
    print(f"loaded {len(trajs)} trajectories in {time.time() - t0:.0f} s; H={H:g}; tau={tau:g}; truth={truth:.4f}", flush=True)
    m_idx = np.ceil(np.minimum(T, H)).astype(int)     # replaced before min(T, H)  <=>  C < m
    T_idx = T.astype(int)
    n_check = a.R if a.check_draws < 0 else min(a.check_draws, a.R)

    rows, frac_rows = [], []
    t1 = time.time()
    for r in range(a.R):
        seed = a.seed + r
        tt, ev, before, lam0 = overlay_exact(trajs, a.beta, a.sigma, a.c, tau, np.random.default_rng(seed))
        if r < n_check:
            ref, lam_ref = overlay(trajs, a.beta, a.sigma, a.c, tau, np.random.default_rng(seed))
            if not (np.array_equal(ref.Ttil, tt) and np.array_equal(ref.event, ev) and lam_ref == lam0):
                raise RuntimeError(f"draw {r}: overlay_exact differs from src.xjtu_policy.overlay")
        ds = SimpleNamespace(Ttil=tt, event=ev)
        zero = [np.zeros(len(b), float) for b in before]
        naive, _, _ = rmst_from_cumhaz(ds, zero, H, None)
        pl, max_logw, max_inc = rmst_from_cumhaz(ds, before, H, None)
        # exp(-log G) overflows only if a unit fails although G(T-) < 1e-304,
        # an event of probability below that bound; it is then reported as inf.
        loss = sum((H - tt[i]) * (math.exp(before[i][int(tt[i])]) if before[i][int(tt[i])] < 700 else math.inf)
                   for i in range(len(tt)) if ev[i] == 1 and tt[i] < H)
        ht = H - loss / len(tt)
        for arm, est in (("naive", naive), ("known_probability_pl", pl), ("known_probability_ht", ht)):
            rows.append({"replicate": r, "seed": seed, "arm": arm, "estimate": est,
                         "signed_pct": 100.0 * (est - truth) / truth})
        g_m = np.array([math.exp(-before[i][m_idx[i]]) for i in range(len(tt))])
        g_T = np.array([math.exp(-before[i][T_idx[i]]) for i in range(len(tt))])
        frac_rows.append({
            "replicate": r, "lambda0": lam0,
            "expected_replaced_before_min_T_H": float(np.mean(1.0 - g_m)),
            "expected_replaced_whole_trajectory": float(np.mean(1.0 - g_T)),
            "realised_replaced_before_min_T_H": float(np.mean((ev == 0) & (tt < np.minimum(T, H)))),
            "max_event_log_weight_exact": max_logw, "max_hazard_increment_exact": max_inc,
            "min_terminal_G": float(g_T.min()),
        })
        if (r + 1) % 500 == 0:
            print(f"  {r + 1}/{a.R} draws, {time.time() - t1:.0f} s", flush=True)

    rep = pd.DataFrame(rows)
    frac = pd.DataFrame(frac_rows)
    summ = summarize(rep, truth)
    rep.to_csv(out / "replicates.csv", index=False)
    frac.to_csv(out / "replacement_and_weights.csv", index=False)
    summ.to_csv(out / "summary.csv", index=False)
    report = {
        "analysis": "XJTU known-weight IPCW-KM and IPCW-HT on the replications of Table S27",
        "R": a.R, "seed_first_draw": a.seed, "beta": a.beta, "sigma": a.sigma, "c": a.c,
        "tau": tau, "H": H, "truth_net_rmst": truth, "n_units": len(trajs),
        "draws_checked_against_overlay": n_check,
        "mean_expected_replaced_before_min_T_H": float(frac.expected_replaced_before_min_T_H.mean()),
        "mean_expected_replaced_whole_trajectory": float(frac.expected_replaced_whole_trajectory.mean()),
        "max_exact_event_log_weight": float(frac.max_event_log_weight_exact.max()),
        "table7_naive_mean_signed_pct_for_pairing_check": 4.314343,
        "runtime_s": round(time.time() - t0, 1),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(summ.round(3).to_string(index=False))
    print(f"expected fraction replaced before min(T,H): {report['mean_expected_replaced_before_min_T_H']:.3f}; "
          f"over whole trajectory: {report['mean_expected_replaced_whole_trajectory']:.3f}")
    print("pairing check: the naive relative bias is 4.314 when R = 5000 (Table S27)")
    print("XJTU KNOWN-PROBABILITY RUN COMPLETED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
