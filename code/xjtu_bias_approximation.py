#!/usr/bin/env python3
"""Second-order approximation to known-weight IPCW-KM bias for XJTU-SY (Section S8.4, Table S25).

Evaluates the approximation of Section S3 on the 5,000 replications of Table S23
(seed 20260715 + r) and compares it with the observed known-weight error.

The XJTU-SY policy acts on the noisy signal h * exp(sigma * xi), and the noise and the calibrated
baseline are redrawn in every replication, so the exact G_i(u-) changes between replications.
For replication r the script computes

* pred_r: the second-order approximation (and its ratio term alone) to the mean of the
  known-weight RMST error given the noise of replication r;
* obs_r: the observed known-weight error of the same replication.

The mean of obs_r - pred_r, with its MCSE, measures the error of the approximation. Replications
in which some 1/G_i exceeds double precision are reported as non-finite.

Usage:
    python code/xjtu_bias_approximation.py --xjtu DATA/XJTU-SY
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Sequence

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


import xjtu_known_weights as K  # noqa: E402
from src.data_xjtu import health_threshold, load_all_hi  # noqa: E402
from src.xjtu_policy import overlay  # noqa: E402
from xjtu_support_diagnostics import rmst_from_cumhaz  # noqa: E402


def step_area(knots: np.ndarray, values: np.ndarray, H: float) -> float:
    """Integral over [0, H] of a right-continuous step function equal to 1 before
    the first knot and to values[k] on [knots[k], knots[k+1])."""
    edges = np.concatenate([[0.0], knots, [float(H)]])
    vals = np.concatenate([[1.0], values])
    widths = np.clip(np.diff(edges), 0.0, None)
    return float(np.sum(vals * widths))


def bias_approximation(life: Sequence[float], cumhaz_before: Sequence[np.ndarray], H: float) -> dict:
    """Second-order approximation to E_R[known-probability PL RMST] - mu_0N(H).

    ``cumhaz_before[i][u]`` is the exact cumulative censoring hazard before time u,
    so 1/G_i(u-) = exp(cumhaz_before[i][u]). Same algebra as matr_ridge_caps.py.
    """
    T = np.asarray(life, float)
    knots = np.unique(T[T <= H])
    if knots.size == 0:
        return {"truth_from_curve": float(H), "pred_bias": 0.0, "pred_bias_ratio_only": 0.0,
                "max_v": 0.0, "max_log_inverse_G": 0.0}
    n, K_ = len(T), len(knots)
    E = (T[:, None] == knots[None, :]).astype(float)
    Rk = (T[:, None] >= knots[None, :]).astype(float)
    a = E.sum(0)
    b = Rk.sum(0)
    h = a / b
    logw = np.zeros((n, K_))
    for k, u in enumerate(knots):
        ui = int(round(float(u)))
        for i in np.flatnonzero(T >= u):
            arr = cumhaz_before[i]
            logw[i, k] = float(arr[min(ui, len(arr) - 1)])
    with np.errstate(over="ignore", invalid="ignore"):
        V = np.expm1(logw) * Rk                 # v_i(u) = 1/G_i(u-) - 1 on the risk set
        cab = (V * E).sum(0)
        vb = (V * Rk).sum(0)
        delta = -cab / b**2 + a * vb / b**3
        Mm = V.T @ (E - h[None, :] * Rk)
        c = -(h[:, None] * Mm) / (b[:, None] * b[None, :])
        om = 1.0 - h
        ok = om > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, om, 1.0), 0.0)
        term1 = np.cumsum(delta * inv)
        term2 = np.cumsum(np.triu(c * inv[:, None] * inv[None, :], 1).sum(0))
        S = np.cumprod(om)
        truth_curve = step_area(knots, S, H)
        pred = step_area(knots, S * (1.0 - term1 + term2), H) - truth_curve
        pred_ratio = step_area(knots, S * (1.0 - term1), H) - truth_curve
    return {
        "truth_from_curve": truth_curve,
        "pred_bias": float(pred),
        "pred_bias_ratio_only": float(pred_ratio),
        "max_v": float(np.max(V)),
        "max_log_inverse_G": float(np.max(logw * Rk)),
    }


def mean_mcse(x: np.ndarray) -> tuple[float, float, int]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return (float(x.mean()) if x.size else math.nan), math.nan, int(x.size)
    return float(x.mean()), float(x.std(ddof=1) / math.sqrt(x.size)), int(x.size)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xjtu", type=Path, required=True, help="XJTU-SY data directory")
    ap.add_argument("--out-dir", type=Path,
                    default=HERE.parent / "results" / "xjtu_bias_approximation")
    ap.add_argument("--R", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20260715)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--sigma", type=float, default=0.5)
    ap.add_argument("--c", type=float, default=0.4)
    ap.add_argument("--tau-percentile", type=float, default=70.0)
    ap.add_argument("--horizon-quantile", type=float, default=0.5)
    ap.add_argument("--check-draws", type=int, default=200,
                    help="draws checked against src.xjtu_policy.overlay (-1: all)")
    a = ap.parse_args()
    out = a.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    trajs, names = load_all_hi(str(a.xjtu))
    T = np.array([len(h) for h in trajs], float)
    H = float(np.quantile(T, a.horizon_quantile))
    tau = float(health_threshold(trajs, a.tau_percentile, "unit"))
    truth = float(np.mean(np.minimum(T, H)))
    print(f"loaded {len(trajs)} trajectories in {time.time() - t0:.0f} s; "
          f"H={H:g}; tau={tau:g}; truth={truth:.4f}", flush=True)
    n_check = a.R if a.check_draws < 0 else min(a.check_draws, a.R)

    rows = []
    t1 = time.time()
    for r in range(a.R):
        seed = a.seed + r
        tt, ev, before, lam0 = K.overlay_exact(trajs, a.beta, a.sigma, a.c, tau, np.random.default_rng(seed))
        if r < n_check:
            ref, lam_ref = overlay(trajs, a.beta, a.sigma, a.c, tau, np.random.default_rng(seed))
            if not (np.array_equal(ref.Ttil, tt) and np.array_equal(ref.event, ev) and lam_ref == lam0):
                raise RuntimeError(f"draw {r}: overlay_exact differs from src.xjtu_policy.overlay")
        ds = SimpleNamespace(Ttil=tt, event=ev)
        pl, _, _ = rmst_from_cumhaz(ds, before, H, None)
        ap_ = bias_approximation(T, before, H)
        if abs(ap_["truth_from_curve"] - truth) > 1e-8:
            raise RuntimeError(f"draw {r}: truth from the survival curve {ap_['truth_from_curve']} != {truth}")
        rows.append({
            "replicate": r, "seed": seed, "lambda0": lam0,
            "observed_known_pl_pct": 100.0 * (pl - truth) / truth,
            "pred_second_order_pct": 100.0 * ap_["pred_bias"] / truth,
            "pred_ratio_only_pct": 100.0 * ap_["pred_bias_ratio_only"] / truth,
            "max_inverse_G_minus_1": ap_["max_v"],
            "max_log_inverse_G": ap_["max_log_inverse_G"],
        })
        if (r + 1) % 500 == 0:
            print(f"  {r + 1}/{a.R} draws, {time.time() - t1:.0f} s", flush=True)

    rep = pd.DataFrame(rows)
    rep["obs_minus_pred_pct"] = rep.observed_known_pl_pct - rep.pred_second_order_pct
    finite = np.isfinite(rep.pred_second_order_pct)

    obs_m, obs_se, _ = mean_mcse(rep.observed_known_pl_pct)
    pred_m, pred_se, n_fin = mean_mcse(rep.pred_second_order_pct)
    ratio_m, ratio_se, _ = mean_mcse(rep.pred_ratio_only_pct)
    diff_m, diff_se, _ = mean_mcse(rep.obs_minus_pred_pct)
    obs_fin_m, obs_fin_se, _ = mean_mcse(rep.observed_known_pl_pct[finite])

    # Where does the approximation hold? Bin draws by the largest exact weight 1/G
    # among complete-cohort units at risk at event times up to H.
    w = 1.0 + rep.max_inverse_G_minus_1
    bins = [0, 10, 100, 1000, np.inf]
    labels = ["<=10", "10-100", "100-1000", ">1000"]
    rep["largest_weight_bin"] = pd.cut(w, bins=bins, labels=labels, right=True)
    by_bin = []
    for lab, g in rep.groupby("largest_weight_bin", observed=False):
        om, ose, nn = mean_mcse(g.observed_known_pl_pct)
        pm, pse, _ = mean_mcse(g.pred_second_order_pct)
        dm, dse, _ = mean_mcse(g.obs_minus_pred_pct)
        by_bin.append({"largest_weight_bin": lab, "n_draws": len(g),
                       "observed_known_pl_pct": om, "observed_mcse": ose,
                       "pred_second_order_pct": pm, "pred_mcse": pse,
                       "obs_minus_pred_pct": dm, "obs_minus_pred_mcse": dse})
    by_bin = pd.DataFrame(by_bin)

    moderate = finite & (w <= 100.0)
    mod_obs, mod_obs_se, n_mod = mean_mcse(rep.observed_known_pl_pct[moderate])
    mod_pred, mod_pred_se, _ = mean_mcse(rep.pred_second_order_pct[moderate])
    mod_diff, mod_diff_se, _ = mean_mcse(rep.obs_minus_pred_pct[moderate])

    summary = pd.DataFrame([{
        "R": a.R, "H": H, "truth_net_rmst": truth,
        "observed_known_pl_pct": obs_m, "observed_known_pl_mcse": obs_se,
        "pred_second_order_pct": pred_m, "pred_second_order_mcse": pred_se,
        "pred_ratio_only_pct": ratio_m, "pred_ratio_only_mcse": ratio_se,
        "obs_minus_pred_pct": diff_m, "obs_minus_pred_mcse": diff_se,
        "n_draws_finite_prediction": n_fin,
        "observed_known_pl_pct_on_finite_draws": obs_fin_m,
        "median_pred_second_order_pct": float(rep.pred_second_order_pct[finite].median()),
        "median_largest_weight": float(w[finite].median()),
        "p95_largest_weight": float(w[finite].quantile(0.95)),
        "max_largest_weight": float(w.max()),
        "n_draws_largest_weight_le_100": n_mod,
        "observed_known_pl_pct_weight_le_100": mod_obs, "observed_mcse_weight_le_100": mod_obs_se,
        "pred_second_order_pct_weight_le_100": mod_pred, "pred_mcse_weight_le_100": mod_pred_se,
        "obs_minus_pred_pct_weight_le_100": mod_diff, "obs_minus_pred_mcse_weight_le_100": mod_diff_se,
    }])

    rep.to_csv(out / "replicates.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    by_bin.to_csv(out / "by_largest_weight.csv", index=False)
    report = {
        "analysis": "XJTU second-order approximation to known-weight IPCW-KM bias (Table S25)",
        "R": a.R, "seed_first_draw": a.seed, "beta": a.beta, "sigma": a.sigma, "c": a.c,
        "tau": tau, "H": H, "truth_net_rmst": truth, "n_units": len(trajs),
        "draws_checked_against_overlay": n_check,
        "table_S27_known_pl_mean_signed_pct_for_pairing_check": 2.938,
        "runtime_s": round(time.time() - t0, 1),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    pd.set_option("display.width", 160)
    f = lambda x: f"{x:.4g}"
    print()
    print("All draws (a few draws with very large 1/G can dominate the means; see the bins):")
    print(f"  observed known-probability PL error : {f(obs_m)}%  (MCSE {f(obs_se)})   [Table S23: 2.938% when R = 5000]")
    print(f"  second-order approximation          : mean {f(pred_m)}% (MCSE {f(pred_se)}), "
          f"median {f(summary.median_pred_second_order_pct[0])}%; {n_fin}/{a.R} draws finite")
    print(f"  ratio term only                     : mean {f(ratio_m)}% (MCSE {f(ratio_se)})")
    print(f"  paired observed - approximation     : {f(diff_m)} pp (MCSE {f(diff_se)})")
    print(f"Largest exact 1/G among complete-cohort units at risk at event times <= H: "
          f"median {f(summary.median_largest_weight[0])}, 95th pct {f(summary.p95_largest_weight[0])}, "
          f"max {f(summary.max_largest_weight[0])}")
    print(f"Draws with largest weight <= 100 ({n_mod}/{a.R}):")
    print(f"  observed {f(mod_obs)}% (MCSE {f(mod_obs_se)}), approximation {f(mod_pred)}% (MCSE {f(mod_pred_se)}), "
          f"paired difference {f(mod_diff)} pp (MCSE {f(mod_diff_se)})")
    print()
    print("By largest exact weight in the draw:")
    with pd.option_context("display.float_format", lambda x: f"{x:.4g}"):
        print(by_bin.to_string(index=False))
    print(f"\nResults written to {out}")
    print("XJTU BIAS-APPROXIMATION RUN COMPLETED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
