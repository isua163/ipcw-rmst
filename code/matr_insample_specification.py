#!/usr/bin/env python3
"""In-sample fits (rho = 0) under covariate measurement error, covariate omission, and matched horizons.

* proxy     Table S32: noise, 10-cycle lag, 25-cycle measurement (200 paired replications)
* omission  Table S30 Panel A, Figure S4: IR, Tmax, IR + Tmax (200 paired replications)
* horizon   Table S10: June 2017 at matched relative horizons H/t_0.9 (500 paired replications)

All parts use seed 20261002 and are paired with matr_estimators.py and matr_horizon_covariates.py.

Usage:
    python code/matr_insample_specification.py
    python code/matr_insample_specification.py --part proxy
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import matr_estimators as mu  # noqa: E402
import matr_horizon_covariates as mrr  # noqa: E402
from src import covariate_model as cm  # noqa: E402
from src._survival import km, rmrl_from_survival  # noqa: E402
from src.matr_ipcw import (  # noqa: E402
    fit_same_sample_cumhaz,
    overlay_from_uniforms,
    standardize_policy_paths,
    weighted_product_limit,
)

BATCHES = mu.BATCHES
RUN_IN = mu.RUN_IN
BETA = mu.BETA
JUNE = mrr.JUNE
MAIN_SEED = 20261002


def _mcse(x: np.ndarray) -> float:
    arr = np.asarray(x, float)
    arr = arr[np.isfinite(arr)]
    return float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else np.nan


def _max_weight_at_fails(times, events, cum, H: float) -> float:
    mlw = mrr.max_logw(times, events, cum, H)
    return float(np.exp(min(mlw, 700.0)))


# ------------------------------------------------------------------ workers
def _worker_proxy(task):
    rep, b, times, events, alt_obs, oracle, H, tr, kind = task
    gk, sk = weighted_product_limit(times, events, oracle)
    vk = float(rmrl_from_survival(gk, sk, 0.0, H))
    cum, fit = fit_same_sample_cumhaz(alt_obs, events, policy_start=RUN_IN, ridge_slope=0.0)
    gi, si = weighted_product_limit(times, events, cum)
    vi = float(rmrl_from_survival(gi, si, 0.0, H))
    return dict(
        replicate=rep,
        batch=b,
        proxy=kind,
        known_pct=100.0 * (vk - tr) / tr,
        signed_pct=100.0 * (vi - tr) / tr,
        slope=float(fit.slope),
        success=bool(fit.success),
        max_weight=_max_weight_at_fails(times, events, cum, H),
    )


def _worker_omission(task):
    rep, b, times, events, paths_by_sig, oracle, H, tr = task
    gk, sk = weighted_product_limit(times, events, oracle)
    known_pct = 100.0 * (float(rmrl_from_survival(gk, sk, 0.0, H)) - tr) / tr
    all_idx = np.arange(len(times))
    rows = []
    for sig, paths in paths_by_sig.items():
        X, y = mrr.censor_rows(paths, times, events, all_idx)
        mask = np.ones(X.shape[1])
        mask[0] = 0.0
        fit = cm.fit_binary(X, y, link="cloglog", ridge=0.0, penalty_mask=mask)
        if not fit.success:
            raise RuntimeError(f"in-sample omission fit failed ({b}, {sig}, rep={rep}): {fit.message}")
        cum = [cm.censor_cumhaz_before(p, fit, RUN_IN) for p in paths]
        gi, si = weighted_product_limit(times, events, cum)
        vi = float(rmrl_from_survival(gi, si, 0.0, H))
        rows.append(
            dict(
                replicate=rep,
                batch=b,
                signal=sig,
                known_pct=known_pct,
                signed_pct=100.0 * (vi - tr) / tr,
                coef_first=float(fit.coef[1]),
                coef_second=float(fit.coef[2]) if len(fit.coef) > 2 else np.nan,
                success=bool(fit.success),
                max_weight=_max_weight_at_fails(times, events, cum, H),
            )
        )
    return rows


def _worker_horizon(task):
    rep, times, events, observed, oracle, hs = task
    Hs = [h["H"] for h in hs]
    g, s, _ = km(times, events)
    nv = mu.rmst_curve(g, s, Hs)
    kp = mu.weighted_rmst(times, events, oracle, Hs)
    cum, fit = fit_same_sample_cumhaz(observed, events, policy_start=RUN_IN, ridge_slope=0.0)
    ins = mu.weighted_rmst(times, events, cum, Hs)
    rows = []
    for h, vn, vk, vi in zip(hs, nv, kp, ins):
        tr = h["truth"]
        rows.append(
            dict(
                replicate=rep,
                matched_to=h["matched_to"],
                H_over_q90=h["H_over_q90"],
                H=h["H"],
                naive_pct=100.0 * (vn - tr) / tr,
                known_pct=100.0 * (vk - tr) / tr,
                insample_pct=100.0 * (vi - tr) / tr,
                model_diff_pp=100.0 * (vi - vk) / tr,
                slope=float(fit.slope),
                success=bool(fit.success),
            )
        )
    return rows


# ------------------------------------------------------------------ runners
def run_proxy_and_omission(D, tmax, out_dir: Path, R: int, seed: int, workers: int | None, do_proxy: bool, do_omission: bool):
    z, tau = D["z"], D["tau"]
    tm_z, _, _ = standardize_policy_paths(tmax, policy_start=RUN_IN)
    model_paths = {
        "IR": [x[:, None] for x in z],
        "Tmax": [x[:, None] for x in tm_z],
        "IR+Tmax": [np.column_stack([a, b]) for a, b in zip(z, tm_z)],
    }

    rng = np.random.default_rng(seed)
    proxy_tasks = []
    omission_tasks = []
    for rep in range(R):
        uniforms = [rng.random(max(len(p) - 1, 0)) for p in z]
        prng = np.random.default_rng([seed, rep, 7])  # identical to matr_estimators.py
        for b in BATCHES:
            ix = D["idx"][b]
            zb = [z[i] for i in ix]
            ub = [uniforms[i] for i in ix]
            times, events, observed, oracle = overlay_from_uniforms(
                zb, BETA, tau, D["lam"][b], ub, policy_start=RUN_IN
            )
            H = D["H"][b]
            tr = D["truth"][b][1.0]
            if do_proxy:
                for kind in mu.PROXIES:
                    alt_full = mu.proxy_paths(zb, kind, prng)
                    alt_obs = [a[:len(o)] for a, o in zip(alt_full, observed)]
                    proxy_tasks.append((rep, b, times, events, alt_obs, oracle, H, tr, kind))
            if do_omission:
                paths_by_sig = {
                    sig: [model_paths[sig][i][:len(o)] for i, o in zip(ix, observed)]
                    for sig in mrr.SIGNALS
                }
                omission_tasks.append((rep, b, times, events, paths_by_sig, oracle, H, tr))

    with ProcessPoolExecutor(max_workers=workers) as ex:
        if do_proxy:
            t0 = time.time()
            df_p = pd.DataFrame(list(ex.map(_worker_proxy, proxy_tasks, chunksize=15)))
            df_p.to_csv(out_dir / "measurement_error_insample_rho0_replicates.csv", index=False)
            print(f"\n=== Table S32: Measurement error (In-sample rho=0, {time.time() - t0:.1f}s) ===")
            print("All converged:", bool(df_p["success"].all()))
            sum_p = []
            for kind in mu.PROXIES:
                print(f"[{kind}]")
                for b in BATCHES:
                    g = df_p[(df_p.proxy == kind) & (df_p.batch == b)]
                    v = g["signed_pct"].to_numpy()
                    rec = dict(
                        proxy=kind, batch=b, rel_bias=v.mean(), mcse=_mcse(v),
                        mape=np.abs(v).mean(), mape_mcse=_mcse(np.abs(v)),
                        mean_slope=g["slope"].mean(), max_weight=g["max_weight"].max(),
                    )
                    sum_p.append(rec)
                    print(
                        f"  {b}: bias={rec['rel_bias']:+.3f} ({rec['mcse']:.3f}) | "
                        f"MAPE={rec['mape']:.3f} | slope={rec['mean_slope']:.3f} | maxW={rec['max_weight']:.1f}"
                    )
            pd.DataFrame(sum_p).to_csv(out_dir / "measurement_error_insample_rho0_summary.csv", index=False)

        if do_omission:
            t0 = time.time()
            nested = list(ex.map(_worker_omission, omission_tasks, chunksize=10))
            df_o = pd.DataFrame([r for sub in nested for r in sub])
            df_o.to_csv(out_dir / "covariate_omission_insample_rho0_replicates.csv", index=False)
            print(f"\n=== Table S30: Covariate omission (In-sample rho=0, {time.time() - t0:.1f}s) ===")
            print("All converged:", bool(df_o["success"].all()))
            sum_o = []
            for sig in mrr.SIGNALS:
                print(f"[{sig}]")
                for b in BATCHES:
                    g = df_o[(df_o.signal == sig) & (df_o.batch == b)]
                    v = g["signed_pct"].to_numpy()
                    d_k = v - g["known_pct"].to_numpy()
                    rec = dict(
                        signal=sig, batch=b, rel_bias=v.mean(), mcse=_mcse(v),
                        mape=np.abs(v).mean(), minus_known_pp=d_k.mean(),
                        minus_known_mcse=_mcse(d_k), max_weight=g["max_weight"].max(),
                    )
                    sum_o.append(rec)
                    print(
                        f"  {b}: bias={rec['rel_bias']:+.3f} ({rec['mcse']:.3f}) | "
                        f"MAPE={rec['mape']:.3f} | est-known={rec['minus_known_pp']:+.3f} ({rec['minus_known_mcse']:.3f}) | "
                        f"maxW={rec['max_weight']:.1f}"
                    )
            pd.DataFrame(sum_o).to_csv(out_dir / "covariate_omission_insample_rho0_summary.csv", index=False)


def run_horizon(D, out_dir: Path, R_horizon: int, seed: int, workers: int | None):
    hs = mrr.matched_horizons(D)
    z, tau = D["z"], D["tau"]
    ix = D["idx"][JUNE]
    rng = np.random.default_rng(seed)
    tasks = []
    for rep in range(R_horizon):
        uniforms = [rng.random(max(len(p) - 1, 0)) for p in z]
        times, events, observed, oracle = overlay_from_uniforms(
            [z[i] for i in ix], BETA, tau, D["lam"][JUNE], [uniforms[i] for i in ix], policy_start=RUN_IN
        )
        tasks.append((rep, times, events, observed, oracle, hs))

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        nested = list(ex.map(_worker_horizon, tasks, chunksize=15))
    df_h = pd.DataFrame([r for sub in nested for r in sub])
    df_h.to_csv(out_dir / "june_horizon_insample_rho0_replicates.csv", index=False)

    print(f"\n=== Table S10: June matched horizons (In-sample rho=0, R={R_horizon}, {time.time() - t0:.1f}s) ===")
    print("All converged:", bool(df_h["success"].all()))
    sum_h = []
    for h in hs:
        g = df_h[df_h.matched_to == h["matched_to"]]
        v_in = g["insample_pct"].to_numpy()
        v_dk = g["model_diff_pp"].to_numpy()
        v_nv = g["naive_pct"].to_numpy()
        v_kn = g["known_pct"].to_numpy()
        rec = dict(
            matched_to=h["matched_to"], H_over_q90=h["H_over_q90"], H=h["H"],
            naive_bias=v_nv.mean(), known_bias=v_kn.mean(),
            insample_bias=v_in.mean(), insample_mcse=_mcse(v_in),
            insample_mape=np.abs(v_in).mean(),
            model_bias_pp=v_dk.mean(), model_mcse=_mcse(v_dk),
        )
        sum_h.append(rec)
        print(
            f"  matched={rec['matched_to']} (H={rec['H']:.1f}): "
            f"naive={rec['naive_bias']:.3f} | known={rec['known_bias']:.3f} | "
            f"in-sample={rec['insample_bias']:.3f} ({rec['insample_mcse']:.3f}) | "
            f"est-known={rec['model_bias_pp']:+.3f} ({rec['model_mcse']:.3f}) | MAPE={rec['insample_mape']:.3f}"
        )
    pd.DataFrame(sum_h).to_csv(out_dir / "june_horizon_insample_rho0_summary.csv", index=False)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--npz", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--part", choices=("proxy", "omission", "horizon", "all"), default="all")
    ap.add_argument("--R", type=int, default=200)
    ap.add_argument("--R-horizon", type=int, default=500)
    ap.add_argument("--seed", type=int, default=MAIN_SEED)
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()

    root = a.root.resolve()
    npz_path = (a.npz or root / "results" / "derived_trajectories.npz").resolve()
    out_dir = (a.out or root / "results" / "matr_insample_specification").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    D = mu.load_design(npz_path, root)
    if a.part in ("proxy", "omission", "all"):
        npz = np.load(npz_path, allow_pickle=True)
        tmax = [np.asarray(x, float) for x in npz["matr_tmax_signal"]]
        run_proxy_and_omission(
            D, tmax, out_dir, a.R, a.seed, a.workers,
            do_proxy=a.part in ("proxy", "all"),
            do_omission=a.part in ("omission", "all"),
        )
    if a.part in ("horizon", "all"):
        run_horizon(D, out_dir, a.R_horizon, a.seed, a.workers)
    print(f"\nSaved summaries to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
