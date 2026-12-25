#!/usr/bin/env python3
"""MATR fixed ridge grid, weight truncation, and second-order bias approximation (Tables S11 and A8).

1. Cross-fitted IPCW-KM with ridge 0, 1, 2, 4, and 16.
2. Weight truncation at 10 and 20, and at exp(10), of the known and cross-fitted weights.
3. The second-order approximation of Section S3 to known-weight IPCW-KM bias, computed for each
   batch from the cohort and the exact policy probabilities.

Cohort, policy scaling, batch baselines, folds, and random numbers (seed 20261002) are those of
matr_primary_analysis.py, so the naive, known-weight, and ridge-16 rows reproduce Table S9.
The comparison is written to primary_reproduction_check.csv.

Usage:
    python code/matr_ridge_caps.py --root . --matr DATA/MATR --R 200
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

TABLE4 = {  # Table S9, Panel A (200 replications): relative bias, %
    "MATR-05-12": {"naive": 2.813, "oracle_pl": 0.030, "oracle_ht": -0.166, "crossfit_rho16": 1.074},
    "MATR-06-30": {"naive": 2.015, "oracle_pl": 1.185, "oracle_ht": 0.581, "crossfit_rho16": 1.643},
    "MATR-04-12": {"naive": 2.501, "oracle_pl": 0.478, "oracle_ht": -0.086, "crossfit_rho16": 1.868},
}


def step_area(knots: np.ndarray, values: np.ndarray, H: float) -> float:
    """Integral over [0, H] of a right-continuous step function equal to 1 before
    the first knot and to values[k] on [knots[k], knots[k+1])."""
    edges = np.concatenate([[0.0], knots, [float(H)]])
    vals = np.concatenate([[1.0], values])
    widths = np.clip(np.diff(edges), 0.0, None)
    return float(np.sum(vals * widths))


def bias_approximation(life: Sequence[float], oracle_full: Sequence[np.ndarray], H: float) -> dict[str, float]:
    """Second-order approximation to E_R[known-probability PL RMST] - mu_0N(H).

    ``oracle_full[i][u]`` is the exact cumulative censoring hazard before time u
    over the complete trajectory of unit i, so 1/G_i(u-) = exp(oracle_full[i][u]).
    """
    T = np.asarray(life, float)
    knots = np.unique(T[T <= H])
    if knots.size == 0:
        return {"truth_from_curve": float(H), "pred_bias": 0.0, "pred_bias_ratio_only": 0.0,
                "max_v": 0.0}
    n, K = len(T), len(knots)
    E = (T[:, None] == knots[None, :]).astype(float)
    Rk = (T[:, None] >= knots[None, :]).astype(float)
    a = E.sum(0); b = Rk.sum(0)
    h = a / b
    V = np.zeros((n, K))
    for k, u in enumerate(knots):
        ui = int(round(float(u)))
        for i in np.flatnonzero(T >= u):
            arr = oracle_full[i]
            V[i, k] = math.expm1(float(arr[min(ui, len(arr) - 1)]))
    cab = (V * E).sum(0); vb = (V * Rk).sum(0)
    delta = -cab / b**2 + a * vb / b**3
    M = V.T @ (E - h[None, :] * Rk)
    c = -(h[:, None] * M) / (b[:, None] * b[None, :])
    om = 1.0 - h
    ok = om > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, om, 1.0), 0.0)
    term1 = np.cumsum(delta * inv)
    term2 = np.cumsum(np.triu(c * inv[:, None] * inv[None, :], 1).sum(0))
    S = np.cumprod(om)
    truth_curve = step_area(knots, S, H)
    return {
        "truth_from_curve": truth_curve,
        "pred_bias": step_area(knots, S * (1.0 - term1 + term2), H) - truth_curve,
        "pred_bias_ratio_only": step_area(knots, S * (1.0 - term1), H) - truth_curve,
        "max_v": float(V.max()),
    }


def max_event_logweight(tt: np.ndarray, ev: np.ndarray, cumhaz: Sequence[np.ndarray]) -> float:
    best = -np.inf
    for u0 in np.unique(tt[ev == 1]):
        u = int(round(float(u0)))
        for i in np.flatnonzero(tt >= u0):
            best = max(best, float(cumhaz[i][min(u, len(cumhaz[i]) - 1)]))
    return float(best)


def run(core: Any, surv: Any, z: list[np.ndarray], life: np.ndarray, batches: np.ndarray,
        folds: np.ndarray, tau: float, lam: dict[str, float], batch_order: Sequence[str],
        R: int, seed: int, ridges: Sequence[float], caps: Sequence[float],
        cap_ridges: Sequence[float], policy_start: int, beta: float = 1.0,
        progress_every: int = 10) -> tuple[pd.DataFrame, pd.DataFrame]:
    idx = {b: np.flatnonzero(batches == b) for b in batch_order}
    horizon = {b: float(np.median(life[ii])) for b, ii in idx.items()}
    truth = {b: float(np.mean(np.minimum(life[ii], horizon[b]))) for b, ii in idx.items()}

    approx_rows = []
    for b, ii in idx.items():
        paths = [z[i] for i in ii]
        ones = [np.ones(max(len(p) - 1, 0)) for p in paths]
        _, ev_full, _, oracle_full = core.overlay_from_uniforms(paths, beta, tau, lam[b], ones,
                                                                policy_start=policy_start)
        if not np.all(ev_full == 1):
            raise RuntimeError("full-trajectory oracle overlay should not censor any unit")
        ap = bias_approximation(life[ii], oracle_full, horizon[b])
        approx_rows.append({"batch": b, "H": horizon[b], "truth_net_rmst": truth[b], **ap,
                            "pred_bias_pct": 100 * ap["pred_bias"] / truth[b],
                            "pred_bias_ratio_only_pct": 100 * ap["pred_bias_ratio_only"] / truth[b]})

    rng = np.random.default_rng(int(seed))
    rows: list[dict[str, Any]] = []
    t0 = time.time()
    for rep in range(int(R)):
        uniforms = [rng.random(max(len(p) - 1, 0)) for p in z]   # identical to the primary analysis
        for b, ii in idx.items():
            H = horizon[b]; mu = truth[b]
            tt, ev, obs, oracle = core.overlay_from_uniforms(
                [z[i] for i in ii], beta, tau, lam[b], [uniforms[i] for i in ii],
                policy_start=policy_start)
            base = {"replicate": rep, "batch": b, "H": H, "truth": mu,
                    "realised_replacement": float(np.mean(ev == 0)),
                    "n_failures": int(np.sum(ev == 1))}

            def add(arm: str, est: float, extra: dict[str, Any] | None = None) -> None:
                gap = 100.0 * (est - mu) / mu if np.isfinite(est) else np.nan
                rows.append({**base, "arm": arm, "estimate": est, "signed_pct": gap,
                             "abs_pct": abs(gap) if np.isfinite(gap) else np.nan, **(extra or {})})

            g, s, *_ = surv.km(tt, ev)
            add("naive", float(surv.rmrl_from_survival(g, s, 0.0, H)))
            add("oracle_ht", float(core.ht_ipcw_rmst(tt, ev, oracle, H)))
            mlw = max_event_logweight(tt, ev, oracle)
            for cap in [None, *caps]:
                g, s = core.weighted_product_limit(tt, ev, oracle, weight_cap=cap)
                add("oracle_pl" if cap is None else f"oracle_pl_cap{cap:g}",
                    float(surv.rmrl_from_survival(g, s, 0.0, H)), {"max_event_logw": mlw})
            for rho in ridges:
                try:
                    cum, fits = core.fit_crossfit_cumhaz([np.asarray(o) for o in obs], ev, folds[ii],
                                                         policy_start=policy_start, ridge_slope=float(rho))
                except Exception as exc:  # record, do not stop the run
                    add(f"crossfit_rho{rho:g}", np.nan, {"fit_error": f"{type(exc).__name__}: {exc}"})
                    continue
                info = {"mean_slope": float(np.mean([f.slope for f in fits])),
                        "n_fallback_fits": int(sum(str(getattr(f, "method", "newton")).startswith("fallback")
                                                   for f in fits)),
                        "max_event_logw": max_event_logweight(tt, ev, cum)}
                cap_list = [None, *caps] if any(abs(rho - r) < 1e-12 for r in cap_ridges) else [None]
                for cap in cap_list:
                    g, s = core.weighted_product_limit(tt, ev, cum, weight_cap=cap)
                    arm = f"crossfit_rho{rho:g}" if cap is None else f"crossfit_rho{rho:g}_cap{cap:g}"
                    add(arm, float(surv.rmrl_from_survival(g, s, 0.0, H)), info)
        if (rep + 1) % progress_every == 0 or rep + 1 == R:
            print(f"replicate {rep + 1}/{R}; elapsed {(time.time() - t0) / 60:.1f} min", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(approx_rows)


def summarize(rep: pd.DataFrame, approx: pd.DataFrame) -> pd.DataFrame:
    out = []
    naive = rep[rep.arm == "naive"].set_index(["replicate", "batch"])
    for (b, arm), g in rep.groupby(["batch", "arm"], sort=False):
        x = g.signed_pct.dropna()
        paired = g.set_index(["replicate", "batch"]).abs_pct - naive.abs_pct
        paired = paired.dropna()
        row = {"batch": b, "arm": arm, "n_valid": int(x.size), "n_failed": int(g.signed_pct.isna().sum()),
               "mean_signed_pct": x.mean(), "mcse_signed": x.std(ddof=1) / math.sqrt(max(x.size, 1)),
               "mean_abs_pct": g.abs_pct.dropna().mean(),
               "fit_minus_naive_abs_pct": paired.mean() if arm != "naive" else np.nan,
               "fit_minus_naive_abs_mcse": (paired.std(ddof=1) / math.sqrt(max(paired.size, 1))
                                            if arm != "naive" else np.nan)}
        if "mean_slope" in g:
            row["mean_fitted_slope"] = g["mean_slope"].mean()
        if "max_event_logw" in g:
            row["max_event_logw"] = g["max_event_logw"].max()
        out.append(row)
    return pd.DataFrame(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--matr", required=True, type=Path)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--R", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261002, help="primary-analysis overlay seed")
    ap.add_argument("--target-censor", type=float, default=0.40)
    ap.add_argument("--baseline-cycles", type=int, default=50)
    ap.add_argument("--smooth-window", type=int, default=5)
    ap.add_argument("--ridges", type=float, nargs="+", default=[0.0, 1.0, 2.0, 4.0, 16.0])
    ap.add_argument("--caps", type=float, nargs="*", default=[10.0, 20.0, math.exp(10.0)],
                    help="absolute weight caps; exp(10) reproduces the original log-weight cap of 10")
    ap.add_argument("--cap-ridges", type=float, nargs="*", default=[0.0, 16.0])
    ap.add_argument("--quick-check", action="store_true", help="2 replicates, to test the setup")
    a = ap.parse_args()

    root = a.root.resolve()
    out = (a.out_dir or root / "results" / "matr_ridge_caps").resolve()
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(root / "code" / "src"))
    import sensitivity_common as c  # noqa: E402

    data, _, _, core, surv = c.load_primary_data(root, a.matr.resolve(), a.baseline_cycles, a.smooth_window)
    z, scale, tau = core.standardize_policy_paths(data.ir_raw, policy_start=a.baseline_cycles)
    idx = {b: np.flatnonzero(data.batches == b) for b in c.PRIMARY_BATCHES}
    lam = {b: core.calibrate_lambda0([z[i] for i in ii], 1.0, tau, a.target_censor,
                                     policy_start=a.baseline_cycles) for b, ii in idx.items()}
    print("lambda0 by batch:", {b: f"{v:.4e}" for b, v in lam.items()}, flush=True)
    R = 2 if a.quick_check else int(a.R)

    rep, approx = run(core, surv, z, data.life, data.batches, data.folds, tau, lam, c.PRIMARY_BATCHES,
                      R, a.seed, a.ridges, a.caps, a.cap_ridges, a.baseline_cycles)
    summ = summarize(rep, approx)
    obs_pl = summ[summ.arm == "oracle_pl"].set_index("batch")
    approx["observed_oracle_pl_pct"] = approx.batch.map(obs_pl.mean_signed_pct)
    approx["observed_oracle_pl_mcse"] = approx.batch.map(obs_pl.mcse_signed)

    rep.to_csv(out / "replicates.csv", index=False)
    summ.to_csv(out / "summary.csv", index=False)
    approx.to_csv(out / "bias_approximation.csv", index=False)

    check = []
    for b, ref in TABLE4.items():
        for arm, v in ref.items():
            m = summ[(summ.batch == b) & (summ.arm == arm)]
            got = float(m.mean_signed_pct.iloc[0]) if len(m) else np.nan
            check.append({"batch": b, "arm": arm, "table4": v, "this_run": got, "abs_diff": abs(got - v)})
    check = pd.DataFrame(check)
    check.to_csv(out / "primary_reproduction_check.csv", index=False)
    report = {
        "R": R, "seed": a.seed, "ridges": a.ridges, "caps": a.caps, "cap_ridges": a.cap_ridges,
        "policy_scale": scale, "tau": tau, "lambda0": lam,
        "table4_reproduced_within_0.001": bool(R == 200 and (check.abs_diff < 1e-3).all()),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")

    pd.set_option("display.width", 200)
    print("\nTable S9 reproduction check (exact only when R=200 and seed=20261002):")
    print(check.to_string(index=False))
    print("\nBias approximation (percent of net RMST):")
    print(approx[["batch", "H", "pred_bias_pct", "pred_bias_ratio_only_pct",
                  "observed_oracle_pl_pct", "observed_oracle_pl_mcse", "max_v"]].to_string(index=False))
    print("\nSummary:")
    print(summ.to_string(index=False))
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
