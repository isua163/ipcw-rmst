#!/usr/bin/env python3
"""Simulation Study 1, multi-replication run (Sections S3 and S4.3; Tables S4, S28, S41, and S42; Figure 4B-C).

An implementation of the Table 2 design that is independent of simulation_benchmark.py:

* Table S4: known-weight IPCW-KM bias against the second-order approximation of Section S3
  (300 samples x 20 censoring replications per scenario);
* Table S41: cross-fitted IPCW-KM for ridge 0-64, with naive, known-weight, and in-sample IPCW-KM;
* Table S42: weight truncation at 5, 10, 20, the 99th percentile, and exp(10);
* Table S28 and Figure 4B-C: bias and observed weight diagnostics under stronger selection and
  smaller samples (300 runs per setting; seeds 20261219-20261223).

Usage (about 2 min):
    python code/simulation_supplement.py
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

HMAX = 120
H = 90
T_GRID = np.arange(1, HMAX + 1)
US = np.arange(1, H + 1)


def gen(n, rng):
    z = rng.normal(size=n)
    lt = math.log(60.0) - 0.24 * z + 0.34 * rng.normal(size=n)
    T = np.clip(np.rint(np.exp(lt)), 12, 120).astype(int)
    u = T_GRID[None, :] / T[:, None]
    h = 0.55 * z[:, None] + 0.65 * u + 1.25 * u**3
    h[T_GRID[None, :] > T[:, None]] = np.nan
    return T, h


def calibrate(beta, target, seed=991777, n=10000):
    rng = np.random.default_rng(seed)
    T, h = gen(n, rng)
    tau = float(np.nanpercentile(h, 70))
    elig = T_GRID[None, :] < T[:, None]
    S = np.where(elig, np.exp(np.clip(beta * (np.nan_to_num(h) - tau), -30, 30)), 0).sum(1)
    lo, hi = 1e-14, 1e4
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if np.mean(-np.expm1(-mid * S)) < target:
            lo = mid
        else:
            hi = mid
    return tau, math.sqrt(lo * hi)


def policy(T, h, beta, tau, lam0, rng):
    elig = T_GRID[None, :] < T[:, None]
    haz = np.where(elig, lam0 * np.exp(np.clip(beta * (np.nan_to_num(h) - tau), -30, 30)), 0.0)
    fire = rng.random(haz.shape) < -np.expm1(-haz)
    C = np.where(fire.any(1), fire.argmax(1) + 1, 10**6)
    Tt = np.minimum(T, C)
    D = (T <= C).astype(int)
    Lam = np.concatenate([np.zeros((len(T), 1)), np.cumsum(haz, 1)[:, :-1]], 1)
    return Tt, D, Lam, C


def wkm(Tt, D, logw=None, cap_log=None):
    Y = Tt[:, None] >= US[None, :]
    d = (Tt[:, None] == US[None, :]) & (D[:, None] == 1)
    if logw is None:
        W = Y.astype(float)
    else:
        lw = logw[:, :H]
        if cap_log is not None:
            lw = np.minimum(lw, cap_log)
        lw = np.where(Y, lw, -np.inf)
        m = lw.max(0)
        m = np.where(np.isfinite(m), m, 0.0)
        W = np.exp(lw - m)
    num = (W * d).sum(0)
    den = (W * Y).sum(0)
    hz = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
    return 1.0 + np.cumprod(1 - hz)[:H - 1].sum()


def p99_caplog(Tt, logw):
    Y = Tt[:, None] >= US[None, :]
    return float(np.percentile(logw[:, :H][Y], 99))


def ht(T, D, Lam):
    """Horvitz--Thompson RMST with the true censoring survival exp(-Lam).

    Only units that fail before H contribute, and the weighted loss is accumulated on
    the log scale. The former vectorized form multiplied exp(Lam) by D = 0 or by
    max(H - T, 0) = 0 for every unit, so a unit with Lam > ~709 gave 0 * inf = NaN and
    pandas silently dropped that cohort from the summary means. A loss that exceeds the
    floating-point range is returned as -inf instead of being hidden.
    """
    T = np.asarray(T, int)
    D = np.asarray(D, int)
    use = np.flatnonzero((D == 1) & (T < H))
    if use.size == 0:
        return float(H)
    log_terms = Lam[use, T[use] - 1] + np.log(H - T[use])
    m = float(log_terms.max())
    log_mean = m + np.log(np.exp(log_terms - m).sum()) - np.log(len(T))
    with np.errstate(over="ignore"):
        return float(H - np.exp(log_mean))


def predict_bias(T, Lam):
    """Second-order conditional bias of the known-weight IPCW-KM RMST (Section S3)."""
    R = T[:, None] >= US[None, :]
    E = T[:, None] == US[None, :]
    a = E.sum(0).astype(float)
    b = R.sum(0).astype(float)
    bb = np.maximum(b, 1.0)
    h = np.where(b > 0, a / bb, 0.0)
    with np.errstate(over="ignore", invalid="ignore"):
        v = np.where(R, np.expm1(Lam[:, :H]), 0.0)
        cab = (v * E).sum(0)
        vb = (v * R).sum(0)
        delta = np.where(b > 0, -cab / bb**2 + a * vb / bb**3, 0.0)
        M = v.T @ (E - h[None, :] * R)
        c = -(h[:, None] * M) / (bb[:, None] * bb[None, :])
        om = 1 - h
        ok = om > 1e-12
        inv = np.where(ok, 1 / np.where(ok, om, 1.0), 0.0)
        term1 = np.cumsum(delta * inv)
        term2 = np.cumsum(np.triu(c * inv[:, None] * inv[None, :], 1).sum(0))
        S = np.cumprod(om)
        return (S * (-term1 + term2))[:H - 1].sum(), (S * (-term1))[:H - 1].sum()


def person_period(h, T, C, idx):
    xs, ys = [], []
    for i in idx:
        if C[i] < T[i]:
            r = C[i]
            y = np.zeros(r)
            y[-1] = 1
        else:
            r = T[i] - 1
            y = np.zeros(r)
        xs.append(h[i, :r])
        ys.append(y)
    return np.concatenate(xs), np.concatenate(ys)


def fit_cloglog(x, y, rho=0.0, max_iter=100, tol=1e-9):
    """Ridge-penalized discrete-time cloglog fit by damped Newton iteration."""
    p0 = np.clip(y.mean(), 1e-6, 1 - 1e-6)
    coef = np.array([math.log(-math.log1p(-p0)), 0.0])

    def obj(cf):
        mu = np.exp(np.clip(cf[0] + cf[1] * x, -30, 30))
        return -np.where(y == 1, np.log(-np.expm1(-mu)), -mu).sum() + 0.5 * rho * cf[1] ** 2

    f = obj(coef)
    for _ in range(max_iter):
        mu = np.exp(np.clip(coef[0] + coef[1] * x, -30, 30))
        em1 = np.expm1(mu)
        s1 = np.where(y == 1, mu / em1, -mu)                                     # d loglik / d eta
        s2 = np.where(y == 1, mu * (em1 - mu * np.exp(mu)) / em1**2, -mu)         # d2 loglik / d eta2
        g = -np.array([s1.sum(), (s1 * x).sum()])
        g[1] += rho * coef[1]
        Hs = -np.array([[s2.sum(), (s2 * x).sum()], [(s2 * x).sum(), (s2 * x * x).sum()]])
        Hs[1, 1] += rho
        try:
            step = np.linalg.solve(Hs, g)
        except np.linalg.LinAlgError:
            step = g
        t = 1.0
        while t > 1e-10:
            new = coef - t * step
            fn = obj(new)
            if fn <= f:
                break
            t *= 0.5
        done = abs(f - fn) < tol * (1 + abs(f)) and np.max(np.abs(t * step)) < 1e-8
        coef, f = new, fn
        if done:
            break
    return coef


def lam_hat(h, coef, idx):
    hz = np.exp(np.clip(coef[0] + coef[1] * np.nan_to_num(h[idx]), -30, 30))
    hz[np.isnan(h[idx])] = 0.0
    return np.concatenate([np.zeros((len(idx), 1)), np.cumsum(hz, 1)[:, :-1]], 1)


def mcse(x):
    return x.std(ddof=1) / math.sqrt(len(x))


def event_time_diagnostics(Tt, D, logw):
    """Per-run min n_u, 10th-pct relative ESS, and max weight over observed failure times <= H."""
    ev_times = np.unique(Tt[(D == 1) & (Tt <= H)])
    if ev_times.size == 0:
        return np.nan, np.nan, np.nan
    n_risks, rel_ess, max_ws = [], [], []
    for u in ev_times:
        idx = np.flatnonzero(Tt >= u)
        n_risks.append(len(idx))
        lw = logw[idx, u - 1]
        m = float(lw.max())
        w_rel = np.exp(lw - m)
        ess = float((w_rel.sum() ** 2) / (w_rel ** 2).sum())
        rel_ess.append(ess / len(idx))
        max_ws.append(float(np.exp(min(m, 700.0))))
    return float(np.min(n_risks)), float(np.percentile(rel_ess, 10)), float(np.max(max_ws))


def bias_approximation_table(R_coh=300, M_draw=20):
    scen = {"N100_40pct_b1": (100, 1.0, 0.40), "N15_40pct_b1": (15, 1.0, 0.40),
            "N100_80pct_b1": (100, 1.0, 0.80), "N100_40pct_b3": (100, 3.0, 0.40),
            "N50_80pct_b3": (50, 3.0, 0.80), "N25_80pct_b3": (25, 3.0, 0.80)}
    rows = []
    for k, (name, (N, beta, tgt)) in enumerate(scen.items()):
        tau, lam0 = calibrate(beta, tgt)
        rng = np.random.default_rng(20261217 + k)
        for r in range(R_coh):
            T, h = gen(N, rng)
            mu = float(np.mean(np.minimum(T, H)))
            pf, pr = predict_bias(T, policy(T, h, beta, tau, lam0, rng)[2])
            nv, pl, hz, rep = [], [], [], []
            for _ in range(M_draw):
                Tt, D, Lam, _C = policy(T, h, beta, tau, lam0, rng)
                nv.append(wkm(Tt, D)); pl.append(wkm(Tt, D, Lam)); hz.append(ht(T, D, Lam)); rep.append(1 - D.mean())
            rows.append(dict(scenario=name, N=N, beta=beta, target=tgt,
                             naive_pct=100 * (np.mean(nv) - mu) / mu, knownPL_pct=100 * (np.mean(pl) - mu) / mu,
                             HT_pct=100 * (np.mean(hz) - mu) / mu, pred_full_pct=100 * pf / mu,
                             pred_ratio_pct=100 * pr / mu, replaced=np.mean(rep)))
    coh = pd.DataFrame(rows)
    out = []
    for name, g in coh.groupby("scenario", sort=False):
        out.append(dict(scenario=name, N=g.N.iat[0], beta=g.beta.iat[0], target_replacement=g.target.iat[0],
                        realised_replacement=round(g.replaced.mean(), 3),
                        naive=round(g.naive_pct.mean(), 2), naive_mcse=round(mcse(g.naive_pct), 2),
                        knownPL=round(g.knownPL_pct.mean(), 2), knownPL_mcse=round(mcse(g.knownPL_pct), 2),
                        HT=round(g.HT_pct.mean(), 2), HT_mcse=round(mcse(g.HT_pct), 2),
                        predicted_2nd_order=round(g.pred_full_pct.mean(), 2),
                        predicted_ratio_term_only=round(g.pred_ratio_pct.mean(), 2),
                        corr_pred_vs_cohort_knownPL=round(np.corrcoef(g.pred_full_pct, g.knownPL_pct)[0, 1], 2)))
    return pd.DataFrame(out)


def ridge_truncation_table(R=300):
    rhos = [0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 64.0]
    caps = [("none", None), ("w<=5", math.log(5)), ("w<=10", math.log(10)), ("w<=20", math.log(20)),
            ("p99", "p99"), ("logw<=10 (paper)", 10.0)]
    scen = {"N100_40pct_b1": (100, 1.0, 0.40), "N100_80pct_b1": (100, 1.0, 0.80)}
    rows = []
    for k, (name, (N, beta, tgt)) in enumerate(scen.items()):
        tau, lam0 = calibrate(beta, tgt)
        rng = np.random.default_rng(777 + k)
        for r in range(R):
            T, h = gen(N, rng)
            mu = float(np.mean(np.minimum(T, H)))
            Tt, D, Lam, C = policy(T, h, beta, tau, lam0, rng)
            rec = dict(scenario=name, rep=r + 1, mu0N=mu, naive=wkm(Tt, D), known=wkm(Tt, D, Lam))
            folds = rng.permutation(N) % 5
            for rho in rhos:
                Lh = np.zeros_like(Lam)
                slopes = []
                for f in range(5):
                    tr = np.flatnonzero(folds != f)
                    te = np.flatnonzero(folds == f)
                    cf = fit_cloglog(*person_period(h, T, C, tr), rho=rho)
                    slopes.append(cf[1])
                    Lh[te] = lam_hat(h, cf, te)
                rec[f"cf_rho{rho:g}"] = wkm(Tt, D, Lh)
                rec[f"slope_rho{rho:g}"] = np.mean(slopes)
                if rho == 0.0:
                    Lh0 = Lh
            cf_in = fit_cloglog(*person_period(h, T, C, range(N)), rho=0.0)
            rec["insample_rho0"] = wkm(Tt, D, lam_hat(h, cf_in, np.arange(N)))
            for lab, cap in caps:
                for wname, LL in (("known", Lam), ("cf0", Lh0)):
                    cl = p99_caplog(Tt, LL) if cap == "p99" else cap
                    rec[f"{wname}_cap_{lab}"] = wkm(Tt, D, LL, cap_log=cl)
            rows.append(rec)
    rep = pd.DataFrame(rows)
    est = [c for c in rep.columns if c not in ("scenario", "rep", "mu0N") and not c.startswith("slope")]
    out = []
    for name, g in rep.groupby("scenario", sort=False):
        for c in est:
            e = 100 * (g[c] - g.mu0N) / g.mu0N
            out.append(dict(scenario=name, estimator=c, mean_signed_pct=round(e.mean(), 2), mcse=round(mcse(e), 2),
                            mean_abs_pct=round(e.abs().mean(), 2), sd_pct=round(e.std(ddof=1), 2)))
        for rho in rhos:
            out.append(dict(scenario=name, estimator=f"mean_fitted_slope_rho{rho:g}",
                            mean_signed_pct=round(g[f"slope_rho{rho:g}"].mean(), 3)))
    return pd.DataFrame(out)


def corner_diagnostics_table(R=300):
    """Table S28 and Figure 4B-C: high-selection stress test with in-sample rho=0, CF rho=0, CF rho=16."""
    settings = [
        ("reference_N100_40_b1", 100, 1.0, 0.40, 20261219),
        ("N100_80_b1",           100, 1.0, 0.80, 20261220),
        ("N100_40_b3",           100, 3.0, 0.40, 20261221),
        ("N50_80_b3",             50, 3.0, 0.80, 20261222),
        ("N25_80_b3",             25, 3.0, 0.80, 20261223),
    ]
    out = []
    for name, N, beta, tgt, seed in settings:
        tau, lam0 = calibrate(beta, tgt)
        rng = np.random.default_rng(seed)
        recs = []
        for _ in range(R):
            T, h = gen(N, rng)
            mu = float(np.mean(np.minimum(T, H)))
            Tt, D, Lam, C = policy(T, h, beta, tau, lam0, rng)
            folds = rng.permutation(N) % 5
            Lh0 = np.zeros_like(Lam)
            Lh16 = np.zeros_like(Lam)
            for f in range(5):
                tr = np.flatnonzero(folds != f)
                te = np.flatnonzero(folds == f)
                xtr, ytr = person_period(h, T, C, tr)
                Lh0[te] = lam_hat(h, fit_cloglog(xtr, ytr, rho=0.0), te)
                Lh16[te] = lam_hat(h, fit_cloglog(xtr, ytr, rho=16.0), te)
            xin, yin = person_period(h, T, C, range(N))
            Lhin0 = lam_hat(h, fit_cloglog(xin, yin, rho=0.0), np.arange(N))

            nmin, k_ess, k_maxw = event_time_diagnostics(Tt, D, Lam)
            _, in0_ess, in0_maxw = event_time_diagnostics(Tt, D, Lhin0)
            _, r0_ess, r0_maxw = event_time_diagnostics(Tt, D, Lh0)
            _, r16_ess, r16_maxw = event_time_diagnostics(Tt, D, Lh16)
            recs.append(dict(
                naive=100 * (wkm(Tt, D) - mu) / mu,
                known=100 * (wkm(Tt, D, Lam) - mu) / mu,
                in0=100 * (wkm(Tt, D, Lhin0) - mu) / mu,
                rho0=100 * (wkm(Tt, D, Lh0) - mu) / mu,
                rho16=100 * (wkm(Tt, D, Lh16) - mu) / mu,
                min_n=nmin, k_ess=k_ess, k_maxw=k_maxw,
                in0_ess=in0_ess, in0_maxw=in0_maxw,
                r0_ess=r0_ess, r0_maxw=r0_maxw,
                r16_ess=r16_ess, r16_maxw=r16_maxw,
            ))
        g = pd.DataFrame(recs)
        out.append(dict(
            scenario=name,
            err_naive=round(g.naive.mean(), 4),
            err_known=round(g.known.mean(), 4),
            mcse_known=round(mcse(g.known), 4),
            err_insample_rho0=round(g.in0.mean(), 4),
            mcse_insample_rho0=round(mcse(g.in0), 4),
            err_rho0=round(g.rho0.mean(), 4),
            mcse_rho0=round(mcse(g.rho0), 4),
            err_rho16=round(g.rho16.mean(), 4),
            mcse_rho16=round(mcse(g.rho16), 4),
            mape_known=round(g.known.abs().mean(), 4),
            mape_insample_rho0=round(g.in0.abs().mean(), 4),
            mape_rho0=round(g.rho0.abs().mean(), 4),
            min_n_med=float(g.min_n.median()),
            in0_p10ess_med=round(float(g.in0_ess.median()), 4),
            in0_maxw_med=round(float(g.in0_maxw.median()), 4),
            rho0_p10ess_med=round(float(g.r0_ess.median()), 4),
            rho0_maxw_med=round(float(g.r0_maxw.median()), 4),
            rho16_p10ess_med=round(float(g.r16_ess.median()), 4),
            rho16_maxw_med=round(float(g.r16_maxw.median()), 4),
            known_p10ess_med=round(float(g.k_ess.median()), 4),
            known_maxw_med=round(float(g.k_maxw.median()), 4),
        ))
    return pd.DataFrame(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "simulation_supplement",
    )
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    t1 = bias_approximation_table()
    t1.to_csv(a.out_dir / "sim_bias_approximation.csv", index=False)
    print(t1.to_string(index=False), f"\n[{time.time() - t0:.0f} s]", flush=True)
    t2 = ridge_truncation_table()
    t2.to_csv(a.out_dir / "sim_ridge_and_truncation.csv", index=False)
    print(t2.to_string(index=False), f"\n[{time.time() - t0:.0f} s]", flush=True)
    t3 = corner_diagnostics_table()
    t3.to_csv(a.out_dir / "sim_corner_diagnostics_summary.csv", index=False)
    print(t3.to_string(index=False), f"\n[{time.time() - t0:.0f} s]\nWrote {a.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
