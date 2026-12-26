#!/usr/bin/env python3
"""Simulation Study 1: time-varying baselines, bootstrap coverage, and age-replacement regret
(Section S11.1, Tables S33 and S34).

Uses the data-generating model of simulation_supplement.py.

1. Time-varying baselines: four-bin piecewise-constant against constant baseline, in sample and
   cross-fitted, when the true baseline hazard is constant or increasing (seeds 20261401-20261403).
2. Unit-level bootstrap 95% confidence intervals for the population RMST, with the censoring
   model refitted in every resample (seeds 20261501-20261504).
3. Failure-probability error 1 - S(H) and cost-rate regret of a single-unit age-replacement
   policy for failure-to-preventive cost ratios 3, 5, and 10.

Usage (about 2 min):
    python code/simulation_inference.py --R 300 --B-boot 250
    python code/simulation_inference.py --quick-check
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import simulation_supplement as sim  # noqa: E402

H = sim.H
HMAX = sim.HMAX
T_GRID = sim.T_GRID
US = sim.US


# ---------------------------------------------------------------------------
# Exact population survival S_0(t) and net RMST mu_0(H) for Simulation Study 1
# ---------------------------------------------------------------------------

def exact_population_survival():
    """Exact marginal P(T > t) for t = 1..H under gen() in simulation_supplement.py."""
    mu_log = math.log(60.0)
    sd_log = math.sqrt(0.24**2 + 0.34**2)
    pmf = np.zeros(HMAX + 1, dtype=float)
    pmf[12] = norm.cdf((math.log(12.5) - mu_log) / sd_log)
    for k in range(13, 120):
        pmf[k] = norm.cdf((math.log(k + 0.5) - mu_log) / sd_log) - norm.cdf(
            (math.log(k - 0.5) - mu_log) / sd_log
        )
    pmf[120] = 1.0 - norm.cdf((math.log(119.5) - mu_log) / sd_log)
    # S0[t - 1] = P(T > t) for t = 1..H
    cdf = np.cumsum(pmf)
    S0 = 1.0 - cdf[1 : H + 1]
    mu0 = 1.0 + float(S0[: H - 1].sum())
    return S0, mu0


def wkm_curve(Tt, D, logw=None):
    """Return weighted product-limit survival curve S_hat(u) for u = 1..H and RMST(H)."""
    Y = Tt[:, None] >= US[None, :]
    d = (Tt[:, None] == US[None, :]) & (D[:, None] == 1)
    if logw is None:
        W = Y.astype(float)
    else:
        lw = np.where(Y, logw[:, :H], -np.inf)
        m = lw.max(0)
        m = np.where(np.isfinite(m), m, 0.0)
        W = np.exp(lw - m)
    num = (W * d).sum(0)
    den = (W * Y).sum(0)
    hz = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
    surv = np.cumprod(1.0 - hz)
    rmst = 1.0 + float(surv[: H - 1].sum())
    return surv, rmst


# ---------------------------------------------------------------------------
# General multi-parameter cloglog GLM (damped Newton) & piecewise baseline
# ---------------------------------------------------------------------------

def fit_cloglog_glm(X, y, penalty=None, max_iter=100, tol=1e-9):
    """Damped Newton solver for discrete-time cloglog regression with optional L2 penalty."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    p_dim = X.shape[1]
    pen = np.zeros(p_dim, dtype=float) if penalty is None else np.asarray(penalty, dtype=float)
    p0 = float(np.clip(y.mean(), 1e-6, 1.0 - 1e-6))
    coef = np.zeros(p_dim, dtype=float)
    coef[0] = math.log(-math.log1p(-p0))
    if p_dim > 1 and np.allclose(X[:, : p_dim - 1].sum(axis=1), 1.0):
        # One-hot time-bin basis: initialize all bin intercepts to baseline cloglog
        coef[: p_dim - 1] = coef[0]

    def obj(cf):
        eta = np.clip(X @ cf, -25.0, 25.0)
        mu = np.exp(eta)
        p = np.maximum(-np.expm1(-mu), 1e-300)
        ll = np.where(y > 0.5, np.log(p), -mu).sum()
        return float(-ll + 0.5 * np.sum(pen * cf * cf))

    f = obj(coef)
    is_y1 = y > 0.5
    for _ in range(max_iter):
        eta = np.clip(X @ coef, -25.0, 25.0)
        mu = np.exp(eta)
        em = np.exp(-mu)
        om = np.maximum(-np.expm1(-mu), 1e-300)
        # Overflow-safe derivatives w.r.t. eta
        s1 = np.where(is_y1, (mu * em) / om, -mu)
        s2 = np.where(is_y1, (mu * em * (om - mu)) / (om * om), -mu)
        g = -(X.T @ s1) + pen * coef
        w2 = np.maximum(-s2, 0.0)
        Hs = (X.T * w2) @ X + np.diag(pen)
        try:
            step = np.linalg.solve(Hs, g)
        except np.linalg.LinAlgError:
            step = np.linalg.solve(Hs + 1e-6 * np.eye(p_dim), g)
        t = 1.0
        new = coef
        fn = f
        while t > 1e-10:
            cand = coef - t * step
            fc = obj(cand)
            if np.isfinite(fc) and fc <= f:
                new, fn = cand, fc
                break
            t *= 0.5
        done = abs(f - fn) < tol * (1.0 + abs(f)) and np.max(np.abs(t * step)) < 1e-8
        coef, f = new, fn
        if done:
            break
    return coef


def person_period_with_time(h, T, C, idx):
    xs, ts, ys = [], [], []
    for i in idx:
        if C[i] < T[i]:
            r = int(C[i])
            y = np.zeros(r, dtype=float)
            y[-1] = 1.0
        else:
            r = int(T[i]) - 1
            y = np.zeros(r, dtype=float)
        if r <= 0:
            continue
        xs.append(h[i, :r])
        ts.append(np.arange(1, r + 1, dtype=float))
        ys.append(y)
    return np.concatenate(xs), np.concatenate(ts), np.concatenate(ys)


def build_pw_design(x, t, knots):
    """One-hot piecewise-constant baseline across len(knots)+1 time bins plus covariate x."""
    bins = np.searchsorted(knots, t, side="left")
    n_bins = len(knots) + 1
    X = np.zeros((len(x), n_bins + 1), dtype=float)
    X[np.arange(len(x)), bins] = 1.0
    X[:, -1] = x
    return X


def fit_and_predict_pw(h, T, C, train_idx, eval_idx, n_bins=4, rho_slope=0.0):
    xtr, ttr, ytr = person_period_with_time(h, T, C, train_idx)
    ev_t = ttr[ytr > 0.5]
    if len(ev_t) < n_bins * 2:
        # Fallback to constant baseline when censoring events are too sparse
        cf = sim.fit_cloglog(xtr, ytr, rho=rho_slope)
        return sim.lam_hat(h, cf, eval_idx), float(cf[1])
    qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    knots = np.unique(np.quantile(ev_t, qs))
    Xtr = build_pw_design(xtr, ttr, knots)
    pen = np.zeros(Xtr.shape[1], dtype=float)
    pen[:-1] = 1e-6  # negligible stabilization for near-empty edge bins
    pen[-1] = rho_slope
    cf = fit_cloglog_glm(Xtr, ytr, penalty=pen)

    # Predict cumulative hazard before each epoch for eval_idx
    h_sub = h[eval_idx]
    bin_grid = np.searchsorted(knots, T_GRID.astype(float), side="left")
    base_grid = cf[bin_grid]  # shape (HMAX,)
    eta = np.clip(base_grid[None, :] + cf[-1] * np.nan_to_num(h_sub), -25.0, 25.0)
    hz = np.where(np.isnan(h_sub), 0.0, np.exp(eta))
    Lam_hat = np.concatenate([np.zeros((len(eval_idx), 1)), np.cumsum(hz, 1)[:, :-1]], axis=1)
    return Lam_hat, float(cf[-1])


# ---------------------------------------------------------------------------
# Part 1: Time-varying baseline censoring model comparison
# ---------------------------------------------------------------------------

def calibrate_tv_baseline(beta, target, shape_mult, seed=991777, n=10000):
    rng = np.random.default_rng(seed)
    T, h = sim.gen(n, rng)
    tau = float(np.nanpercentile(h, 70))
    elig = T_GRID[None, :] < T[:, None]
    S = np.where(
        elig,
        shape_mult[None, :] * np.exp(np.clip(beta * (np.nan_to_num(h) - tau), -30, 30)),
        0.0,
    ).sum(1)
    lo, hi = 1e-14, 1e4
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if np.mean(-np.expm1(-mid * S)) < target:
            lo = mid
        else:
            hi = mid
    return tau, math.sqrt(lo * hi)


def policy_tv(T, h, beta, tau, lam0, shape_mult, rng):
    elig = T_GRID[None, :] < T[:, None]
    haz = np.where(
        elig,
        lam0 * shape_mult[None, :] * np.exp(np.clip(beta * (np.nan_to_num(h) - tau), -30, 30)),
        0.0,
    )
    fire = rng.random(haz.shape) < -np.expm1(-haz)
    C = np.where(fire.any(1), fire.argmax(1) + 1, 10**6)
    Tt = np.minimum(T, C)
    D = (T <= C).astype(int)
    Lam = np.concatenate([np.zeros((len(T), 1)), np.cumsum(haz, 1)[:, :-1]], axis=1)
    return Tt, D, Lam, C


def run_time_varying_baseline_benchmark(R=300):
    designs = [
        ("const_true_baseline_40pct", 100, 1.0, 0.40, np.ones(HMAX), 20261401),
        ("inc_true_baseline_40pct", 100, 1.0, 0.40, (T_GRID / 60.0) ** 1.5, 20261402),
        ("inc_true_baseline_60pct", 100, 1.0, 0.60, (T_GRID / 60.0) ** 1.5, 20261403),
    ]
    rows = []
    for name, N, beta, tgt, shape_mult, seed in designs:
        tau, lam0 = calibrate_tv_baseline(beta, tgt, shape_mult)
        rng = np.random.default_rng(seed)
        recs = []
        for _ in range(R):
            T, h = sim.gen(N, rng)
            mu = float(np.mean(np.minimum(T, H)))
            Tt, D, Lam, C = policy_tv(T, h, beta, tau, lam0, shape_mult, rng)
            folds = rng.permutation(N) % 5

            # Constant-baseline in-sample & 5-fold CF
            xin, yin = sim.person_period(h, T, C, range(N))
            cf_in = sim.fit_cloglog(xin, yin, rho=0.0)
            L_const_in = sim.lam_hat(h, cf_in, np.arange(N))
            L_const_cf = np.zeros_like(Lam)
            for f in range(5):
                tr, te = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
                cf_f = sim.fit_cloglog(*sim.person_period(h, T, C, tr), rho=0.0)
                L_const_cf[te] = sim.lam_hat(h, cf_f, te)

            # 4-bin piecewise-constant time-varying baseline: in-sample & 5-fold CF (rho=0 and rho=4)
            L_pw_in, sl_pw_in = fit_and_predict_pw(h, T, C, np.arange(N), np.arange(N), n_bins=4, rho_slope=0.0)
            L_pw_cf0 = np.zeros_like(Lam)
            L_pw_cf4 = np.zeros_like(Lam)
            for f in range(5):
                tr, te = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
                L_pw_cf0[te], _ = fit_and_predict_pw(h, T, C, tr, te, n_bins=4, rho_slope=0.0)
                L_pw_cf4[te], _ = fit_and_predict_pw(h, T, C, tr, te, n_bins=4, rho_slope=4.0)

            est = {
                "naive": sim.wkm(Tt, D),
                "known_pl": sim.wkm(Tt, D, Lam),
                "const_in0": sim.wkm(Tt, D, L_const_in),
                "const_cf0": sim.wkm(Tt, D, L_const_cf),
                "pw4_in0": sim.wkm(Tt, D, L_pw_in),
                "pw4_cf0": sim.wkm(Tt, D, L_pw_cf0),
                "pw4_cf4": sim.wkm(Tt, D, L_pw_cf4),
            }
            rec = {k: 100.0 * (v - mu) / mu for k, v in est.items()}
            rec["slope_const_in0"] = float(cf_in[1])
            rec["slope_pw4_in0"] = sl_pw_in
            recs.append(rec)

        g = pd.DataFrame(recs)
        for arm in ("naive", "known_pl", "const_in0", "const_cf0", "pw4_in0", "pw4_cf0", "pw4_cf4"):
            e = g[arm]
            rows.append(
                dict(
                    dgp=name,
                    estimator=arm,
                    rel_bias_pct=round(float(e.mean()), 2),
                    mcse_pct=round(float(sim.mcse(e)), 2),
                    mape_pct=round(float(e.abs().mean()), 2),
                    sd_pct=round(float(e.std(ddof=1)), 2),
                    bias_over_sd=round(float(e.mean() / e.std(ddof=1)), 2) if e.std(ddof=1) > 0 else np.nan,
                )
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Parts 2 & 3: Bootstrap 95% CI coverage + Warranty & Age-Replacement Regret
# ---------------------------------------------------------------------------

def optimal_age_replacement(S_curve, cost_ratio, a_min=12):
    """Single-unit age-replacement cost rate g(a) = [S(a) + r*(1 - S(a))] / mu(a) on a in [a_min, H]."""
    ages = np.arange(a_min, H + 1)
    # mu(a) = 1 + sum_{u=1}^{a-1} S(u)
    csum = np.concatenate([[0.0], np.cumsum(S_curve)])
    mu_a = 1.0 + csum[ages - 1]
    S_a = S_curve[ages - 1]
    g_a = (S_a + cost_ratio * (1.0 - S_a)) / mu_a
    j = int(np.argmin(g_a))
    return int(ages[j]), float(g_a[j])


def eval_true_cost_rate(S0, age, cost_ratio):
    mu_a = 1.0 + float(S0[: age - 1].sum())
    S_a = float(S0[age - 1])
    return (S_a + cost_ratio * (1.0 - S_a)) / mu_a


def _inference_worker(args):
    name, N, beta, tgt, tau, lam0, seed_run, B_boot, S0, mu0, cost_ratios = args
    rng = np.random.default_rng(seed_run)
    T, h = sim.gen(N, rng)
    mu0N = float(np.mean(np.minimum(T, H)))
    Tt, D, Lam, C = sim.policy(T, h, beta, tau, lam0, rng)

    # Point estimates and survival curves
    S_naive, est_naive = wkm_curve(Tt, D)
    S_known, est_known = wkm_curve(Tt, D, Lam)

    xin, yin = sim.person_period(h, T, C, range(N))
    if yin.sum() > 0:
        cf_in = sim.fit_cloglog(xin, yin, rho=0.0)
        L_in = sim.lam_hat(h, cf_in, np.arange(N))
    else:
        L_in = np.zeros_like(Lam)
    S_in, est_in = wkm_curve(Tt, D, L_in)

    folds = rng.permutation(N) % 5
    L_cf = np.zeros_like(Lam)
    for f in range(5):
        tr, te = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        xtr, ytr = sim.person_period(h, T, C, tr)
        if ytr.sum() > 0:
            cf_f = sim.fit_cloglog(xtr, ytr, rho=0.0)
            L_cf[te] = sim.lam_hat(h, cf_f, te)
    S_cf, est_cf = wkm_curve(Tt, D, L_cf)

    # Unit-level nonparametric bootstrap (refitting in-sample rho=0 inside each resample)
    b_naive = np.empty(B_boot, dtype=float)
    b_known = np.empty(B_boot, dtype=float)
    b_in = np.empty(B_boot, dtype=float)
    for b in range(B_boot):
        ix = rng.integers(0, N, size=N)
        Tt_b, D_b, Lam_b, T_b, C_b, h_b = Tt[ix], D[ix], Lam[ix], T[ix], C[ix], h[ix]
        b_naive[b] = sim.wkm(Tt_b, D_b)
        b_known[b] = sim.wkm(Tt_b, D_b, Lam_b)
        xb, yb = sim.person_period(h_b, T_b, C_b, range(N))
        if yb.sum() > 0:
            cf_b = sim.fit_cloglog(xb, yb, rho=0.0)
            Lb = sim.lam_hat(h_b, cf_b, np.arange(N))
        else:
            Lb = np.zeros_like(Lam_b)
        b_in[b] = sim.wkm(Tt_b, D_b, Lb)

    def ci_stats(est_val, draws):
        lo, hi = np.percentile(draws, [2.5, 97.5])
        sd = float(np.std(draws, ddof=1))
        nlo, nhi = est_val - 1.96 * sd, est_val + 1.96 * sd
        return dict(
            cov_pct=float(lo <= mu0 <= hi),
            cov_norm=float(nlo <= mu0 <= nhi),
            width_pct=float(hi - lo),
            boot_sd=sd,
        )

    out = dict(
        scenario=name,
        mu0N=mu0N,
        est_naive=est_naive,
        est_known=est_known,
        est_in0=est_in,
        est_cf0=est_cf,
        # Horizon failure probability error (percentage points)
        fail_err_naive_pp=100.0 * ((1.0 - S_naive[-1]) - (1.0 - S0[-1])),
        fail_err_known_pp=100.0 * ((1.0 - S_known[-1]) - (1.0 - S0[-1])),
        fail_err_in0_pp=100.0 * ((1.0 - S_in[-1]) - (1.0 - S0[-1])),
        fail_err_cf0_pp=100.0 * ((1.0 - S_cf[-1]) - (1.0 - S0[-1])),
    )
    for tag, val, dr in (("naive", est_naive, b_naive), ("known", est_known, b_known), ("in0", est_in, b_in)):
        st = ci_stats(val, dr)
        for k, v in st.items():
            out[f"{tag}_{k}"] = v

    # Illustrative single-unit age-replacement cost-rate regret
    for r in cost_ratios:
        a0, g0 = optimal_age_replacement(S0, r)
        for tag, Sc in (("naive", S_naive), ("known", S_known), ("in0", S_in), ("cf0", S_cf)):
            ah, _ = optimal_age_replacement(Sc, r)
            g_true = eval_true_cost_rate(S0, ah, r)
            out[f"age_diff_{tag}_r{r}"] = float(ah - a0)
            out[f"regret_pct_{tag}_r{r}"] = 100.0 * (g_true - g0) / g0
            out[f"age_at_limit_{tag}_r{r}"] = float(ah == H)
        out[f"age_opt_r{r}"] = float(a0)
    return out


def replacement_age_table(df, cost_ratios=(3, 5, 10)):
    """Optimal age of the population curve, and per scenario, estimator, and cost ratio the mean chosen age,
    the percentage of runs that choose the upper limit H, and the share of the mean delay that those runs contribute."""
    rows = []
    for name, g in df.groupby("scenario", sort=False):
        for tag in ("naive", "known", "in0", "cf0"):
            for r in cost_ratios:
                diff, at = g[f"age_diff_{tag}_r{r}"], g[f"age_at_limit_{tag}_r{r}"]
                rows.append(dict(
                    scenario=name, estimator=tag, cost_ratio=r,
                    optimal_age=int(g[f"age_opt_r{r}"].iloc[0]),
                    mean_age=round(float((g[f"age_opt_r{r}"] + diff).mean()), 2),
                    at_limit_pct=round(100.0 * float(at.mean()), 1),
                    delay_share_at_limit_pct=round(100.0 * float((diff * at).sum() / diff.sum()), 1),
                ))
    return pd.DataFrame(rows)


def run_inference_and_decision_checks(R=300, B_boot=200, workers=None):
    S0, mu0 = exact_population_survival()
    cost_ratios = (3, 5, 10)
    settings = [
        ("reference_N100_40_b1", 100, 1.0, 0.40, 20261501),
        ("N100_80_b1", 100, 1.0, 0.80, 20261502),
        ("N100_40_b3", 100, 3.0, 0.40, 20261503),
        ("N25_80_b3", 25, 3.0, 0.80, 20261504),
    ]
    all_recs = []
    for name, N, beta, tgt, base_seed in settings:
        tau, lam0 = sim.calibrate(beta, tgt)
        tasks = [
            (name, N, beta, tgt, tau, lam0, base_seed * 1000 + r, B_boot, S0, mu0, cost_ratios)
            for r in range(R)
        ]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            all_recs.extend(ex.map(_inference_worker, tasks))
    df = pd.DataFrame(all_recs)

    inf_rows = []
    dec_rows = []
    for name, g in df.groupby("scenario", sort=False):
        for tag in ("naive", "known", "in0", "cf0"):
            e_pop = 100.0 * (g[f"est_{tag}"] - mu0) / mu0
            e_cond = 100.0 * (g[f"est_{tag}"] - g["mu0N"]) / g["mu0N"]
            row = dict(
                scenario=name,
                estimator=tag,
                bias_vs_mu0N_pct=round(float(e_cond.mean()), 2),
                sd_vs_mu0N_pct=round(float(e_cond.std(ddof=1)), 2),
                bias_over_sd_cond=round(float(e_cond.mean() / e_cond.std(ddof=1)), 2),
                bias_vs_mu0_pct=round(float(e_pop.mean()), 2),
                emp_sd_mu0_pct=round(float(e_pop.std(ddof=1)), 2),
                bias_over_sd_pop=round(float(e_pop.mean() / e_pop.std(ddof=1)), 2),
                cov95_pct=round(100.0 * float(g[f"{tag}_cov_pct"].mean()), 1) if f"{tag}_cov_pct" in g else np.nan,
                cov95_norm=round(100.0 * float(g[f"{tag}_cov_norm"].mean()), 1) if f"{tag}_cov_norm" in g else np.nan,
                mean_ci_width_pct=round(100.0 * float(g[f"{tag}_width_pct"].mean()) / mu0, 2) if f"{tag}_width_pct" in g else np.nan,
            )
            inf_rows.append(row)

            drow = dict(
                scenario=name,
                estimator=tag,
                fail_prob_bias_pp=round(float(g[f"fail_err_{tag}_pp"].mean()), 2),
            )
            for r in cost_ratios:
                drow[f"age_bias_r{r}"] = round(float(g[f"age_diff_{tag}_r{r}"].mean()), 2)
                drow[f"regret_pct_r{r}"] = round(float(g[f"regret_pct_{tag}_r{r}"].mean()), 3)
            dec_rows.append(drow)
    return pd.DataFrame(inf_rows), pd.DataFrame(dec_rows), replacement_age_table(df, cost_ratios), mu0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=Path("results/simulation_inference"))
    ap.add_argument("--R", type=int, default=300)
    ap.add_argument("--B-boot", type=int, default=200)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--quick-check", action="store_true", help="Fast smoke test (R=30, B_boot=40)")
    args = ap.parse_args()

    R = 30 if args.quick_check else args.R
    B = 40 if args.quick_check else args.B_boot
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print("=== Part 1: Time-varying baseline censoring model benchmark ===", flush=True)
    tv_df = run_time_varying_baseline_benchmark(R=R)
    tv_df.to_csv(args.out_dir / "sim1_time_varying_baseline.csv", index=False)
    print(tv_df.to_string(index=False), f"\n[{time.time() - t0:.1f} s]\n", flush=True)

    print(f"=== Parts 2 & 3: Bootstrap 95% CI coverage (R={R}, B={B}) & decision regret ===", flush=True)
    inf_df, dec_df, age_df, mu0 = run_inference_and_decision_checks(R=R, B_boot=B, workers=args.workers)
    inf_df.to_csv(args.out_dir / "sim1_bootstrap_ci_coverage.csv", index=False)
    dec_df.to_csv(args.out_dir / "sim1_decision_regret.csv", index=False)
    age_df.to_csv(args.out_dir / "sim1_replacement_ages.csv", index=False)
    print(f"Exact population mu_0(H={H}) = {mu0:.4f}")
    print("\n-- Inference & 95% CI coverage --")
    print(inf_df.to_string(index=False))
    print("\n-- Horizon failure-risk bias & age-replacement cost-rate regret --")
    print(dec_df.to_string(index=False))
    print("\n-- Optimal and chosen replacement ages --")
    print(age_df.to_string(index=False))
    print(f"\nDone in {time.time() - t0:.1f} s. Wrote outputs to {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
