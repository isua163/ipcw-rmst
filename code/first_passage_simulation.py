#!/usr/bin/env python3
"""Simulation Study 2: Wiener first-passage degradation model (Section S4.4, Table S8).

Failure is the first passage of a noisy degradation path X_t = X_{t-1} + b_i + sigma_w * eps_t
across D = 1. The policy acts on X_t; in the measurement-error scenario the censoring model sees
X_t plus noise. Cross-fitted cloglog models use ridge 0, 4, 16 and the Jeffreys-prior
(Firth) penalty; an in-sample unpenalized fit is included. All arms of a replication share the
replacement times. There is no baseline window: replacement is possible at records
1, ..., T_i - 1, and a failure is processed before a replacement at the same record.

Usage (about 40 s per scenario; seeds 20261218-20261223 in scenario order):
    python code/first_passage_simulation.py --scenario fp_reference --out OUT.csv
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from src._survival import km, rmrl_from_survival  # noqa: E402
from src.matr_ipcw import (  # noqa: E402
    calibrate_lambda0, fit_cloglog_fast, fitted_cumhaz_before, ht_ipcw_rmst,
    overlay_from_uniforms, person_period, unit_equal_iqr_scale, unit_equal_quantile,
    weighted_product_limit,
)

D_FAIL = 1.0
T_MAX = 240
DRIFT_MEDIAN_T = 60.0


@dataclass(frozen=True)
class Scenario:
    name: str
    n: int = 100
    beta: float = 4.0
    target: float = 0.40
    sigma_w: float = 0.03       # per-record diffusion of the degradation path
    drift_sd: float = 0.25      # log-sd of the unit drift
    meas_sd: float = 0.0        # record-level noise in the signal given to the fitted model


SCENARIOS = {
    s.name: s for s in (
        Scenario("fp_reference"),                      # beta = 4: naive bias of MATR size
        Scenario("fp_heterogeneous", drift_sd=0.50),  # wider spread of degradation rates
        Scenario("fp_heavy", target=0.60),
        Scenario("fp_heavy_heterogeneous", target=0.80, drift_sd=0.50),
        Scenario("fp_small", n=25),
        Scenario("fp_proxy", meas_sd=0.10),            # fitted model sees X + N(0, 0.1^2)
    )
}

ARMS = ("naive", "known_pl", "known_ht", "ridge0", "ridge4", "ridge16", "firth")


def first_passage_cohort(n: int, rng: np.random.Generator, sigma_w: float, drift_sd: float):
    """Paths X_1..X_T, with T the first record at which X >= D_FAIL (capped at T_MAX)."""
    drift = D_FAIL / DRIFT_MEDIAN_T * np.exp(drift_sd * rng.standard_normal(n))
    paths, life = [], []
    for b in drift:
        x = np.cumsum(b + sigma_w * rng.standard_normal(T_MAX))
        hit = np.flatnonzero(x >= D_FAIL)
        T = int(hit[0] + 1) if hit.size else T_MAX
        T = max(T, 2)
        paths.append(x[:T].copy())
        life.append(T)
    return paths, np.asarray(life, float)


def _firth_objective(coef, x, y):
    eta = np.clip(coef[0] + coef[1] * x, -30.0, 3.0)
    mu = np.exp(eta)
    p = -np.expm1(-mu)
    ll = float(np.sum(np.where(y > 0.5, np.log(np.maximum(p, 1e-300)), -mu)))
    w = (mu * np.exp(-mu)) ** 2 / np.maximum(p * (1.0 - p), 1e-300)
    info = np.array([[w.sum(), (w * x).sum()], [(w * x).sum(), (w * x * x).sum()]])
    sign, logdet = np.linalg.slogdet(info)
    if sign <= 0:
        return 1e300
    return -(ll + 0.5 * logdet)


def fit_cloglog_firth(x, y, start=None):
    """Jeffreys-prior (Firth) penalized cloglog fit; starts from the ridge-1 fit."""
    if start is None:
        f = fit_cloglog_fast(x, y, ridge_slope=1.0)
        start = np.array([f.intercept, f.slope])
    res = minimize(_firth_objective, start, args=(x, y), method="Nelder-Mead",
                   options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 4000})
    res = minimize(_firth_objective, res.x, args=(x, y), method="BFGS", options={"gtol": 1e-7})
    return float(res.x[0]), float(res.x[1]), bool(np.all(np.isfinite(res.x)))


def crossfit_cumhaz(observed, events, folds, fitter):
    out = [None] * len(observed)
    slopes = []
    for f in np.unique(folds):
        train = np.flatnonzero(folds != f)
        x, y = person_period(observed, events, train, policy_start=0)
        a, g = fitter(x, y)
        slopes.append(g)
        for i in np.flatnonzero(folds == f):
            out[i] = fitted_cumhaz_before(observed[i], a, g, policy_start=0)
    return out, float(np.mean(slopes))


def ridge_fitter(rho):
    def fit(x, y):
        r = fit_cloglog_fast(x, y, ridge_slope=rho)
        if not r.success:
            raise RuntimeError(r.message)
        return r.intercept, r.slope
    return fit


def firth_fitter(x, y):
    a, g, ok = fit_cloglog_firth(x, y)
    if not ok:
        raise RuntimeError("firth fit failed")
    return a, g


def one_replicate(sc: Scenario, rng: np.random.Generator, tau_q=0.70):
    paths, life = first_passage_cohort(sc.n, rng, sc.sigma_w, sc.drift_sd)
    H = float(np.median(life))
    truth = float(np.mean(np.minimum(life, H)))
    # policy scale/threshold/baseline from the complete cohort, as in the MATR design
    eligible = [p[:-1] for p in paths]
    scale = unit_equal_iqr_scale(eligible)
    z = [p / scale for p in paths]
    tau = unit_equal_quantile([q[:-1] for q in z], tau_q)
    lam = calibrate_lambda0(z, sc.beta, tau, sc.target, policy_start=0)
    uniforms = [rng.random(len(p)) for p in z]
    times, events, observed, oracle = overlay_from_uniforms(z, sc.beta, tau, lam, uniforms, policy_start=0)
    # signal given to the fitted censoring model
    if sc.meas_sd > 0:
        observed = [o + sc.meas_sd / scale * rng.standard_normal(len(o)) for o in observed]
    folds = np.arange(sc.n) % 5
    rng.shuffle(folds)

    def rmst_w(cum):
        grid, surv = weighted_product_limit(times, events, cum)
        return float(rmrl_from_survival(grid, surv, 0.0, H))

    est = {}
    grid, surv, _ = km(times, events)
    est["naive"] = float(rmrl_from_survival(grid, surv, 0.0, H))
    est["known_pl"] = rmst_w(oracle)
    est["known_ht"] = ht_ipcw_rmst(times, events, oracle, H)
    slopes = {}
    for name, fitter in (("ridge0", ridge_fitter(0.0)), ("ridge4", ridge_fitter(4.0)),
                         ("ridge16", ridge_fitter(16.0)), ("firth", firth_fitter)):
        cum, slopes[name] = crossfit_cumhaz(observed, events, folds, fitter)
        est[name] = rmst_w(cum)
    intercept, slopes["insample_ridge0"] = ridge_fitter(0.0)(*person_period(observed, events, np.arange(sc.n), policy_start=0))
    est["insample_ridge0"] = rmst_w([fitted_cumhaz_before(o, intercept, slopes["insample_ridge0"], policy_start=0) for o in observed])
    # largest exact inverse probability among units with T_i >= u at event times u <= H
    fail_times = np.unique(life[life <= H])
    max_logw = 0.0
    for u in fail_times:
        ui = int(u)
        for i in np.flatnonzero(life >= u):
            lam_i = lam * np.exp(sc.beta * (z[i][:ui - 1] - tau)).sum() if ui > 1 else 0.0
            max_logw = max(max_logw, float(lam_i))
    row = {"H": H, "truth": truth, "replaced": float(np.mean(events == 0)),
           "replaced_before_H": float(np.mean((events == 0) & (times < np.minimum(life, H)))),
           "max_exact_logw": max_logw, "scale": scale, "tau": tau, "lambda0": lam}
    for k, v in est.items():
        row[f"err_{k}"] = 100.0 * (v - truth) / truth
    for k, v in slopes.items():
        row[f"slope_{k}"] = v  # fitted on the policy's z scale, so the true value is beta
    return row


def run(scenario: str, R: int, seed: int):
    sc = SCENARIOS[scenario]
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(R):
        row = one_replicate(sc, rng)
        row.update({"scenario": scenario, "replicate": r, "seed": seed})
        rows.append(row)
    return rows


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenario", choices=sorted(SCENARIOS), required=True)
    p.add_argument("--R", type=int, default=300)
    p.add_argument("--seed", type=int, default=20261218)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    import pandas as pd
    pd.DataFrame(run(a.scenario, a.R, a.seed)).to_csv(a.out, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
