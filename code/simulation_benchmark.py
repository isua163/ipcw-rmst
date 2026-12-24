#!/usr/bin/env python3
"""Simulation Study 1 (Table 2, Figure 4A, Tables S12, S13, and S16).

The replacement mechanism is discrete in time and known, with the complementary log-log form
of the fitted time-varying model. The script compares naive Kaplan-Meier, IPCW with a baseline
covariate, time-varying IPCW-KM (in sample and five-fold cross-fitted), and known-weight
IPCW-KM. Scenarios vary sample size, measurement noise, replacement probability, selection
strength, update frequency, and model specification. Replication rows and weight diagnostics
are written.

Runs reported in the paper (seeds 20260811, 20260812, 20260813, 100 runs each):
    results/simulation            --design comparison, unpenalized fits
    results/simulation_ridge16    --design comparison, ridge 16
    results/simulation_expanded   --design sweep, ridge 16
The exact commands are in reproduce.py.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src._survival import km, rmrl_from_survival  # noqa: E402
from src.arms.base import Dataset  # noqa: E402
from src.arms.ipcw_correction import IPCWCorrectionArm, TimeVaryingIPCWArm  # noqa: E402
from src.matr_ipcw import (  # noqa: E402
    fit_crossfit_cumhaz,
    fit_same_sample_cumhaz,
    make_stratified_folds,
    weighted_product_limit,
    weighted_event_diagnostics,
)
from src.data_xjtu import static_baseline_summary  # noqa: E402
from src.weights import ess_from_relative_weights, relative_weights, safe_exp_quantiles, safe_exp_scalar  # noqa: E402

DEFAULT_SEEDS = (20260811, 20260812, 20260813)
HORIZON = 90


@dataclass(frozen=True)
class Scenario:
    name: str
    N: int = 100
    beta: float = 1.0
    sigma: float = 0.0
    noise_mode: str = "none"
    censor_target: float = 0.4
    update_every: int = 1
    quadratic: float = 0.0
    threshold_percentile: float = 70.0


SCENARIOS = {
    s.name: s for s in (
        # Reference and finite-sample sweep.  N=100 is the reference point.
        Scenario("reference"),
        Scenario("small_n", N=15),
        Scenario("n25", N=25),
        Scenario("n50", N=50),
        Scenario("n250", N=250),
        Scenario("large_n", N=500),
        # Replacement-prevalence sweep.  The reference target is 0.40.
        Scenario("censor_10", censor_target=0.10),
        Scenario("light_censoring", censor_target=0.20),
        Scenario("heavy_censoring", censor_target=0.60),
        Scenario("censor_80", censor_target=0.80),
        # Selection/overlap sweep.  The reference beta is 1.0.
        Scenario("weak_selection", beta=0.5),
        Scenario("strong_selection", beta=2.0),
        Scenario("very_strong_selection", beta=3.0),
        # Severe practical-overlap corners.
        Scenario("corner_n25_c80_b3", N=25, censor_target=0.80, beta=3.0),
        Scenario("corner_n50_c80_b3", N=50, censor_target=0.80, beta=3.0),
        # Nuisance-model and observation-process perturbations.
        Scenario("measurement_noise", sigma=0.5, noise_mode="multiplicative_scale"),
        Scenario("additive_noise", sigma=0.5, noise_mode="additive_gaussian"),
        Scenario("coarse_updates", update_every=5),
        Scenario("quadratic_misspec", quadratic=0.35),
    )
}


# Scenario lists of the two reported designs.
DESIGNS = {
    "comparison": ("reference", "small_n", "large_n", "measurement_noise", "additive_noise", "light_censoring",
                   "heavy_censoring", "strong_selection", "coarse_updates", "quadratic_misspec"),   # Table S12, Figure 4A
    "sweep": tuple(SCENARIOS),                                                                       # Tables S13 and S16
}


def stream_position(design, name):
    """Positions that enter the calibration seed (sorted list) and the replication and fold seeds (list order).

    The N = 500 row of the sweep uses the random stream of the comparison design, so that
    Tables S12 and S13 report the same runs.
    """
    names = DESIGNS["comparison" if name == "large_n" else design]
    return sorted(names).index(name), names.index(name) + 1


def generate_complete(n, rng, update_every=1):
    z = rng.normal(0.0, 1.0, n)
    log_t = math.log(60.0) - 0.24 * z + 0.34 * rng.normal(size=n)
    lifetimes = np.clip(np.rint(np.exp(log_t)), 12, 120).astype(int)
    health = []
    for zi, Ti in zip(z, lifetimes):
        u = np.arange(1, Ti + 1, dtype=float) / Ti
        base = 0.55 * zi + 0.65 * u + 1.25 * u**3
        if update_every > 1:
            src = (np.arange(Ti) // update_every) * update_every
            base = base[src]
        health.append(base.astype(float))
    return lifetimes, health


def log_hazard(hi, beta, tau, lam0, quadratic):
    d = np.asarray(hi, float) - tau
    return math.log(lam0) + beta * d + quadratic * d * d


def expected_censor_fraction(health, beta, tau, lam0, quadratic):
    vals = []
    for hi in health:
        if len(hi) <= 1:
            vals.append(0.0)
            continue
        mu = np.exp(np.clip(log_hazard(hi[:-1], beta, tau, lam0, quadratic), -30, 30))
        vals.append(1.0 - math.exp(-float(mu.sum())))
    return float(np.mean(vals))


def calibrate_policy(scenario, seed):
    rng = np.random.default_rng(seed)
    _, health = generate_complete(10000, rng, scenario.update_every)
    pooled = np.concatenate([h for h in health])
    tau = float(np.percentile(pooled, scenario.threshold_percentile))
    # Precompute each calibration unit's total relative cumulative hazard over records
    # at which censoring can occur.  This makes calibration vectorised.
    S = np.asarray([
        float(np.exp(np.clip(scenario.beta * (h[:-1] - tau)
                             + scenario.quadratic * (h[:-1] - tau) ** 2, -30, 30)).sum())
        if len(h) > 1 else 0.0
        for h in health
    ])
    lo, hi = 1e-8, 10.0
    for _ in range(70):
        mid = math.sqrt(lo * hi)
        frac = float(np.mean(1.0 - np.exp(-mid * S)))
        if frac < scenario.censor_target:
            lo = mid
        else:
            hi = mid
    return tau, math.sqrt(lo * hi)


def impose_overlay(lifetimes, health_true, scenario, tau, lam0, rng):
    n = len(lifetimes)
    obs_t = np.empty(n, float)
    event = np.ones(n, int)
    x_obs = np.empty(n, float)
    hi_obs = []
    oracle_cum_before = []

    for i, (Ti, htrue) in enumerate(zip(lifetimes, health_true)):
        eta = log_hazard(htrue, scenario.beta, tau, lam0, scenario.quadratic)
        mu = np.exp(np.clip(eta, -30, 30))
        p = 1.0 - np.exp(-mu)
        u = rng.random(max(Ti - 1, 0))
        fired = np.flatnonzero(u < p[: max(Ti - 1, 0)])
        if len(fired):
            L = int(fired[0] + 1)
            event[i] = 0
        else:
            L = int(Ti)
        obs_t[i] = L
        if scenario.noise_mode == "multiplicative_scale":
            # A signed scale perturbation: the positive multiplier preserves the
            # sign of the latent index and changes its magnitude.
            noisy = htrue[:L] * np.exp(scenario.sigma * rng.normal(size=L))
        elif scenario.noise_mode == "additive_gaussian":
            noisy = htrue[:L] + scenario.sigma * rng.normal(size=L)
        else:
            noisy = htrue[:L].copy()
        hi_obs.append(noisy.astype(float))
        # Match the real-data analysis: a fixed first-record baseline covariate.
        # A single first record, so that the window does not depend on the censoring time.
        x_obs[i] = static_baseline_summary(noisy, n_records=1)

        # cumulative true censoring hazard before integer times 0..Ti
        before = np.zeros(Ti + 1, float)
        if Ti > 1:
            before[2:] = np.cumsum(mu[:-1])
        oracle_cum_before.append(before)

    ds = Dataset(np.arange(n), obs_t, event, x_obs, hi_obs)
    return ds, oracle_cum_before


def weighted_km_from_cumhaz(time, event, cum_before, weight_cap=None):
    time = np.asarray(time, float)
    event = np.asarray(event, int)
    fails = np.unique(time[event == 1])
    if len(fails) == 0:
        return np.array([float(np.max(time))]), np.array([1.0])
    s = 1.0
    tt, ss = [], []
    for u0 in fails:
        u = int(round(float(u0)))
        idx = np.flatnonzero(time >= u0)
        logw = np.array([cum_before[i][min(u, len(cum_before[i]) - 1)] for i in idx])
        w = relative_weights(logw, weight_cap)
        Yw = float(w.sum())
        dead = (time[idx] == u0) & (event[idx] == 1)
        dNw = float(w[dead].sum())
        s *= max(0.0, 1.0 - dNw / Yw)
        tt.append(float(u0)); ss.append(float(s))
    return np.asarray(tt), np.asarray(ss)


def weight_diag_from_cumhaz(time, cum_before, times, weight_cap=None,
                             diagnostic_log_threshold=30.0):
    time = np.asarray(time, float)
    out = []
    for u in times:
        ui = int(round(float(u)))
        idx = np.flatnonzero(time >= ui)
        if len(idx) == 0:
            out.append(dict(time=ui, n_at_risk=0, ess=0.0,
                            ess_over_n_at_risk=np.nan, weight_median=np.nan,
                            weight_p95=np.nan, weight_p99=np.nan, max_weight=np.nan,
                            max_log_weight=np.nan, n_logweight_above_threshold=0,
                            n_exp_clipped=0))
            continue
        logw = np.array([cum_before[i][min(ui, len(cum_before[i]) - 1)] for i in idx])
        w = relative_weights(logw, weight_cap)
        ess = ess_from_relative_weights(w)
        q = safe_exp_quantiles(logw, [0.50, 0.95, 0.99])
        out.append(dict(
            time=ui, n_at_risk=len(idx), ess=ess,
            ess_over_n_at_risk=ess/len(idx), weight_median=q[0],
            weight_p95=q[1], weight_p99=q[2],
            max_weight=safe_exp_scalar(float(np.max(logw))),
            max_log_weight=float(np.max(logw)),
            n_logweight_above_threshold=int(np.sum(logw > diagnostic_log_threshold)),
            fraction_logweight_above_threshold=float(np.mean(logw > diagnostic_log_threshold)),
            diagnostic_log_threshold=float(diagnostic_log_threshold),
            n_exp_clipped=0, fraction_exp_clipped=0.0,
        ))
    return out


def pct_bias(est, truth):
    return 100.0 * (float(est) - float(truth)) / float(truth)


def event_support_summary(time, event, cum_before, horizon=HORIZON, weight_cap=None):
    """Collapse event-time diagnostics to one replicate-level support record.

    Structural positivity is guaranteed by the finite cloglog overlay.  These
    summaries therefore diagnose practical/near-positivity: thin event risk
    sets, concentrated weights, and large weighted hazard increments.
    """
    ed = weighted_event_diagnostics(time, event, cum_before, horizon=horizon, weight_cap=weight_cap)
    if not ed:
        return dict(
            n_event_times=0, min_n_at_risk_event=np.nan, p10_n_at_risk_event=np.nan,
            min_ess_over_n_event=np.nan, p10_ess_over_n_event=np.nan,
            max_weight_event=np.nan, max_log_weight_event=np.nan,
            max_event_hazard_increment=np.nan, max_largest_unit_risk_weight_share=np.nan,
            fraction_event_times_ess_below_0p5=np.nan,
        )
    n = np.asarray([r["n_at_risk"] for r in ed], float)
    ess = np.asarray([r["ess_over_n_at_risk"] for r in ed], float)
    maxw = np.asarray([r["max_weight"] for r in ed], float)
    maxlog = np.asarray([r["max_log_weight"] for r in ed], float)
    inc = np.asarray([r["weighted_hazard_increment"] for r in ed], float)
    share = np.asarray([r["largest_unit_risk_weight_share"] for r in ed], float)
    return dict(
        n_event_times=int(len(ed)),
        min_n_at_risk_event=float(np.nanmin(n)),
        p10_n_at_risk_event=float(np.nanpercentile(n, 10)),
        min_ess_over_n_event=float(np.nanmin(ess)),
        p10_ess_over_n_event=float(np.nanpercentile(ess, 10)),
        max_weight_event=float(np.nanmax(maxw)),
        max_log_weight_event=float(np.nanmax(maxlog)),
        max_event_hazard_increment=float(np.nanmax(inc)),
        max_largest_unit_risk_weight_share=float(np.nanmax(share)),
        fraction_event_times_ess_below_0p5=float(np.mean(ess < 0.5)),
    )


def summarize_support(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r["scenario"], r["arm"]), []).append(r)
    out = []
    for (scenario, arm), rr in sorted(groups.items()):
        def arr(k):
            x=np.asarray([float(r[k]) for r in rr], float)
            return x[np.isfinite(x)]
        rec={"scenario":scenario,"arm":arm,"n_replicates":len(rr)}
        for key, prefix in (("min_n_at_risk_event","min_event_risk"),
                            ("p10_ess_over_n_event","p10_event_ess_ratio"),
                            ("max_weight_event","max_event_weight"),
                            ("max_event_hazard_increment","max_event_increment"),
                            ("max_largest_unit_risk_weight_share","largest_unit_share")):
            x=arr(key)
            rec[f"mean_{prefix}"]=float(np.mean(x)) if len(x) else np.nan
            rec[f"p10_{prefix}"]=float(np.percentile(x,10)) if len(x) else np.nan
            rec[f"p90_{prefix}"]=float(np.percentile(x,90)) if len(x) else np.nan
            rec[f"worst_{prefix}"]=(float(np.min(x)) if key in {"min_n_at_risk_event","p10_ess_over_n_event"} else float(np.max(x))) if len(x) else np.nan
        x=arr("fraction_event_times_ess_below_0p5")
        rec["mean_fraction_event_times_ess_below_0p5"]=float(np.mean(x)) if len(x) else np.nan
        out.append(rec)
    return out


def summarize(rows, keys):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = []
    for key, rr in sorted(groups.items()):
        vals = np.array([float(r["bias_pct"]) for r in rr if r["bias_pct"] != ""], float)
        rec = dict(zip(keys, key))
        rec["n_attempted"] = len(rr)
        rec["n_successful"] = len(vals)
        rec["fit_failure_fraction"] = 1.0 - len(vals) / len(rr)
        realized = np.array([float(r["realized_censor_fraction"]) for r in rr if r.get("realized_censor_fraction", "") != ""], float)
        rec["mean_realized_censor_fraction"] = float(np.mean(realized)) if len(realized) else np.nan
        rec["p10_realized_censor_fraction"] = float(np.percentile(realized, 10)) if len(realized) else np.nan
        rec["p90_realized_censor_fraction"] = float(np.percentile(realized, 90)) if len(realized) else np.nan
        if len(vals):
            absvals = np.abs(vals)
            rec.update(mean_bias_pct=float(vals.mean()),
                       mcse_bias_pct=float(vals.std(ddof=1)/math.sqrt(len(vals))) if len(vals)>1 else np.nan,
                       mean_absolute_error_pct=float(absvals.mean()),
                       mcse_absolute_error_pct=float(absvals.std(ddof=1)/math.sqrt(len(absvals))) if len(absvals)>1 else np.nan,
                       median_bias_pct=float(np.median(vals)),
                       p10_bias_pct=float(np.percentile(vals,10)),
                       p90_bias_pct=float(np.percentile(vals,90)))
        else:
            rec.update(mean_bias_pct=np.nan, mcse_bias_pct=np.nan,
                       mean_absolute_error_pct=np.nan, mcse_absolute_error_pct=np.nan,
                       median_bias_pct=np.nan, p10_bias_pct=np.nan,
                       p90_bias_pct=np.nan)
        out.append(rec)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reps", type=int, default=200)
    p.add_argument(
        "--seeds", nargs="+", default=[",".join(map(str, DEFAULT_SEEDS))],
        help="random seeds; accepts either comma-separated or space-separated values",
    )
    p.add_argument("--design", choices=sorted(DESIGNS), default="sweep",
                   help="scenario list: comparison (Table S12, Figure 4A) or sweep (Tables S13 and S16)")
    p.add_argument("--scenarios", nargs="*", choices=sorted(SCENARIOS), default=None, help="default: all of the design")
    p.add_argument("--out-dir", type=Path, default=HERE.parent / "results" / "simulation")
    p.add_argument("--quick-check", action="store_true")
    p.add_argument("--folds", type=int, default=5,
                   help="unit-level folds for cross-fitted TV-IPCW")
    p.add_argument("--fold-seed", type=int, default=20261001)
    p.add_argument("--ridge-slope", type=float, default=16.0,
                   help="slope ridge penalty of the in-sample and cross-fitted arms")
    a = p.parse_args()
    seed_tokens = []
    for token in a.seeds:
        seed_tokens.extend(part.strip() for part in str(token).split(","))
    seeds = [int(x) for x in seed_tokens if x]
    if not seeds:
        p.error("--seeds must contain at least one integer seed")
    if a.quick_check:
        a.reps = min(a.reps, 3)
        a.scenarios = ["reference", "small_n"]
    order = list(DESIGNS[a.design])
    a.scenarios = a.scenarios or sorted(order)
    if not set(a.scenarios) <= set(order):
        p.error(f"scenarios outside the {a.design} design: {sorted(set(a.scenarios) - set(order))}")
    a.out_dir.mkdir(parents=True, exist_ok=True)

    policies = {name: calibrate_policy(SCENARIOS[name], 991000 + stream_position(a.design, name)[0])
                for name in a.scenarios}
    rows, diagnostics, fold_fits, support_replicates = [], [], [], []
    diag_times = [int(round(HORIZON*q)) for q in (0.25, 0.50, 0.75, 0.90, 1.0)]

    for name in a.scenarios:
        sc = SCENARIOS[name]
        tau, lam0 = policies[name]
        print(f"{name}: {asdict(sc)} tau={tau:.4f} lambda0={lam0:.6g}")
        for seed in seeds:
            rng = np.random.default_rng(seed + 1009 * stream_position(a.design, name)[1])
            for rep in range(a.reps):
                T, hi = generate_complete(sc.N, rng, sc.update_every)
                ds, oracle_before = impose_overlay(T, hi, sc, tau, lam0, rng)
                truth = float(np.mean(np.minimum(T, HORIZON)))
                realized_c = float(np.mean(ds.event == 0))

                # Naive KM
                tg, sg, _ = km(ds.Ttil, ds.event)
                est = rmrl_from_survival(tg, sg, 0.0, HORIZON)
                rows.append(dict(scenario=name, seed=seed, replicate=rep, arm="naive_km",
                                 bias_pct=pct_bias(est, truth), realized_censor_fraction=realized_c,
                                 fit_success=1, fit_status=0, fit_method="not_applicable",
                                 fit_message="", coef_intercept="", coef_slope=""))

                # Static fitted IPCW. Small samples can exhibit separation in the
                # censoring model, so a finite unpenalized MLE need not exist. Retain
                # that event as a failed replicate instead of aborting the full
                # validation run or silently accepting diverging coefficients.
                try:
                    static = IPCWCorrectionArm("linear").fit(ds)
                    est = float(static.predict_rmrl(ds, 0.0, HORIZON)[0])
                    rows.append(dict(
                        scenario=name, seed=seed, replicate=rep, arm="ipcw_static_fitted",
                        bias_pct=pct_bias(est, truth), realized_censor_fraction=realized_c,
                        fit_success=int(static.fit_success_), fit_status=static.fit_status_,
                        fit_method=static.fit_method_, fit_message=static.fit_message_,
                        coef_intercept=static.coef_[0], coef_slope=static.coef_[1],
                    ))
                except Exception as exc:
                    rows.append(dict(
                        scenario=name, seed=seed, replicate=rep, arm="ipcw_static_fitted",
                        bias_pct="", realized_censor_fraction=realized_c,
                        fit_success=0, fit_status=-1, fit_method="failed",
                        fit_message=str(exc), coef_intercept="", coef_slope="",
                    ))

                # Unpenalized in-sample fit with a second, independent implementation.
                try:
                    tv = TimeVaryingIPCWArm().fit(ds)
                    est = float(tv.predict_rmrl(ds, 0.0, HORIZON)[0])
                    rows.append(dict(scenario=name, seed=seed, replicate=rep, arm="ipcw_tv_same_sample_unpenalized",
                                     bias_pct=pct_bias(est, truth), realized_censor_fraction=realized_c,
                                     fit_success=int(tv.fit_success_), fit_status=tv.fit_status_,
                                     fit_method=tv.fit_method_, fit_message=tv.fit_message_,
                                     coef_intercept=tv.coef_[0], coef_slope=tv.coef_[1]))
                    for d in tv.diagnostics_at_times(diag_times):
                        diagnostics.append(dict(scenario=name, seed=seed, replicate=rep,
                                                arm="ipcw_tv_same_sample_unpenalized", **d))
                except Exception as exc:
                    rows.append(dict(scenario=name, seed=seed, replicate=rep, arm="ipcw_tv_same_sample_unpenalized",
                                     bias_pct="", realized_censor_fraction=realized_c,
                                     fit_success=0, fit_status=-1, fit_method="failed",
                                     fit_message=str(exc), coef_intercept="", coef_slope=""))

                # In-sample and unit-level cross-fitted IPCW-KM.
                # Both use the same cloglog history model and ridge penalty; only
                # reuse of evaluation units in nuisance fitting differs.
                try:
                    same_before, same_fit = fit_same_sample_cumhaz(
                        ds.hi_obs, ds.event, policy_start=0, ridge_slope=a.ridge_slope
                    )
                    st, ss = weighted_product_limit(ds.Ttil, ds.event, same_before)
                    est = rmrl_from_survival(st, ss, 0.0, HORIZON)
                    rows.append(dict(
                        scenario=name, seed=seed, replicate=rep,
                        arm="ipcw_tv_same_sample_ridge",
                        bias_pct=pct_bias(est, truth), realized_censor_fraction=realized_c,
                        fit_success=int(same_fit.success), fit_status=0 if same_fit.success else -1,
                        fit_method=same_fit.method, fit_message=same_fit.message,
                        coef_intercept=same_fit.intercept, coef_slope=same_fit.slope,
                    ))
                    for d in weight_diag_from_cumhaz(ds.Ttil, same_before, diag_times):
                        diagnostics.append(dict(scenario=name, seed=seed, replicate=rep,
                                                arm="ipcw_tv_same_sample_ridge", **d))
                    support_replicates.append(dict(
                        scenario=name, seed=seed, replicate=rep, arm="ipcw_tv_same_sample_ridge",
                        realized_censor_fraction=realized_c,
                        **event_support_summary(ds.Ttil, ds.event, same_before),
                    ))
                except Exception as exc:
                    rows.append(dict(
                        scenario=name, seed=seed, replicate=rep,
                        arm="ipcw_tv_same_sample_ridge", bias_pct="",
                        realized_censor_fraction=realized_c, fit_success=0,
                        fit_status=-1, fit_method="failed", fit_message=str(exc),
                        coef_intercept="", coef_slope="",
                    ))

                fold_seed = int(a.fold_seed + 1000003 * stream_position(a.design, name)[1] + 1009 * seed + rep)
                folds = make_stratified_folds(["all"] * sc.N, n_folds=a.folds, seed=fold_seed)
                try:
                    cross_before, fits = fit_crossfit_cumhaz(
                        ds.hi_obs, ds.event, folds, policy_start=0,
                        ridge_slope=a.ridge_slope,
                    )
                    ct, cs = weighted_product_limit(ds.Ttil, ds.event, cross_before)
                    est = rmrl_from_survival(ct, cs, 0.0, HORIZON)
                    rows.append(dict(
                        scenario=name, seed=seed, replicate=rep,
                        arm="ipcw_tv_crossfit_ridge",
                        bias_pct=pct_bias(est, truth), realized_censor_fraction=realized_c,
                        fit_success=1, fit_status=0, fit_method="whole_unit_crossfit",
                        fit_message="", coef_intercept="", coef_slope="",
                    ))
                    for fold_value, fit in zip(sorted(np.unique(folds)), fits):
                        test = np.flatnonzero(folds == fold_value)
                        train = np.flatnonzero(folds != fold_value)
                        fold_fits.append(dict(
                            scenario=name, seed=seed, replicate=rep,
                            fold=int(fold_value), fold_seed=fold_seed,
                            n_train_units=int(len(train)), n_test_units=int(len(test)),
                            n_train_censor_events=int(np.sum(ds.event[train] == 0)),
                            n_test_censor_events=int(np.sum(ds.event[test] == 0)),
                            fit_success=int(fit.success), fit_method=fit.method,
                            fit_message=fit.message, coef_intercept=fit.intercept,
                            coef_slope=fit.slope, ridge_slope=float(a.ridge_slope),
                        ))
                    for d in weight_diag_from_cumhaz(ds.Ttil, cross_before, diag_times):
                        diagnostics.append(dict(scenario=name, seed=seed, replicate=rep,
                                                arm="ipcw_tv_crossfit_ridge", **d))
                    support_replicates.append(dict(
                        scenario=name, seed=seed, replicate=rep, arm="ipcw_tv_crossfit_ridge",
                        realized_censor_fraction=realized_c,
                        **event_support_summary(ds.Ttil, ds.event, cross_before),
                    ))
                except Exception as exc:
                    rows.append(dict(
                        scenario=name, seed=seed, replicate=rep,
                        arm="ipcw_tv_crossfit_ridge", bias_pct="",
                        realized_censor_fraction=realized_c, fit_success=0,
                        fit_status=-1, fit_method="failed", fit_message=str(exc),
                        coef_intercept="", coef_slope="",
                    ))

                # Oracle time-varying IPCW
                ot, os = weighted_km_from_cumhaz(ds.Ttil, ds.event, oracle_before)
                est = rmrl_from_survival(ot, os, 0.0, HORIZON)
                rows.append(dict(scenario=name, seed=seed, replicate=rep, arm="ipcw_tv_oracle",
                                 bias_pct=pct_bias(est, truth), realized_censor_fraction=realized_c,
                                 fit_success=1, fit_status=0, fit_method="known_DGP",
                                 fit_message="", coef_intercept=math.log(lam0), coef_slope=sc.beta))
                for d in weight_diag_from_cumhaz(ds.Ttil, oracle_before, diag_times):
                    diagnostics.append(dict(scenario=name, seed=seed, replicate=rep,
                                            arm="ipcw_tv_oracle", **d))
                support_replicates.append(dict(
                    scenario=name, seed=seed, replicate=rep, arm="ipcw_tv_oracle",
                    realized_censor_fraction=realized_c,
                    **event_support_summary(ds.Ttil, ds.event, oracle_before),
                ))

    raw_path = a.out_dir / "replicates.csv"
    with raw_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    summary = summarize(rows, ["scenario", "arm"])
    summary_path = a.out_dir / "estimator_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader(); w.writerows(summary)

    diag_path = a.out_dir / "weight_diagnostics.csv"
    with diag_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(diagnostics[0]))
        w.writeheader(); w.writerows(diagnostics)

    fold_path = a.out_dir / "crossfit_fold_fits.csv"
    with fold_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fold_fits[0]))
        w.writeheader(); w.writerows(fold_fits)

    support_rep_path = a.out_dir / "event_support_replicates.csv"
    with support_rep_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(support_replicates[0]))
        w.writeheader(); w.writerows(support_replicates)
    support_summary_rows = summarize_support(support_replicates)
    support_summary_path = a.out_dir / "event_support_summary.csv"
    with support_summary_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(support_summary_rows[0]))
        w.writeheader(); w.writerows(support_summary_rows)

    design_path = a.out_dir / "design.csv"
    with design_path.open("w", newline="", encoding="utf-8") as f:
        fields = list(asdict(next(iter(SCENARIOS.values())))) + ["tau", "lambda0", "H", "calibration_n", "calibration_seed", "replicate_seed_offset", "n_seeds", "reps_per_seed", "crossfit_folds", "crossfit_fold_seed_base", "ridge_slope", "positivity_interpretation"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for name in a.scenarios:
            row = asdict(SCENARIOS[name]); row.update(tau=policies[name][0], lambda0=policies[name][1],
                                                       H=HORIZON, calibration_n=10000,
                                                       calibration_seed=991000 + stream_position(a.design, name)[0],
                                                       replicate_seed_offset=1009 * stream_position(a.design, name)[1],
                                                       n_seeds=len(seeds), reps_per_seed=a.reps,
                                                       crossfit_folds=a.folds,
                                                       crossfit_fold_seed_base=a.fold_seed,
                                                       ridge_slope=a.ridge_slope,
                                                       positivity_interpretation="structural positivity under finite cloglog hazard; event-time diagnostics quantify practical/near-positivity")
            w.writerow(row)

    print(f"wrote {raw_path}")
    print(f"wrote {summary_path}")
    print(f"wrote {diag_path}")
    print(f"wrote {fold_path}")
    print(f"wrote {support_rep_path}")
    print(f"wrote {support_summary_path}")
    print(f"wrote {design_path}")


if __name__ == "__main__":
    main()
