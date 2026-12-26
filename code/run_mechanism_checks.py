#!/usr/bin/env python3
"""Origin of known-weight bias, scaling with sample size, and benchmarks (Section S6, Tables S13, S20, S21, S29, and S35;
Table 3; naive and known-weight columns of Table S22).

Reads results/derived_trajectories.npz and results/matr_primary/ (no raw data) and writes
results/mechanism_checks/.

Parts
  mech    MATR: risk-set size and censoring odds of failing cells at H_0 and at three common
          relative horizons, copies of each cell with unchanged censoring probabilities (20,000
          known-weight replications per row), the plug-in ratio-bias correction, and the hazard bias
          and contribution of each failure time (200,000 replications, seed [20261224, 3, 0, batch]).
  scale   Simulation Study 1: known-weight bias against N in the reference and severe settings.
  wiener  Simulation Study 2 on the same samples at the median and at 0.88 t_0.9.
  infer   Simulation Study 1: the runs of simulation_inference.py with complete-data benchmarks
          and the ratio of bootstrap to empirical standard error.
  paired  MATR: 2,000 paired replications (the first 200 are those of Table S9, seed 20261002)
          and slopes and weights of held-out cells.
  boot    MATR: outer cell bootstrap for in-sample IPCW-KM without a penalty.
  eol     End-of-life thresholds: naive and known-weight rows from results/matr_horizon_eol/.

Usage:
    python code/run_mechanism_checks.py                 # all parts, about 50 min on 2 cores
    python code/run_mechanism_checks.py --part mech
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import first_passage_simulation as fp  # noqa: E402
import matr_baseline_policy_checks as mc  # noqa: E402
import simulation_inference as rs  # noqa: E402
import simulation_supplement as sim  # noqa: E402
from src._survival import km, rmrl_from_survival  # noqa: E402
from src.matr_ipcw import (  # noqa: E402
    calibrate_lambda0, fit_cloglog_fast, fit_same_sample_cumhaz, fitted_cumhaz_before,
    overlay_from_uniforms, person_period, unit_equal_iqr_scale, unit_equal_quantile, weighted_product_limit,
)

BATCHES = mc.BATCHES
RUN_IN = mc.RUN_IN
SEEDS = dict(mech=20261601, scale=20261602, wiener=20261603, infer=20261604, boot=20261606)
COMMON_REL = (0.587, 0.716, 0.925)


def mcse(x):
    x = np.asarray(x, float)
    return float(x.std(ddof=1) / math.sqrt(len(x)))


# --------------------------------------------------------------------------- MATR, known weights
def event_design(D, b, H):
    """Lifetimes, failure times up to H, and exact cumulative censoring hazard before each."""
    ix = D["idx"][b]
    T = D["life"][ix].astype(int)
    ev = np.unique(T[T <= H])
    A = np.full((len(T), len(ev)), np.nan)
    for i, g in enumerate(ix):
        z = D["z"][g]
        mu = D["lam"][b] * np.exp(mc.BETA * (z - D["tau"]))
        before = np.zeros(len(z) + 1)
        before[RUN_IN + 2:] = np.cumsum(mu[RUN_IN:-1])
        on = T[i] >= ev
        A[i, on] = before[ev[on]]
    return T, ev, A


def area(S, ev, H):
    w = np.diff(np.r_[0.0, ev, H])
    return w[0] + (S * w[1:]).sum(-1)


def rmst_contributions(lam_hat, lam, ev, H):
    """Exact split of RMST(lam_hat) - RMST(lam) over failure times (telescoping product).

    prod(1-lam_hat) - prod(1-lam) = sum_j prod_{i<j}(1-lam_hat_i) (lam_j-lam_hat_j) prod_{i>j}(1-lam_i),
    so the column sums reproduce the RMST error of every replication exactly.
    """
    w = np.diff(np.r_[np.asarray(ev, float), H])
    tail = np.zeros(len(ev))
    acc = 0.0
    for j in range(len(ev) - 1, -1, -1):
        acc = w[j] + ((1 - lam[j + 1]) * acc if j + 1 < len(ev) else 0.0)
        tail[j] = acc
    before = np.concatenate([np.ones(lam_hat.shape[:-1] + (1,)), np.cumprod(1 - lam_hat, -1)[..., :-1]], -1)
    return before * (lam - lam_hat) * tail


def known_weight_mc(T, ev, A, H, R, rng, copies=1, correct=False, hazards=False):
    """Percentage errors of naive and known-weight KM over R exact-law censoring replications.

    C >= u has probability exp(-A(u)), so one unit exponential per cell reproduces the
    discrete policy exactly at the failure times.
    """
    T = np.tile(T, copies)
    A = np.tile(A, (copies, 1))
    risk = ~np.isnan(A)
    A0 = np.where(risk, A, 0.0)
    W = np.exp(A0)
    F = T[:, None] == ev
    mu = np.minimum(T, H).mean()
    out, hz = [], []
    for s in range(0, R, 1000):
        r = min(1000, R - s)
        E = rng.exponential(size=(r, len(T)))[:, :, None]
        obs = (A0[None] < E) & risk[None]

        def lam(num, den):
            return np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)

        Dk, Kk = np.einsum("rnj,nj->rj", obs, W * F), np.einsum("rnj,nj->rj", obs, W * risk)
        ln, lk = lam((obs & F).sum(1), obs.sum(1)), lam(Dk, Kk)
        cols = [area(np.cumprod(1 - ln, -1), ev, H), area(np.cumprod(1 - lk, -1), ev, H)]
        if correct:
            vr = np.einsum("rnj,nj->rj", obs, W * (W - 1) * risk)
            vf = np.einsum("rnj,nj->rj", obs, W * (W - 1) * F)
            with np.errstate(all="ignore"):
                dl = np.where(Kk > 0, -vf / Kk**2 + Dk * vr / Kk**3, 0.0)
            cols.append(area(np.cumprod(np.clip(1 - lk + dl, 0, 1), -1), ev, H))
        if hazards:
            hz.append(lk)
        out.append(np.stack(cols, -1))
    e = 100 * (np.concatenate(out) / mu - 1)
    return (e, np.concatenate(hz)) if hazards else e


def part_mech(D, out, R=20000, **_):
    rng = np.random.default_rng(SEEDS["mech"])
    rows, evrows, rep, cor, infl = [], [], [], [], []
    for b in BATCHES:
        t9 = float(np.quantile(D["life"][D["idx"][b]], 0.9))
        for lab, H in [("H0", D["H"][b])] + [(f"{x:.3f}", x * t9) for x in COMMON_REL]:
            T, ev, A = event_design(D, b, H)
            risk = ~np.isnan(A)
            eta = np.expm1(np.where(risk, A, 0.0))
            F = T[:, None] == ev
            k, d = risk.sum(0), F.sum(0)
            er, ef = (eta * risk).sum(0) / k, (eta * F).sum(0) / d
            e, hz = known_weight_mc(T, ev, A, H, R, rng, hazards=True)
            rows.append(dict(
                batch=b, horizon=lab, H=H, H_over_t90=H / t9, N=len(T), failures_to_H=int(d.sum()),
                risk_set_last_failure=int(k[-1]), mean_odds_failing=float((ef * d).sum() / d.sum()),
                mean_odds_at_risk=float((er * d).sum() / d.sum()), max_weight=float(np.exp(np.nanmax(A))),
                naive=e[:, 0].mean(), naive_mcse=mcse(e[:, 0]), known=e[:, 1].mean(), known_mcse=mcse(e[:, 1]),
                share_of_naive=e[:, 1].mean() / e[:, 0].mean()))
            if lab == "H0":
                # attribution: 200,000 replications of its own, because rare draws dominate the contributions;
                # the draws are those of the moderate policy (beta = 1) in run_large_censoring_odds.py, so Tables S13 and S14 agree
                ea, hz = known_weight_mc(T, ev, A, H, 10 * R, np.random.default_rng([20261224, 3, 0, BATCHES.index(b)]), hazards=True)
                bias = hz.mean(0) - d / k
                cb = 100 * rmst_contributions(hz, d / k, ev, H) / np.minimum(T, H).mean()
                assert np.allclose(cb.sum(1), ea[:, 1], atol=1e-8)
                contrib, contrib_se = cb.mean(0), cb.std(0, ddof=1) / math.sqrt(len(cb))
                for j, u in enumerate(ev):
                    evrows.append(dict(batch=b, failure_time=int(u), risk_set=int(k[j]), failures=int(d[j]),
                                       odds_failing=ef[j], odds_at_risk=er[j], hazard=d[j] / k[j],
                                       hazard_bias=bias[j], rmst_contribution_pct=contrib[j],
                                       contribution_mcse=contrib_se[j], share=contrib[j] / contrib.sum()))
        T, ev, A = event_design(D, b, D["H"][b])
        for m in (1, 2, 4, 8, 16):
            e = known_weight_mc(T, ev, A, D["H"][b], R, rng, copies=m)
            rep.append(dict(batch=b, copies=m, N=m * len(T), naive=e[:, 0].mean(), known=e[:, 1].mean(),
                            known_mcse=mcse(e[:, 1])))
        # influence: drop the two cells whose failures contribute most, keeping policy and horizon fixed
        g = sorted((r for r in evrows if r["batch"] == b), key=lambda r: -r["rmst_contribution_pct"])[:2]
        top = [r["failure_time"] for r in g]
        keep = ~np.isin(T, top)
        ev2 = np.unique(T[keep & (T <= D["H"][b])])
        e = known_weight_mc(T[keep], ev2, A[keep][:, np.isin(ev, ev2)], D["H"][b], R, rng)
        infl.append(dict(batch=b, dropped="; ".join(np.asarray(D["ids"])[D["idx"][b]][~keep]), dropped_failure_times="; ".join(map(str, top)),
                         joint_share=sum(r["share"] for r in g), N=int(keep.sum()), naive=e[:, 0].mean(), naive_mcse=mcse(e[:, 0]),
                         known=e[:, 1].mean(), known_mcse=mcse(e[:, 1])))
        e = known_weight_mc(T, ev, A, D["H"][b], R, rng, correct=True)
        cor.append(dict(batch=b, known=e[:, 1].mean(), known_mcse=mcse(e[:, 1]), known_mape=np.abs(e[:, 1]).mean(),
                        corrected=e[:, 2].mean(), corrected_mcse=mcse(e[:, 2]), corrected_mape=np.abs(e[:, 2]).mean()))
    for name, r in (("matr_riskset_vs_odds", rows), ("matr_event_contributions", evrows),
                    ("matr_cell_replication", rep), ("matr_plugin_correction", cor), ("matr_influence", infl)):
        save(out, name, r)


# --------------------------------------------------------------------------- Simulation Study 1
def _scale_worker(a):
    name, N, beta, tgt, cohorts, draws, seed = a
    rng = np.random.default_rng([seed, N, int(10 * beta), int(100 * tgt)])
    tau, lam0 = sim.calibrate(beta, tgt)
    kn, nv, nmin = [], [], []
    for _ in range(cohorts):
        T, h = sim.gen(N, rng)
        mu = np.minimum(T, sim.H).mean()
        x, y = [], []
        for _ in range(draws):
            Tt, Dl, Lam, _C = sim.policy(T, h, beta, tau, lam0, rng)
            y.append(100 * (sim.wkm(Tt, Dl, Lam) / mu - 1))
            x.append(100 * (sim.wkm(Tt, Dl) / mu - 1))
        kn.append(np.mean(y))
        nv.append(np.mean(x))
        nmin.append((T >= sim.H).sum())
    return dict(setting=name, N=N, beta=beta, target=tgt, cohorts=cohorts, draws=draws, naive=np.mean(nv),
                known=np.mean(kn), known_mcse=mcse(kn), median_complete_risk_set_at_H=float(np.median(nmin)))


def _origin_worker(a):
    """Share of the known-weight bias that arises while at least half / a quarter of the cohort is at risk."""
    name, N, beta, tgt, cohorts, draws, seed = a
    rng = np.random.default_rng([seed, 9, N, int(10 * beta), int(100 * tgt)])
    tau, lam0 = sim.calibrate(beta, tgt)
    us = sim.US
    acc = np.zeros(3)
    for _ in range(cohorts):
        T, h = sim.gen(N, rng)
        mu = np.minimum(T, sim.H).mean()
        risk, F = T[:, None] >= us, T[:, None] == us
        k = risk.sum(0)
        lam = np.where(k > 0, F.sum(0) / np.maximum(k, 1), 0.0)
        for _ in range(draws):
            Tt, Dl, Lam, _C = sim.policy(T, h, beta, tau, lam0, rng)
            S, _e = rs.wkm_curve(Tt, Dl, Lam)
            prev = np.r_[1.0, S[:-1]]
            lh = np.where(prev > 0, 1 - S / np.where(prev > 0, prev, 1.0), 0.0)
            c = rmst_contributions(lh, lam, us, float(sim.H)) * 100 / mu
            acc += [c.sum(), c[k >= N / 2].sum(), c[k >= N / 4].sum()]
    acc /= cohorts * draws
    return dict(setting=name, N=N, beta=beta, target=tgt, known=acc[0], share_risk_set_ge_half=acc[1] / acc[0],
                share_risk_set_ge_quarter=acc[2] / acc[0])


def part_scale(D, out, workers=2, **_):
    s = SEEDS["scale"]
    tasks = [("reference", n, 1.0, 0.4, c, 10, s) for n, c in ((15, 2000), (25, 2000), (50, 1500), (100, 1000), (200, 600), (400, 300))]
    tasks += [("severe", n, 3.0, 0.8, c, 10, s) for n, c in ((25, 2000), (50, 1500), (100, 1000), (200, 600), (400, 300), (800, 200))]
    with ProcessPoolExecutor(workers) as ex:
        save(out, "sim1_bias_vs_N", list(ex.map(_scale_worker, tasks)))
        o = [("reference", 100, 1.0, 0.4), ("small", 15, 1.0, 0.4), ("heavy", 100, 1.0, 0.8), ("steep", 100, 3.0, 0.4),
             ("severe", 50, 3.0, 0.8), ("severe", 25, 3.0, 0.8)]
        save(out, "sim1_bias_origin", list(ex.map(_origin_worker, [(*t, 1500, 10, s) for t in o])))


def _infer_worker(a):
    row = rs._inference_worker(a)
    name, N, *_r, seed_run, B, S0, mu0, ratios = a
    T, _h = sim.gen(N, np.random.default_rng(seed_run))  # same cohort as the archived run
    S, est = rs.wkm_curve(T, np.ones(N, int))
    rng = np.random.default_rng([SEEDS["infer"], seed_run])
    x = np.minimum(T, sim.H).astype(float)
    bs = x[rng.integers(0, N, (B, N))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    sd = bs.std(ddof=1)
    row.update(est_complete=est, complete_cov_pct=float(lo <= mu0 <= hi), complete_cov_norm=float(abs(est - mu0) <= 1.96 * sd),
               complete_width_pct=float(hi - lo), complete_boot_sd=sd)
    for r in ratios:
        ah, _g = rs.optimal_age_replacement(S, r)
        _a0, g0 = rs.optimal_age_replacement(S0, r)
        row[f"regret_pct_complete_r{r}"] = 100 * (rs.eval_true_cost_rate(S0, ah, r) / g0 - 1)
    return row


def part_infer(D, out, workers=2, **_):
    from scipy.stats import norm
    S0, mu0 = rs.exact_population_survival()
    rows = []
    for name, N, beta, tgt, base in [("reference_N100_40_b1", 100, 1.0, 0.40, 20261501), ("N100_80_b1", 100, 1.0, 0.80, 20261502),
                                     ("N100_40_b3", 100, 3.0, 0.40, 20261503), ("N25_80_b3", 25, 3.0, 0.80, 20261504)]:
        tau, lam0 = sim.calibrate(beta, tgt)
        tasks = [(name, N, beta, tgt, tau, lam0, base * 1000 + r, 250, S0, mu0, (3, 5, 10)) for r in range(300)]
        with ProcessPoolExecutor(workers) as ex:
            g = pd.DataFrame(list(ex.map(_infer_worker, tasks, chunksize=10)))
        for tag in ("complete", "naive", "known", "in0"):
            e = g[f"est_{tag}"] - mu0
            sd = e.std(ddof=1)
            q = e.mean() / sd
            rows.append(dict(scenario=name, estimator=tag, bias_pct=100 * e.mean() / mu0, sd_pct=100 * sd / mu0, bias_over_sd=q,
                             boot_se_over_sd=g[f"{tag}_boot_sd"].mean() / sd, cov_pct=100 * g[f"{tag}_cov_pct"].mean(),
                             cov_norm=100 * g[f"{tag}_cov_norm"].mean(),
                             bias_only_cov=100 * (norm.cdf(1.96 - q) - norm.cdf(-1.96 - q)),
                             **{f"regret_r{r}": g[f"regret_pct_{tag}_r{r}"].mean() for r in (3, 5, 10)}))
    save(out, "sim1_inference_benchmarks", rows)
    a = pd.read_csv(out.parent / "simulation_inference" / "sim1_bootstrap_ci_coverage.csv").set_index(["scenario", "estimator"])
    n = pd.DataFrame(rows).set_index(["scenario", "estimator"])
    c = n.join(a, how="inner", rsuffix="_arch")
    print("max |difference| from simulation_inference.py, coverage (percentile, normal):", (c.cov_pct - c.cov95_pct).abs().max().round(2),
          (c.cov_norm - c.cov95_norm).abs().max().round(2), flush=True)


# --------------------------------------------------------------------------- Simulation Study 2
WIENER = {
    "Reference ($\\beta=4$, 40\\%)": fp.SCENARIOS["fp_reference"],
    "Wider drift spread": fp.SCENARIOS["fp_heterogeneous"],
    "60\\% replacement": fp.SCENARIOS["fp_heavy"],
    "80\\%, wider drift spread": fp.SCENARIOS["fp_heavy_heterogeneous"],
    "$N=25$": fp.SCENARIOS["fp_small"],
    "$N=25$, 80\\%, wider drift spread": fp.Scenario("fp_small_heavy_heterogeneous", n=25, target=0.80, drift_sd=0.50),
}


def _wiener_worker(a):
    j, name, r = a
    sc = WIENER[name]
    rng = np.random.default_rng([SEEDS["wiener"], j, r])
    paths, life = fp.first_passage_cohort(sc.n, rng, sc.sigma_w, sc.drift_sd)
    scale = unit_equal_iqr_scale([p[:-1] for p in paths])
    z = [p / scale for p in paths]
    tau = unit_equal_quantile([q[:-1] for q in z], 0.70)
    lam = calibrate_lambda0(z, sc.beta, tau, sc.target, policy_start=0)
    tt, ev, obs, orc = overlay_from_uniforms(z, sc.beta, tau, lam, [rng.random(len(p)) for p in z], policy_start=0)
    x, y = person_period(obs, ev, np.arange(sc.n), policy_start=0)
    f = fit_cloglog_fast(x, y, ridge_slope=0.0)
    cin = [fitted_cumhaz_before(o, f.intercept, f.slope, policy_start=0) for o in obs]
    g0, s0, _ = km(tt, ev)
    curves = {"naive": (g0, s0), "known": weighted_product_limit(tt, ev, orc), "in0": weighted_product_limit(tt, ev, cin)}
    t9 = np.quantile(life, 0.9)
    row = dict(scenario=name, replicate=r, fit_ok=bool(f.success))
    for tag, H in (("median", float(np.median(life))), ("late", 0.88 * t9)):
        mu = np.minimum(life, H).mean()
        row[f"rel_{tag}"] = H / t9
        for k, (g, s) in curves.items():
            row[f"{k}_{tag}"] = 100 * (float(rmrl_from_survival(g, s, 0.0, H)) / mu - 1)
    return row


def part_wiener(D, out, workers=2, R=1000, **_):
    tasks = [(j, n, r) for j, n in enumerate(WIENER) for r in range(R)]
    with ProcessPoolExecutor(workers) as ex:
        df = pd.DataFrame(list(ex.map(_wiener_worker, tasks, chunksize=50)))
    df.to_csv(out / "sim2_late_horizon_replicates.csv", index=False)
    rows = []
    for n, g in df.groupby("scenario", sort=False):
        for tag in ("median", "late"):
            rows.append(dict(scenario=n, horizon=tag, H_over_t90=g[f"rel_{tag}"].mean(), fits_ok=int(g.fit_ok.sum()), runs=len(g),
                             **{f"{k}{s}": fn(g[f"{k}_{tag}"]) for k in ("naive", "known", "in0")
                                for s, fn in (("", np.mean), ("_mcse", mcse))},
                             share_of_naive=g[f"known_{tag}"].mean() / g[f"naive_{tag}"].mean()))
    save(out, "sim2_late_horizon", rows)


# --------------------------------------------------------------------------- MATR, fitted weights
def _light(D):
    return {b: dict(z=[D["z"][i] for i in D["idx"][b]], folds=D["folds"][D["idx"][b]], H=D["H"][b], truth=D["truth"][b],
                    lam=D["lam"][b], tau=D["tau"], life=D["life"][D["idx"][b]]) for b in BATCHES}


_L = None


def _init(L):
    global _L
    _L = L


def _rmst(tt, ev, cum, H, cap=None):
    g, s = weighted_product_limit(tt, ev, cum, weight_cap=cap)
    return float(rmrl_from_survival(g, s, 0.0, H))


def _paired_worker(a):
    rep, U = a
    rows = []
    for b in BATCHES:
        L = _L[b]
        tt, ev, obs, orc = overlay_from_uniforms(L["z"], mc.BETA, L["tau"], L["lam"], U[b], policy_start=RUN_IN)
        n, H, mu = len(tt), L["H"], L["truth"]
        cin, fin = fit_same_sample_cumhaz(obs, ev, policy_start=RUN_IN, ridge_slope=0.0)
        c0, c16, sl = [None] * n, [None] * n, np.zeros(n)
        for f in np.unique(L["folds"]):
            x, y = person_period(obs, ev, np.flatnonzero(L["folds"] != f), policy_start=RUN_IN)
            f0, f16 = fit_cloglog_fast(x, y, ridge_slope=0.0), fit_cloglog_fast(x, y, ridge_slope=16.0)
            for i in np.flatnonzero(L["folds"] == f):
                c0[i] = fitted_cumhaz_before(obs[i], f0.intercept, f0.slope, policy_start=RUN_IN)
                c16[i] = fitted_cumhaz_before(obs[i], f16.intercept, f16.slope, policy_start=RUN_IN)
                sl[i] = f0.slope
        g0, s0, _ = km(tt, ev)
        est = dict(naive=float(rmrl_from_survival(g0, s0, 0.0, H)), known=_rmst(tt, ev, orc, H), in0=_rmst(tt, ev, cin, H),
                   cf0=_rmst(tt, ev, c0, H), cf0_cap10=_rmst(tt, ev, c0, H, 10.0), cf16=_rmst(tt, ev, c16, H))
        # largest held-out weight at an observed failure time, and the same unit's in-sample weight
        best = (-np.inf, -1, 0)
        for u in np.unique(tt[(ev == 1) & (tt <= H)]).astype(int):
            for i in np.flatnonzero(tt >= u):
                v = c0[i][min(u, len(c0[i]) - 1)]
                if v > best[0]:
                    best = (float(v), int(i), int(u))
        v, i, u = best
        rows.append(dict(replicate=rep, batch=b, **{k: 100 * (x / mu - 1) for k, x in est.items()}, logw_cf=v,
                         logw_in=float(cin[i][min(u, len(cin[i]) - 1)]), logw_known=float(orc[i][min(u, len(orc[i]) - 1)]),
                         slope_cf=sl[i], slope_in=float(fin.slope), unit_fails_at_u=bool(ev[i] == 1 and int(tt[i]) == u)))
    return rows


def part_paired(D, out, workers=2, R=2000, **_):
    rng = np.random.default_rng(mc.MAIN_SEED)

    def tasks():
        for rep in range(R):
            U = [rng.random(max(len(p) - 1, 0)) for p in D["z"]]
            yield rep, {b: [U[i] for i in D["idx"][b]] for b in BATCHES}

    rows = []
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(_light(D),)) as ex:
        it = tasks()
        while True:
            chunk = [t for _, t in zip(range(100), it)]
            if not chunk:
                break
            for r in ex.map(_paired_worker, chunk):
                rows.extend(r)
    df = pd.DataFrame(rows)
    df.to_csv(out / "matr_paired_2000_replicates.csv", index=False)
    arms = ["naive", "known", "in0", "cf0", "cf0_cap10", "cf16"]
    res = []
    for lab, sub in (("first 200", df[df.replicate < 200]), (f"all {R}", df)):
        for b in BATCHES:
            g = sub[sub.batch == b]
            for a in arms:
                dk = g[a] - g.known
                res.append(dict(replications=lab, batch=b, arm=a, bias=g[a].mean(), mcse=mcse(g[a]), mape=g[a].abs().mean(),
                                minus_known=dk.mean(), minus_known_mcse=mcse(dk)))
    save(out, "matr_paired_2000", res)
    w = []
    for b in BATCHES:
        g = df[(df.batch == b) & (df.logw_cf > math.log(10))]
        w.append(dict(batch=b, replications=len(g), failing_unit_share=g.unit_fails_at_u.mean(),
                      heldout_slope_steeper_share=(g.slope_cf > g.slope_in).mean(), median_slope_heldout=g.slope_cf.median(),
                      median_slope_insample=g.slope_in.median(), median_weight_heldout=math.exp(g.logw_cf.median()),
                      median_weight_insample=math.exp(g.logw_in.median()), median_weight_known=math.exp(g.logw_known.median())))
    save(out, "matr_heldout_slope_check", w)


def _boot_worker(a):
    o, b, inner = a
    L = _L[b]
    n = len(L["z"])
    rng = np.random.default_rng([SEEDS["boot"], o, BATCHES.index(b)])
    pick = rng.integers(0, n, n)
    z = [L["z"][i] for i in pick]
    life = L["life"][pick]
    H = float(np.median(life))
    mu = float(np.minimum(life, H).mean())
    lam = calibrate_lambda0(z, mc.BETA, L["tau"], 0.40, policy_start=RUN_IN)
    E = np.empty((inner, 3))
    for r in range(inner):
        tt, ev, obs, orc = overlay_from_uniforms(z, mc.BETA, L["tau"], lam, [rng.random(len(p)) for p in z], policy_start=RUN_IN)
        cin, _f = fit_same_sample_cumhaz(obs, ev, policy_start=RUN_IN, ridge_slope=0.0)
        g0, s0, _ = km(tt, ev)
        E[r] = [100 * (v / mu - 1) for v in (float(rmrl_from_survival(g0, s0, 0.0, H)), _rmst(tt, ev, orc, H), _rmst(tt, ev, cin, H))]
    x = np.column_stack([E[:, 2], E[:, 2] - E[:, 0], np.abs(E[:, 2]) - np.abs(E[:, 0]), E[:, 1]])
    return dict(outer=o, batch=b, **{f"m{j}": x[:, j].mean() for j in range(4)}, **{f"v{j}": x[:, j].var(ddof=1) for j in range(4)})


def part_boot(D, out, workers=2, outer=1000, inner=16, **_):
    tasks = [(o, b, inner) for o in range(outer) for b in BATCHES]
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(_light(D),)) as ex:
        df = pd.DataFrame(list(ex.map(_boot_worker, tasks, chunksize=6)))
    df.to_csv(out / "matr_insample_bootstrap_resamples.csv", index=False)
    names = ("in-sample bias", "in-sample minus naive", "change in absolute error", "known-weight bias")
    rows = []
    for b in BATCHES:
        g = df[df.batch == b]
        for j, nme in enumerate(names):
            v = g[f"m{j}"].var(ddof=1)
            iv = g[f"v{j}"].mean() / inner
            sd = math.sqrt(max(v - iv, 0))
            m = g[f"m{j}"].mean()
            rows.append(dict(batch=b, statistic=nme, mean=m, sd_boot=sd, inner_share=min(iv / v, 1), lo=m - 1.96 * sd, hi=m + 1.96 * sd))
    save(out, "matr_insample_bootstrap", rows)


def part_eol(D, out, **_):
    p = out.parent / "matr_horizon_eol" / "eol_summary.csv"
    d = pd.read_csv(p, encoding="utf-8-sig")
    d = d[d.horizon_mode == "adaptive_batch_median"].pivot_table(index=["EOL_fraction", "batch"], columns="estimator", values=["mean", "mcse"])
    d.columns = [f"{e}_{s}" for s, e in d.columns]
    save(out, "matr_eol_with_known_weights", d.reset_index().to_dict("records"))


def save(out, name, rows):
    df = pd.DataFrame(rows)
    df.to_csv(out / f"{name}.csv", index=False)
    print(f"\n== {name}\n" + df.round(3).to_string(index=False), flush=True)


PARTS = dict(mech=part_mech, scale=part_scale, wiener=part_wiener, infer=part_infer, paired=part_paired, boot=part_boot, eol=part_eol)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=HERE.parent)
    ap.add_argument("--part", nargs="+", choices=list(PARTS), default=list(PARTS))
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    root = a.root.resolve()
    out = root / "results" / "mechanism_checks"
    out.mkdir(parents=True, exist_ok=True)
    D = mc.load_matr_design(root / "results" / "derived_trajectories.npz", root)
    for p in a.part:
        t0 = time.time()
        PARTS[p](D, out, workers=a.workers)
        print(f"[{p}: {time.time() - t0:.0f} s]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
