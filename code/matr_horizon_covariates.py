#!/usr/bin/env python3
"""Matched relative horizons in June 2017 and covariate omission (Table 5, Figure 3A-B, Table S30 Panel A).

All parts use the replications of matr_estimators.py (seed 20261002), so every arm is paired
with Table 4.

Parts
-----
horizon   June 2017 at horizons matched to the ratio H/t_0.9 of each batch. Arms: naive KM,
          known-weight IPCW-KM and IPCW-HT, cross-fitted cloglog with ridge 0 and 16.
          --R-horizon replications (default 500); the first 200 are the paired replications.
known     Naive and known-weight estimators at the same horizons from --R-known replications
          (default 20,000) with the random stream of the known-weight part of
          matr_estimators.py, so the value at H = 481 reproduces that file.
audit     All batches, 200 replications, cross-fitted ridge 0: the censoring-model error and,
          at the failure time with the largest fitted log weight, that log weight, whether the
          unit fails there, and the weighted hazard increment (extreme_weight_audit.csv).
omission  All batches at H_0, 200 replications. Censoring-model covariates: IR (the replacement
          covariate), Tmax (IR omitted), IR + Tmax; ridge 0 and 16 on the slopes, intercept
          unpenalized. The imposed policy acts on IR in every arm.

Usage (about 25 min in all):
    python code/matr_horizon_covariates.py --npz results/derived_trajectories.npz --root . --out results/matr_horizon_covariates
    python code/matr_horizon_covariates.py ... --part horizon      (or known, omission, audit, all)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import matr_estimators as mu  # noqa: E402
from src import covariate_model as cm  # noqa: E402
from src._survival import km, rmrl_from_survival  # noqa: E402
from src.matr_ipcw import (  # noqa: E402
    ht_ipcw_rmst, overlay_from_uniforms, standardize_policy_paths, weighted_product_limit,
)

RUN_IN = mu.RUN_IN
BETA = mu.BETA
JUNE = "MATR-06-30"
RIDGES = (0.0, 16.0)
SIGNALS = ("IR", "Tmax", "IR+Tmax")


# ------------------------------------------------------------------ helpers
def matched_horizons(D):
    """Horizons for June matched to each batch's H / q90 ratio."""
    q90 = {b: float(np.quantile(D["life"][D["idx"][b]], 0.90)) for b in mu.BATCHES}
    ratio = {b: D["H"][b] / q90[b] for b in mu.BATCHES}
    lifej = D["life"][D["idx"][JUNE]]
    out = []
    for b in mu.BATCHES:
        h = ratio[b] * q90[JUNE]
        out.append(dict(matched_to=b, H_over_q90=ratio[b], H=h,
                        truth=float(np.mean(np.minimum(lifej, h)))))
    return out


def pct(v, truth):
    return 100.0 * (v - truth) / truth


def censor_rows(paths, times, events, indices):
    """Censoring person-period rows of src.matr_aipw.build_training_rows (censor part only)."""
    X, y = [], []
    for i in indices:
        p = np.asarray(paths[i], float)
        L = int(round(times[i]))
        if len(p) != L:
            raise ValueError("observed path length/time mismatch")
        last_c = L - 1 if events[i] == 0 else L - 2
        for j in range(RUN_IN, last_c + 1):
            X.append(cm.censor_features(p, j))
            y.append(1.0 if (events[i] == 0 and j == L - 1) else 0.0)
    return np.asarray(X, float), np.asarray(y, float)


def crossfit_multi(paths, times, events, folds, rho):
    out = [None] * len(paths)
    coefs = []
    for f in np.unique(folds):
        train = np.flatnonzero(folds != f)
        X, y = censor_rows(paths, times, events, train)
        mask = np.ones(X.shape[1])
        mask[0] = 0.0
        fit = cm.fit_binary(X, y, link="cloglog", ridge=rho, penalty_mask=mask)
        if not fit.success:
            raise RuntimeError(f"censoring fit failed (ridge {rho}): {fit.message}")
        coefs.append(fit.coef)
        for i in np.flatnonzero(folds == f):
            out[i] = cm.censor_cumhaz_before(paths[i], fit, RUN_IN)
    return out, np.mean(coefs, axis=0)


def max_logw(times, events, cum, H):
    tt = np.asarray(times, float)
    ev = np.asarray(events, int)
    best = 0.0
    for u0 in np.unique(tt[(ev == 1) & (tt <= H)]):
        u = int(u0)
        for i in np.flatnonzero(tt >= u0):
            best = max(best, float(cum[i][min(u, len(cum[i]) - 1)]))
    return best


# ------------------------------------------------------------------ parts
def run_horizon(D, R, seed, log_every=50):
    hs = matched_horizons(D)
    H = [h["H"] for h in hs]
    rng = np.random.default_rng(seed)
    z, tau = D["z"], D["tau"]
    ix = D["idx"][JUNE]
    fb = D["folds"][ix]
    rows = []
    t0 = time.time()
    for rep in range(R):
        uniforms = [rng.random(max(len(p) - 1, 0)) for p in z]
        times, events, observed, oracle = overlay_from_uniforms(
            [z[i] for i in ix], BETA, tau, D["lam"][JUNE], [uniforms[i] for i in ix], policy_start=RUN_IN)
        vals = {}
        g, s, _ = km(times, events)
        vals["naive"] = (mu.rmst_curve(g, s, H), np.nan, np.nan)
        vals["known_pl"] = (mu.weighted_rmst(times, events, oracle, H), np.nan, max_logw(times, events, oracle, H[-1]))
        vals["known_ht"] = ([ht_ipcw_rmst(times, events, oracle, h) for h in H], np.nan, np.nan)
        for rho in RIDGES:
            cum, sl = mu.crossfit(observed, events, fb, mu.ridge_fitter(rho))
            vals[f"ridge{rho:g}"] = (mu.weighted_rmst(times, events, cum, H), sl, max_logw(times, events, cum, H[-1]))
        for arm, (est, sl, mlw) in vals.items():
            for h, v in zip(hs, est):
                rows.append(dict(replicate=rep, matched_to=h["matched_to"], H_over_q90=h["H_over_q90"],
                                 H=h["H"], truth=h["truth"], arm=arm, estimate=v,
                                 signed_pct=pct(v, h["truth"]), slope=sl, max_logw_at_H=mlw,
                                 realized_replacement=float(np.mean(events == 0))))
        if (rep + 1) % log_every == 0:
            print(f"horizon replicate {rep + 1}/{R}  {time.time() - t0:.0f} s", flush=True)
    return pd.DataFrame(rows)


def run_known(D, R, seed, log_every=5000):
    hs = matched_horizons(D)
    H = [h["H"] for h in hs]
    rng = np.random.default_rng(seed)
    z, tau = D["z"], D["tau"]
    ix = D["idx"][JUNE]
    acc = {(h["matched_to"], a): [] for h in hs for a in ("known_pl", "known_ht", "naive")}
    t0 = time.time()
    for rep in range(R):
        uniforms = [rng.random(max(len(p) - 1, 0)) for p in z]   # same stream as matr_estimators.run_known
        times, events, _, oracle = overlay_from_uniforms(
            [z[i] for i in ix], BETA, tau, D["lam"][JUNE], [uniforms[i] for i in ix], policy_start=RUN_IN)
        pl = mu.weighted_rmst(times, events, oracle, H)
        g, s, _ = km(times, events)
        nv = mu.rmst_curve(g, s, H)
        for h, a, b in zip(hs, pl, nv):
            acc[(h["matched_to"], "known_pl")].append(pct(a, h["truth"]))
            acc[(h["matched_to"], "known_ht")].append(pct(ht_ipcw_rmst(times, events, oracle, h["H"]), h["truth"]))
            acc[(h["matched_to"], "naive")].append(pct(b, h["truth"]))
        if (rep + 1) % log_every == 0:
            print(f"known replicate {rep + 1}/{R}  {time.time() - t0:.0f} s", flush=True)
    out = []
    for h in hs:
        for a in ("known_pl", "known_ht", "naive"):
            v = np.asarray(acc[(h["matched_to"], a)])
            out.append(dict(matched_to=h["matched_to"], H=h["H"], arm=a, R=len(v), mean=v.mean(),
                            mcse=v.std(ddof=1) / np.sqrt(len(v)), mean_abs=np.abs(v).mean()))
    return pd.DataFrame(out)


def run_omission(D, tmax, R, seed, log_every=10):
    z, tau = D["z"], D["tau"]
    tm_z, _, _ = standardize_policy_paths(tmax, policy_start=RUN_IN)
    model_paths = {
        "IR": [x[:, None] for x in z],
        "Tmax": [x[:, None] for x in tm_z],
        "IR+Tmax": [np.column_stack([a, b]) for a, b in zip(z, tm_z)],
    }
    rng = np.random.default_rng(seed)
    rows = []
    t0 = time.time()
    for rep in range(R):
        uniforms = [rng.random(max(len(p) - 1, 0)) for p in z]
        for b in mu.BATCHES:
            ix = D["idx"][b]
            times, events, observed, oracle = overlay_from_uniforms(
                [z[i] for i in ix], BETA, tau, D["lam"][b], [uniforms[i] for i in ix], policy_start=RUN_IN)
            fb = D["folds"][ix]
            H = D["H"][b]
            truth = D["truth"][b][1.0]
            g, s, _ = km(times, events)
            base = dict(replicate=rep, batch=b, H=H, truth=truth)
            rows.append(dict(base, signal="policy", ridge=np.nan, arm="naive",
                             signed_pct=pct(float(rmrl_from_survival(g, s, 0.0, H)), truth)))
            gg, ss = weighted_product_limit(times, events, oracle)
            rows.append(dict(base, signal="policy", ridge=np.nan, arm="known_pl",
                             signed_pct=pct(float(rmrl_from_survival(gg, ss, 0.0, H)), truth)))
            for sig in SIGNALS:
                paths = [model_paths[sig][i][:len(o)] for i, o in zip(ix, observed)]
                for rho in RIDGES:
                    cum, coef = crossfit_multi(paths, times, events, fb, rho)
                    gg, ss = weighted_product_limit(times, events, cum)
                    rows.append(dict(base, signal=sig, ridge=rho, arm=f"{sig}_ridge{rho:g}",
                                     signed_pct=pct(float(rmrl_from_survival(gg, ss, 0.0, H)), truth),
                                     coef_IR_or_first=float(coef[1]),
                                     coef_second=float(coef[2]) if len(coef) > 2 else np.nan,
                                     max_logw_at_H=max_logw(times, events, cum, H)))
        if (rep + 1) % log_every == 0:
            print(f"omission replicate {rep + 1}/{R}  {time.time() - t0:.0f} s", flush=True)
    return pd.DataFrame(rows)


def run_audit(D, R, seed):
    z, tau = D["z"], D["tau"]
    rng = np.random.default_rng(seed)
    rows = []
    for rep in range(R):
        uniforms = [rng.random(max(len(p) - 1, 0)) for p in z]
        for b in mu.BATCHES:
            ix = D["idx"][b]
            H = D["H"][b]
            truth = D["truth"][b][1.0]
            times, events, observed, oracle = overlay_from_uniforms(
                [z[i] for i in ix], BETA, tau, D["lam"][b], [uniforms[i] for i in ix], policy_start=RUN_IN)
            cum, _ = mu.crossfit(observed, events, D["folds"][ix], mu.ridge_fitter(0.0))
            g, s = weighted_product_limit(times, events, cum)
            fit = pct(float(rmrl_from_survival(g, s, 0.0, H)), truth)
            g, s = weighted_product_limit(times, events, oracle)
            tw = pct(float(rmrl_from_survival(g, s, 0.0, H)), truth)
            tt = np.asarray(times, float)
            ev = np.asarray(events, int)
            best = None
            for u0 in np.unique(tt[(ev == 1) & (tt <= H)]):
                u = int(u0)
                idx = np.flatnonzero(tt >= u0)
                lw = np.array([cum[i][min(u, len(cum[i]) - 1)] for i in idx])
                k = int(np.argmax(lw))
                w = np.exp(lw - lw.max())
                dead = (tt[idx] == u0) & (ev[idx] == 1)
                if best is None or lw[k] > best["max_logw"]:
                    best = dict(max_logw=float(lw[k]), u=u, u_over_H=u / H, carrier_fails=bool(dead[k]),
                                increment=float(w[dead].sum() / w.sum()), n_at_risk=len(idx),
                                true_logw_carrier=float(oracle[idx[k]][min(u, len(oracle[idx[k]]) - 1)]))
            rows.append(dict(replicate=rep, batch=b, fitted_pct=fit, true_weight_pct=tw,
                             censoring_model_term=fit - tw, **best))
    return pd.DataFrame(rows)


def summarize(df, keys, col="signed_pct"):
    g = df.groupby(keys, dropna=False)[col]
    out = g.agg(["count", "mean", "std"]).reset_index()
    out["mcse"] = out["std"] / np.sqrt(out["count"])
    out["mean_abs"] = df.assign(_a=df[col].abs()).groupby(keys, dropna=False)["_a"].mean().values
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--npz", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--part", choices=("horizon", "known", "omission", "audit", "all"), default="all")
    p.add_argument("--seed", type=int, default=20261002)
    p.add_argument("--R-horizon", type=int, default=500)
    p.add_argument("--R-omission", type=int, default=200)
    p.add_argument("--R-known", type=int, default=20000)
    p.add_argument("--seed-known", type=int, default=20261219)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    D = mu.load_design(a.npz, a.root)
    if a.part in ("horizon", "all"):
        df = run_horizon(D, a.R_horizon, a.seed)
        df.to_csv(a.out / "june_horizon_rho0_replicates.csv", index=False)
        summarize(df, ["matched_to", "H", "arm"]).to_csv(a.out / "june_horizon_rho0_summary.csv", index=False)
        # paired decomposition: fitted - true-weight per replicate
        w = df.pivot_table(index=["replicate", "matched_to"], columns="arm", values="signed_pct").reset_index()
        dec = []
        for col in ("ridge0", "ridge16", "naive"):
            w["d"] = w[col] - w["known_pl"]
            s = w.groupby("matched_to")["d"].agg(["count", "mean", "std"]).reset_index()
            s["mcse"] = s["std"] / np.sqrt(s["count"])
            s["contrast"] = f"{col}_minus_known_pl"
            dec.append(s)
        pd.concat(dec).to_csv(a.out / "june_horizon_rho0_paired_terms.csv", index=False)
    if a.part in ("known", "all"):
        run_known(D, a.R_known, a.seed_known).to_csv(a.out / "june_horizon_known_precise.csv", index=False)
    if a.part in ("audit", "all"):
        run_audit(D, a.R_omission, a.seed).to_csv(a.out / "extreme_weight_audit.csv", index=False)
    if a.part in ("omission", "all"):
        npz = np.load(a.npz, allow_pickle=True)
        tmax = [np.asarray(x, float) for x in npz["matr_tmax_signal"]]
        df = run_omission(D, tmax, a.R_omission, a.seed)
        df.to_csv(a.out / "covariate_omission_rho0_replicates.csv", index=False)
        summarize(df, ["batch", "arm"]).to_csv(a.out / "covariate_omission_rho0_summary.csv", index=False)
        w = df.pivot_table(index=["replicate", "batch"], columns="arm", values="signed_pct").reset_index()
        dec = []
        for col in [c for c in w.columns if "_ridge" in str(c)]:
            for ref in ("known_pl", "IR_ridge0", "IR_ridge16"):
                if col == ref:
                    continue
                w["d"] = w[col] - w[ref]
                s = w.groupby("batch")["d"].agg(["count", "mean", "std"]).reset_index()
                s["mcse"] = s["std"] / np.sqrt(s["count"])
                s["contrast"] = f"{col}_minus_{ref}"
                dec.append(s)
        pd.concat(dec).to_csv(a.out / "covariate_omission_rho0_paired.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
