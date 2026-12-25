#!/usr/bin/env python3
"""XJTU-SY replacement policies on raw and unit-free RMS signals (Section S8.5, Table S26).

The reference policy applies beta = 1 to raw horizontal RMS (in g), so its selection strength
depends on the unit. This script repeats the analysis with the policy and the censoring model on

* ``raw``     raw RMS, beta = 1 (the first replications of Table S23);
* ``iqr``     RMS divided by its unit-weighted interquartile range;
* ``logiqr``  log RMS divided by its unit-weighted interquartile range;

with beta = 0.5, 1, 2 for the scaled signals. Everything else follows Table S23: observed signal
h * exp(0.5 xi), threshold at the unit-weighted 70th percentile, one baseline calibrated per
replication to 40% expected replacement, H = 161, seeds 20260715 + r with the noise drawn first.

Arms: naive Kaplan-Meier, known-weight IPCW-KM and IPCW-HT, and leave-one-unit-out cloglog fits
with ridge 16 and with the Jeffreys-prior penalty (``firth``).

Usage (about 40 min; reads derived trajectories, no raw data):
    python code/xjtu_scaled_policy.py --npz results/derived_trajectories.npz --out results/xjtu_scaled_policy/replicates.csv --R 1000
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from src._survival import km, rmrl_from_survival  # noqa: E402
from src.matr_ipcw import (  # noqa: E402
    calibrate_lambda0, fit_cloglog_fast, fitted_cumhaz_before, ht_ipcw_rmst,
    overlay_from_uniforms, person_period, unit_equal_iqr_scale, unit_equal_quantile,
    weighted_product_limit,
)
from first_passage_simulation import fit_cloglog_firth  # noqa: E402

SIGMA = 0.5
TARGET = 0.40
VARIANTS = [("raw", 1.0), ("iqr", 0.5), ("iqr", 1.0), ("iqr", 2.0),
            ("logiqr", 0.5), ("logiqr", 1.0), ("logiqr", 2.0)]


def transform(kind, paths, scale=None):
    if kind == "raw":
        return [np.asarray(p, float) for p in paths], 1.0
    base = [np.log(np.asarray(p, float)) for p in paths] if kind == "logiqr" else [np.asarray(p, float) for p in paths]
    if scale is None:
        scale = unit_equal_iqr_scale(base)
    return [b / scale for b in base], scale


def loou(observed, events, fitter):
    n = len(observed)
    out = []
    for i in range(n):
        train = [k for k in range(n) if k != i]
        x, y = person_period(observed, events, train, policy_start=0)
        a, g = fitter(x, y)
        out.append(fitted_cumhaz_before(observed[i], a, g, policy_start=0))
    return out


def ridge16(x, y):
    r = fit_cloglog_fast(x, y, ridge_slope=16.0)
    if not r.success:
        raise RuntimeError(r.message)
    return r.intercept, r.slope


def firth(x, y):
    a, g, ok = fit_cloglog_firth(x, y)
    if not ok:
        raise RuntimeError("Firth failed")
    return a, g


def one_draw(trajs, life, H, truth, kind, beta, seed, scale, tau):
    rng = np.random.default_rng(seed)
    noises = [rng.standard_normal(len(h)) for h in trajs]
    uniforms = [rng.random(len(h)) for h in trajs]
    observed_raw = [np.asarray(h, float) * np.exp(SIGMA * z) for h, z in zip(trajs, noises)]
    pol, _ = transform(kind, observed_raw, scale)
    lam = calibrate_lambda0(pol, beta, tau, TARGET, policy_start=0)
    times, events, obs, oracle = overlay_from_uniforms(pol, beta, tau, lam, uniforms, policy_start=0)
    row = {"kind": kind, "beta": beta, "seed": seed}

    def err(v):
        return 100.0 * (v - truth) / truth

    g, s, _ = km(times, events)
    row["err_naive"] = err(rmrl_from_survival(g, s, 0.0, H))
    g, s = weighted_product_limit(times, events, oracle)
    row["err_known_pl"] = err(rmrl_from_survival(g, s, 0.0, H))
    row["err_known_ht"] = err(ht_ipcw_rmst(times, events, oracle, H))
    for name, fitter in (("ridge16", ridge16), ("firth", firth)):
        try:
            cum = loou(obs, events, fitter)
            g, s = weighted_product_limit(times, events, cum)
            row[f"err_{name}"] = err(rmrl_from_survival(g, s, 0.0, H))
            fails = np.unique(times[(events == 1) & (times <= H)])
            row[f"max_logw_{name}"] = max(
                (cum[i][int(u)] for u in fails for i in np.flatnonzero(times >= u)), default=np.nan)
        except RuntimeError:
            row[f"err_{name}"] = np.nan
    # exact positivity: largest 1/G among T_i >= u at complete-cohort event times u <= H
    max_logw = 0.0
    for u in np.unique(life[life <= H]):
        ui = int(u)
        for i in np.flatnonzero(life >= u):
            if ui > 1:
                max_logw = max(max_logw, float(lam * np.exp(np.clip(beta * (pol[i][:ui - 1] - tau), -700, 700)).sum()))
    row["max_exact_logw"] = max_logw
    row["replaced_before_H"] = float(np.mean((events == 0) & (times < np.minimum(life, H))))
    return row


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--npz", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--R", type=int, default=2000)
    p.add_argument("--seed0", type=int, default=20260715)
    a = p.parse_args()
    d = np.load(a.npz, allow_pickle=True)
    trajs = [np.asarray(x, float) for x in d["xjtu_rms"]]
    life = np.asarray([len(h) for h in trajs], float)
    H = float(np.median(life))
    truth = float(np.mean(np.minimum(life, H)))
    rows = []
    t0 = time.time()
    for kind, beta in VARIANTS:
        true_pol, scale = transform(kind, trajs)
        tau = unit_equal_quantile(true_pol, 0.70)
        for r in range(a.R):
            row = one_draw(trajs, life, H, truth, kind, beta, a.seed0 + r, scale if kind != "raw" else None, tau)
            row["draw"] = r
            rows.append(row)
        print(f"{kind} beta={beta}: {a.R} draws, {time.time() - t0:.0f} s", flush=True)
    import pandas as pd
    pd.DataFrame(rows).to_csv(a.out, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
