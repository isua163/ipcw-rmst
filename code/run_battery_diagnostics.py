#!/usr/bin/env python3
"""Weight diagnostics of in-sample weights in the battery batches by replacement rule (Section 5.4, Table 4).

For each replication: the largest in-sample weight and the 10th-percentile relative effective sample size over
the observed failure times up to H_0, defined as for Simulation Study 1 (Table S28). Replacement draws, fits, and
rules are those of matr_baseline_policy_checks.py, Part A (seed 20260730 + 10000019 r); the first 200 of the
2,000 replications reproduce the largest weights archived there, which the script checks.

Reads results/derived_trajectories.npz and results/matr_primary/ (no raw data) and writes
results/battery_diagnostics/. Run from the repository root (a few minutes on 2 cores):

    python code/run_battery_diagnostics.py
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import matr_baseline_policy_checks as mc  # noqa: E402
import src.matr_ipcw as core  # noqa: E402
from src import sensitivity_common as sc  # noqa: E402

R = 2000
RULES = {"continuous_cloglog": (1.0, 1), "soft_threshold": (4.0, 1), "periodic_25": (4.0, 25), "periodic_50": (4.0, 50)}
_S = None


def _init(s):
    global _S
    _S = s


def diagnostics(tt, ee, cum, H):
    """10th-percentile relative ESS and largest weight over observed failure times up to H."""
    ess, big = [], []
    for u in np.unique(tt[(ee == 1) & (tt <= H)]).astype(int):
        lw = np.asarray([cum[i][min(u, len(cum[i]) - 1)] for i in np.flatnonzero(tt >= u)])
        w = np.exp(lw - lw.max())
        ess.append(w.sum() ** 2 / (w ** 2).sum() / len(w))
        big.append(lw.max())
    return (np.percentile(ess, 10), np.exp(min(max(big), 700.0))) if ess else (np.nan, np.nan)


def one(rep):
    z, idx, H, tau, lam = _S
    rng = np.random.default_rng(mc.POLICY_SEED + 10000019 * rep)
    uu = [rng.random(max(len(x) - 1, 0)) for x in z]
    rows = []
    for rule, (beta, iv) in RULES.items():
        for b in mc.BATCHES:
            tt, ee, obs, _ = sc.overlay_scheduled([z[i] for i in idx[b]], beta, tau[rule], lam[rule, b], [uu[i] for i in idx[b]], mc.RUN_IN, iv)
            x, y = sc.person_period_scheduled(obs, ee, None, mc.RUN_IN, iv)
            f = core.fit_cloglog_fast(x, y, ridge_slope=0.0)
            cum = [sc.fitted_cumhaz_scheduled(p, f.intercept, f.slope, mc.RUN_IN, iv) for p in obs]
            e, w = diagnostics(np.asarray(tt, float), np.asarray(ee, int), cum, H[b])
            rows.append(dict(rule=rule, batch=b, replicate=rep, converged=bool(f.success), p10_relative_ess=e, largest_weight=w))
    return rows


def main():
    root = HERE.parent
    D = mc.load_matr_design(root / "results" / "derived_trajectories.npz", root)
    o = np.argsort(np.asarray(D["ids"], object))
    z, lab = [D["z"][i] for i in o], D["batches"][o]
    idx = {b: np.flatnonzero(lab == b) for b in mc.BATCHES}
    tau = {r: sc.scheduled_tau(core, z, 0.70, mc.RUN_IN, iv) for r, (_, iv) in RULES.items()}
    lam = {(r, b): sc.calibrate_lambda0_scheduled([z[i] for i in idx[b]], beta, tau[r], 0.40, mc.RUN_IN, iv)
           for r, (beta, iv) in RULES.items() for b in mc.BATCHES}
    with ProcessPoolExecutor(initializer=_init, initargs=((z, idx, D["H"], tau, lam),)) as ex:
        d = pd.DataFrame([x for y in ex.map(one, range(R), chunksize=20) for x in y])
    old = pd.read_csv(root / "results" / "matr_baseline_policy_checks" / "matr_policy_rules_expanded.csv")
    old = old[(old.arm == "insample_rho0") & (old.target == 0.4)].set_index(["rule", "batch"]).max_event_weight_overall
    new = d[d.replicate < 200].groupby(["rule", "batch"]).largest_weight.max()
    np.testing.assert_allclose(new.loc[old.index], old, atol=0.006)
    g = d.groupby(["rule", "batch"], sort=False)
    s = g.agg(replications=("replicate", "size"), converged=("converged", "sum"), p10_relative_ess_median=("p10_relative_ess", "median"),
              largest_weight_median=("largest_weight", "median"), largest_weight_p95=("largest_weight", lambda x: x.quantile(0.95)),
              largest_weight_max=("largest_weight", "max")).reset_index()
    out = root / "results" / "battery_diagnostics"
    out.mkdir(exist_ok=True)
    d.to_csv(out / "replicates.csv.gz", index=False, compression=dict(method="gzip", mtime=0), float_format="%.6g")
    s.to_csv(out / "summary.csv", index=False)
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
