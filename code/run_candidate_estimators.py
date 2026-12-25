#!/usr/bin/env python3
"""Candidate estimators and cell resampling at shortened horizons, from an earlier version of the calculation in Section 6.

No table reads the output. run_candidates_20000.py and run_bias_by_policy.py use the functions of this script for
the current version (Section S12.1, Table S36).

Reads results/derived_trajectories.npz and results/matr_primary/ (no raw data) and writes
results/audit_checks/. Run from the repository root:

    python code/run_candidate_estimators.py

candidates  The 2,000 paired replications of run_mechanism_checks.py (seed 20261002), evaluated at
            H_0 in every batch and at the shortened horizons of June (0.716 t_0.9) and April
            (0.587 t_0.9). The H_0 rows reproduce mechanism_checks/matr_paired_2000.csv.
resample    Bias with known weights over 3,000 cell resamples for April at 0.587 t_0.9, with the function
            and settings of run_replication_checks.py (seed [20261701, 5]).
"""
from __future__ import annotations

import argparse
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_replication_checks as A  # noqa: E402
import run_mechanism_checks as M  # noqa: E402

mc = M.mc
SHORT = {"MATR-06-30": 0.716, "MATR-04-12": 0.587}
ARMS = ["naive", "known", "in0", "cf0", "cf0_cap10", "cf16"]


def horizons(D):
    h = {b: [("H0", float(D["H"][b]))] for b in M.BATCHES}
    for b, x in SHORT.items():
        h[b].append((f"{x:.3f}", float(x * np.quantile(D["life"][D["idx"][b]], 0.9))))
    return h


_S = None


def _init(L, h):
    global _S
    _S = (L, h)


def _worker(a):
    """One replication: fits as in run_mechanism_checks._paired_worker, estimates at each horizon."""
    rep, U = a
    rows = []
    for b in M.BATCHES:
        L = _S[0][b]
        tt, ev, obs, orc = M.overlay_from_uniforms(L["z"], mc.BETA, L["tau"], L["lam"], U[b], policy_start=M.RUN_IN)
        n = len(tt)
        cin, _ = M.fit_same_sample_cumhaz(obs, ev, policy_start=M.RUN_IN, ridge_slope=0.0)
        c0, c16 = [None] * n, [None] * n
        for f in np.unique(L["folds"]):
            x, y = M.person_period(obs, ev, np.flatnonzero(L["folds"] != f), policy_start=M.RUN_IN)
            f0, f16 = M.fit_cloglog_fast(x, y, ridge_slope=0.0), M.fit_cloglog_fast(x, y, ridge_slope=16.0)
            for i in np.flatnonzero(L["folds"] == f):
                c0[i] = M.fitted_cumhaz_before(obs[i], f0.intercept, f0.slope, policy_start=M.RUN_IN)
                c16[i] = M.fitted_cumhaz_before(obs[i], f16.intercept, f16.slope, policy_start=M.RUN_IN)
        g0, s0, _ = M.km(tt, ev)
        for lab, H in _S[1][b]:
            mu = float(np.minimum(L["life"], H).mean())
            est = dict(naive=float(M.rmrl_from_survival(g0, s0, 0.0, H)), known=M._rmst(tt, ev, orc, H), in0=M._rmst(tt, ev, cin, H),
                       cf0=M._rmst(tt, ev, c0, H), cf0_cap10=M._rmst(tt, ev, c0, H, 10.0), cf16=M._rmst(tt, ev, c16, H))
            rows.append(dict(replicate=rep, batch=b, horizon=lab, H=H, **{k: 100 * (v / mu - 1) for k, v in est.items()}))
    return rows


def part_candidates(D, out, R=2000, workers=2):
    rng = np.random.default_rng(mc.MAIN_SEED)

    def tasks():
        for rep in range(R):
            U = [rng.random(max(len(p) - 1, 0)) for p in D["z"]]
            yield rep, {b: [U[i] for i in D["idx"][b]] for b in M.BATCHES}

    rows = []
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(M._light(D), horizons(D))) as ex:
        it = tasks()
        while chunk := [t for _, t in zip(range(100), it)]:
            for r in ex.map(_worker, chunk):
                rows.extend(r)
            print("replications", chunk[-1][0] + 1, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "candidates_by_horizon_replicates.csv", index=False)
    res = []
    for (b, lab, H), g in df.groupby(["batch", "horizon", "H"], sort=False):
        for a in ARMS:
            dk = g[a] - g.known
            res.append(dict(batch=b, horizon=lab, H=H, arm=a, bias=g[a].mean(), mcse=M.mcse(g[a]), mape=g[a].abs().mean(),
                            mape_mcse=M.mcse(g[a].abs()), minus_known=dk.mean(), minus_known_mcse=M.mcse(dk)))
    M.save(out, "candidates_by_horizon", res)


def part_resample(D, out, outer=3000, R=2000):
    h = dict(horizons(D)["MATR-04-12"])["0.587"]
    x = A.resample(D, "MATR-04-12", h, outer, R, 5)
    m, inner = x[:, 0], x[:, 1].mean()
    q = np.quantile(m, [0.025, 0.5, 0.975])
    M.save(out, "audit_resampling_april_short", [dict(
        case="April 0.587", H=h, mean=m.mean(), sd_boot=math.sqrt(max(m.var(ddof=1) - inner, 0)), inner_share=inner / m.var(ddof=1),
        p2_5=q[0], p50=q[1], p97_5=q[2], share_above_1=(m > 1).mean())])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["candidates", "resample"])
    ap.add_argument("--replications", type=int, default=2000)
    a = ap.parse_args()
    root = HERE.parent
    out = root / "results" / "audit_checks"
    out.mkdir(parents=True, exist_ok=True)
    D = mc.load_matr_design(root / "results" / "derived_trajectories.npz", root)
    if a.part != "resample":
        part_candidates(D, out, R=a.replications)
    if a.part != "candidates":
        part_resample(D, out)
