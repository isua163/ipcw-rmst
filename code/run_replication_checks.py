#!/usr/bin/env python3
"""June error split, replication noise, and cell resampling (Sections 5.2 and S10.1).

Reads results/derived_trajectories.npz and results/matr_primary/ (no raw data) and writes
results/audit_checks/. Run from the repository root:

    python code/run_replication_checks.py            # about 11 min on one core

split     June 2017 at H_0: error with known weights by whether the cells failing at cycles 300 and 335
          remain unreplaced until failure (400,000 exact-law replications, seed 777003).
chance    June 2017 at H_0: spread of means of 200 and 2,000 replications (400,000 exact-law
          replications, seed 777001), and an independent epoch-by-epoch simulation of 12,000
          replications with the code of the paired runs (seed 777002).
resample  Bias with known weights over 3,000 cell resamples with the policy recalibrated to 40%
          replacement in each (2,000 exact-law replications per resample, seeds [20261701, k]);
          from an earlier version of the calculation in Section 6 and read by no table.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_mechanism_checks as M  # noqa: E402
from src.matr_ipcw import calibrate_lambda0, overlay_from_uniforms  # noqa: E402

mc = M.mc
JUNE = "MATR-06-30"


def rmst_error(T, ev, A, H, E):
    """Percentage error of known-weight IPCW-KM, one row of unit exponentials E per replication."""
    risk = ~np.isnan(A)
    A0 = np.where(risk, A, 0.0)
    W = np.exp(A0)
    F = T[:, None] == ev
    obs = ((A0[None] < E[:, :, None]) & risk[None]).astype(np.float64)
    num = np.einsum("rnj,nj->rj", obs, W * F)
    den = np.einsum("rnj,nj->rj", obs, W * risk)
    lam = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
    return 100 * (M.area(np.cumprod(1 - lam, -1), ev, H) / np.minimum(T, H).mean() - 1)


def part_split(D, out):
    rng = np.random.default_rng(777003)
    T, ev, A = M.event_design(D, JUNE, D["H"][JUNE])
    i, j = (int(np.flatnonzero(T == c)[0]) for c in (300, 335))
    a, b = A[i, list(ev).index(300)], A[j, list(ev).index(335)]
    e, g = [], []
    for _ in range(200):
        E = rng.exponential(size=(2000, len(T)))
        e.append(rmst_error(T, ev, A, D["H"][JUNE], E))
        g.append((E[:, i] > a) * 1 + (E[:, j] > b) * 2)
    e, g = np.concatenate(e), np.concatenate(g)
    rows = [dict(group=n, share=m.mean(), mean_error=e[m].mean(), sd=e[m].std(ddof=1))
            for n, m in (("all", g >= 0), ("neither observed", g == 0), ("at least one observed", g > 0),
                         ("cycle 300 only", g == 1), ("cycle 335 only", g == 2), ("both", g == 3))]
    M.save(out, "june_error_split", rows)


def part_chance(D, out):
    T, ev, A = M.event_design(D, JUNE, D["H"][JUNE])
    e = M.known_weight_mc(T, ev, A, D["H"][JUNE], 400000, np.random.default_rng(777001))[:, 1]
    rows = [dict(run="exact law", replications=len(e), mean=e.mean(), mcse=M.mcse(e), sd_of_means_200=e.reshape(-1, 200).mean(1).std(ddof=1),
                 sd_of_means_2000=e.reshape(-1, 2000).mean(1).std(ddof=1))]
    L = M._light(D)[JUNE]
    rng = np.random.default_rng(777002)
    x = []
    for _ in range(12000):
        tt, d, _obs, orc = overlay_from_uniforms(L["z"], mc.BETA, L["tau"], L["lam"], [rng.random(len(p)) for p in L["z"]], policy_start=M.RUN_IN)
        x.append(100 * (M._rmst(tt, d, orc, L["H"]) / L["truth"] - 1))
    rows.append(dict(run="epoch by epoch", replications=len(x), mean=np.mean(x), mcse=M.mcse(x)))
    M.save(out, "june_replication_noise", rows)


def resample(D, b, H, outer, R, k):
    rng = np.random.default_rng([20261701, k])
    L = M._light(D)[b]
    life, n = L["life"].astype(int), len(L["z"])
    base = []
    for z in L["z"]:
        c = np.zeros(len(z) + 1)
        c[M.RUN_IN + 2:] = np.cumsum(np.exp(mc.BETA * (z - L["tau"]))[M.RUN_IN:-1])
        base.append(c)
    res = []
    for _ in range(outer):
        p = rng.integers(0, n, n)
        lam = calibrate_lambda0([L["z"][i] for i in p], mc.BETA, L["tau"], 0.40, policy_start=M.RUN_IN)
        T = life[p]
        h = float(np.median(T)) if H is None else H
        ev = np.unique(T[T <= h])
        if len(ev) == 0:
            res.append((0.0, 0.0))
            continue
        A = np.full((n, len(ev)), np.nan)
        for a, i in enumerate(p):
            on = T[a] >= ev
            A[a, on] = lam * base[i][ev[on]]
        e = rmst_error(T, ev, A, h, rng.exponential(size=(R, n)))
        res.append((e.mean(), e.var(ddof=1) / R))
    return np.array(res)


def part_resample(D, out, outer=3000, R=2000):
    h72 = float(0.716 * np.quantile(D["life"][D["idx"][JUNE]], 0.9))
    rows = []
    for k, (lab, b, H) in enumerate([("May H0", "MATR-05-12", 842.0), ("June H0", JUNE, 481.0), ("April H0", "MATR-04-12", 964.5),
                                     ("June 0.72", JUNE, h72), ("June H0 resample median", JUNE, None)]):
        x = resample(D, b, H, outer, R, k)
        m, inner = x[:, 0], x[:, 1].mean()
        sd = math.sqrt(max(m.var(ddof=1) - inner, 0))
        q = np.quantile(m, [0.025, 0.5, 0.975])
        rows.append(dict(case=lab, H=H, mean=m.mean(), sd_boot=sd, inner_share=inner / m.var(ddof=1), p2_5=q[0], p50=q[1], p97_5=q[2],
                         share_above_1=(m > 1).mean()))
    M.save(out, "audit_resampling", rows)


if __name__ == "__main__":
    root = HERE.parent
    out = root / "results" / "audit_checks"
    out.mkdir(parents=True, exist_ok=True)
    D = mc.load_matr_design(root / "results" / "derived_trajectories.npz", root)
    for f in (part_split, part_chance, part_resample):
        f(D, out)
