#!/usr/bin/env python3
"""Bias without weights and with known weights of the battery batches at every assessed horizon, on the draws that give
the values at H_0 elsewhere in the paper (Figure 5; Table 6, both blocks of bias columns).

The moderate policy (beta = 1) at 40% replacement replays the 20,000 replications of matr_estimators.py (seed 20261219,
Table 2). The same policy at 60% replacement and 25-cycle inspection replay the 20,000 replications of
run_bias_by_policy.py --part rules (seed [20261801, k], Table S15). Biases at H_0 therefore equal the archived
ones, which the script checks. The resampling ranges are those of run_bias_by_policy.py --part audit.

Reads results/derived_trajectories.npz, results/matr_primary/, and the three archived files named below (no raw
data) and writes results/rule_checks/bias_by_horizon.csv. Run from the repository root (about 1 min):

    python code/run_bias_by_horizon.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import matr_estimators as est  # noqa: E402
import run_bias_by_policy as rc  # noqa: E402

M = rc.M
R = 20000
SEED_TABLE2 = 20261219


def errors(obs, T, ev, A, HS):
    """Percentage errors (replications x horizons) of naive and known-weight Kaplan-Meier."""
    risk = T[:, None] >= ev
    F = T[:, None] == ev
    W = np.exp(np.where(risk, A, 0.0)) * risk
    o = obs & risk
    known = rc.rel_error(np.einsum("rnj,nj->rj", o, W * F), np.einsum("rnj,nj->rj", o, W), T, ev, HS)
    return rc.rel_error((o & F).sum(1), o.sum(1), T, ev, HS), known


def censoring_times(D):
    """Replacement times of the 20,000 replications of matr_estimators.run_known; infinity if none."""
    rng = np.random.default_rng(SEED_TABLE2)
    z = D["z"]
    lam = np.empty(len(z))
    for b in M.BATCHES:
        lam[D["idx"][b]] = D["lam"][b]
    n = [max(len(p) - 1, 0) for p in z]
    edges = np.r_[0, np.cumsum(n)]
    p = np.concatenate([-np.expm1(-lam[i] * np.exp(est.BETA * (z[i][:-1] - D["tau"]))) for i in range(len(z))])
    for i in range(len(z)):
        p[edges[i]:edges[i] + est.RUN_IN] = 0.0
    out = np.full((R, len(z)), np.inf)
    for r in range(R):
        hit = np.flatnonzero(rng.random(edges[-1]) < p)
        cell = np.searchsorted(edges, hit, side="right") - 1
        first = np.unique(cell, return_index=True)
        out[r, first[0]] = hit[first[1]] - edges[first[0]] + 1
    return out


def main():
    root = HERE.parent
    res = root / "results"
    D = rc.mc.load_matr_design(res / "derived_trajectories.npz", root)
    E = est.load_design(res / "derived_trajectories.npz", root)
    a = pd.read_csv(res / "rule_checks" / "audit_by_rule_and_horizon.csv").set_index(["rule", "batch", "H_over_H0"])
    table2 = pd.read_csv(res / "matr_estimators" / "known_probability_precise.csv").set_index(["batch", "arm"])["mean"]
    s42 = pd.read_csv(res / "rule_checks" / "rules.csv").set_index(["rule", "batch"])
    C = censoring_times(E)
    rows = []
    for rule in rc.AUDIT:
        for j, b in enumerate(M.BATCHES):
            T, ev, A, _ = rc.design(D, b, rule, D["H"][b])
            HS = rc.GRID * D["H"][b]
            e = []
            if rule == rc.AUDIT[0]:
                assert np.array_equal(np.asarray([len(E["z"][i]) for i in E["idx"][b]]), T)
                c = C[:, E["idx"][b]]
                for s in range(0, R, 1000):
                    e.append(errors(c[s:s + 1000, :, None] >= ev, T, ev, A, HS))
                ref = table2[b, "naive"], table2[b, "pl"]
            else:
                rng = np.random.default_rng([20261801, 10 * list(rc.RULES).index(rule) + j])
                A0 = np.where(np.isnan(A), 0.0, A)
                for _ in range(0, R, 1000):
                    e.append(errors(A0[None] < rng.exponential(size=(1000, len(T)))[:, :, None], T, ev, A, HS))
                ref = s42.naive[rule, b], s42.known[rule, b]
            nve, kwn = (np.concatenate(x) for x in zip(*e))
            np.testing.assert_allclose((nve[:, -1].mean(), kwn[:, -1].mean()), ref, atol=1e-8)
            for h, q in enumerate(rc.GRID):
                x = a.loc[(rule, b, q)]
                rows.append(dict(rule=rule, batch=b, H_over_H0=q, H=HS[h], H_over_t90=x.H_over_t90, failures=int((T <= HS[h]).sum()),
                                 naive=nve[:, h].mean(), naive_mcse=M.mcse(nve[:, h]), known=kwn[:, h].mean(), known_mcse=M.mcse(kwn[:, h]),
                                 p2_5=x.p2_5, p97_5=x.p97_5))
    M.save(res / "rule_checks", "bias_by_horizon", rows)


if __name__ == "__main__":
    main()
