#!/usr/bin/env python3
"""Bias with known weights by replacement policy and proportion replaced, bias of single hazard increments, and the
bias by horizon for several policies (Sections 3.3, 5.1-5.3, and 6; Figures 2B, 3A-B, and 5; Tables 6, S15, and S36).

Reads results/derived_trajectories.npz and results/matr_primary/ (no raw data) and writes
results/rule_checks/. Run from the repository root:

    python code/run_bias_by_policy.py              # about 20 min on 2 cores
    python code/run_bias_by_policy.py --part rules

The parts and the files keep earlier names: "rule" is a replacement policy, "loss" the relative downward bias of a
hazard increment, "audit" the bias check of Section 6, and "passing" means that a horizon meets the tolerance.

rules      Bias without weights and with known weights at H_0 for replacement at every cycle (beta = 1, 4) and at
           inspections every 25 (beta = 1, 4) or 50 cycles (beta = 4), 40% replaced, and for the moderate policy (beta = 1)
           with 10-60% replaced (20,000 exact-law replications per row, seed [20261801, k]), with censoring odds,
           failures with censoring odds above one tenth of the number at risk, and contributions of the failures.
loss       Relative downward bias of the hazard increment at failure times with one failing unit:
           1 - k E{1/(1 + eta + A)}, with A the weighted risk set of the other units, averaged over
           200,000 draws of A, beside the bounds 1 - k/(1 + eta) and eta/(k + eta) (seed 20261802).
audit      Bias with known weights over 3,000 cell resamples (2,000 exact-law replications each) at horizons
           0.50, 0.55, ..., 1.00 times H_0, for the moderate policy (beta = 1) with 40% and 60% replaced and for
           25-cycle inspection with beta = 4; policy recalibrated in each resample (seed [20261803, k]).
           Biases of the batch itself rest on 20,000 replications.
enlarged   The same as audit for a field sample four times as large as the batch: each resample draws as many cells
           as the batch holds and is then copied four times (seed [20261803, k]; Section S12.1).
candidates Estimators on the 2,000 paired replications (seed 20261002) at the longest horizon that meets the tolerance
           under the moderate policy (June, April), with the worker of run_candidate_estimators.py, and
           bias of the naive estimator at the longest horizon that meets the tolerance under every policy
           (20,000 replications, seed [20261804, k]).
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

import run_mechanism_checks as M  # noqa: E402
import src.matr_ipcw as core  # noqa: E402
from src import sensitivity_common as sc  # noqa: E402

mc = M.mc
RUN_IN = M.RUN_IN
RULES = {  # name: (beta, inspection interval, target)
    "per-cycle, beta=1": (1.0, 1, 0.40),
    "per-cycle, beta=4": (4.0, 1, 0.40),
    "every 25, beta=4": (4.0, 25, 0.40),
    "every 50, beta=4": (4.0, 50, 0.40),
    **{f"per-cycle, beta=1, {t}%": (1.0, 1, t / 100) for t in (10, 20, 30, 50, 60)},
    "every 25, beta=1": (1.0, 25, 0.40),
}
AUDIT = ("per-cycle, beta=1", "per-cycle, beta=1, 60%", "every 25, beta=4")
AMAX = 600.0  # exp(-600) is never drawn; the cap keeps 0 x weight finite for cells that cannot escape replacement
GRID = np.round(np.arange(0.50, 1.0001, 0.05), 2)


def cum_intensity(D, b, beta, interval):
    """Per cell: cumulative exp{beta (z - tau)} over eligible epochs before each cycle, and its total."""
    tau = sc.scheduled_tau(core, [D["z"][i] for i in np.argsort(np.asarray(D["ids"], object))], 0.70, RUN_IN, interval)
    out, tot = [], []
    for g in D["idx"][b]:
        z = D["z"][g]
        m = np.zeros(len(z))
        ix = sc.eligible_indices(len(z), RUN_IN, interval)
        m[ix] = np.exp(beta * (z[ix] - tau))
        c = np.zeros(len(z) + 1)
        c[2:] = np.cumsum(m[:-1])
        out.append(c)
        tot.append(m[ix].sum())
    return out, np.asarray(tot), tau


def calibrate(tot, target):
    """Baseline hazard for which the expected share replaced over complete lives equals the target."""
    lo, hi = -80.0, 10.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if -np.expm1(-math.exp(mid) * tot).mean() < target else (lo, mid)
    return math.exp(0.5 * (lo + hi))


def design(D, b, rule, H):
    beta, interval, target = RULES[rule]
    cum, tot, _ = cum_intensity(D, b, beta, interval)
    lam = calibrate(tot, target)
    T = D["life"][D["idx"][b]].astype(int)
    ev = np.unique(T[T <= H])
    A = np.full((len(T), len(ev)), np.nan)
    for i, c in enumerate(cum):
        on = T[i] >= ev
        A[i, on] = np.minimum(lam * c[ev[on]], AMAX)
    return T, ev, A, lam


def part_rules(D, out, R=20000):
    rows, evr = [], []
    for r, rule in enumerate(RULES):
        for j, b in enumerate(M.BATCHES):
            H = D["H"][b]
            T, ev, A, lam = design(D, b, rule, H)
            if rule == "per-cycle, beta=1":
                assert abs(lam / D["lam"][b] - 1) < 1e-8
            elif RULES[rule][1] > 1 or RULES[rule][0] > 1:
                beta, iv, tg = RULES[rule]
                o = np.argsort(np.asarray(D["ids"], object))
                tau = sc.scheduled_tau(core, [D["z"][i] for i in o], 0.70, RUN_IN, iv)
                ref = sc.calibrate_lambda0_scheduled([D["z"][i] for i in D["idx"][b]], beta, tau, tg, RUN_IN, iv)
                assert abs(lam / ref - 1) < 1e-7
            risk = ~np.isnan(A)
            eta = np.expm1(np.where(risk, A, 0.0))
            F = T[:, None] == ev
            k, d = risk.sum(0), F.sum(0)
            ef = (eta * F).sum(0) / d
            e, hz = M.known_weight_mc(T, ev, A, H, R, np.random.default_rng([20261801, 10 * r + j]), hazards=True)
            cb = 100 * M.rmst_contributions(hz, d / k, ev, H) / np.minimum(T, H).mean()
            assert np.allclose(cb.sum(1), e[:, 1], atol=1e-8)
            c = cb.mean(0)
            s = np.sort(c)[::-1]
            pre = np.mean([-np.expm1(-np.nanmax(np.r_[0.0, A[i]])) for i in range(len(T))])
            fr = eta[F] / np.broadcast_to(k, F.shape)[F]
            rows.append(dict(rule=rule, batch=b, H=H, lam=lam, naive=e[:, 0].mean(), naive_mcse=M.mcse(e[:, 0]), known=e[:, 1].mean(),
                             known_mcse=M.mcse(e[:, 1]), share_of_naive=e[:, 1].mean() / e[:, 0].mean(), naive_mape=np.abs(e[:, 0]).mean(),
                             known_mape=np.abs(e[:, 1]).mean(), known_median=np.median(e[:, 1]), share_positive=(e[:, 1] > 0).mean(),
                             failures=int(d.sum()), median_odds_failing=float(np.median(eta[F])), max_odds_failing=float(eta[F].max()),
                             max_ratio=float(fr.max()), n_ratio_gt_0_1=int((fr > 0.1).sum()), n_ratio_gt_1=int((fr > 1).sum()),
                             top2_share=float(s[:2].sum() / c.sum()), approx_prehorizon=pre))
            for i, u in enumerate(ev):
                evr.append(dict(rule=rule, batch=b, failure_time=int(u), risk_set=int(k[i]), failures=int(d[i]), odds_failing=ef[i],
                                contribution=c[i], share=c[i] / c.sum()))
        print(rule, flush=True)
    M.save(out, "rules", rows)
    M.save(out, "rule_event_contributions", evr)


def part_loss(D, out, R=200000):
    rng = np.random.default_rng(20261802)
    rows = []
    for rule in ("per-cycle, beta=1", "every 25, beta=4"):
        for b in M.BATCHES:
            T, ev, A, _ = design(D, b, rule, D["H"][b])
            for j, u in enumerate(ev):
                f = np.flatnonzero(T == u)
                if len(f) != 1:
                    continue
                a = A[:, j]
                o = np.flatnonzero((T >= u) & (T != u))
                eta, k = math.expm1(a[f[0]]), len(o) + 1
                E = rng.exponential(size=(R, len(o)))
                x = 1 / (1 + eta + ((E > a[o]) * np.exp(a[o])).sum(1))
                rows.append(dict(rule=rule, batch=b, failure_time=int(u), risk_set=k, odds=eta, ratio=eta / k, loss=1 - k * x.mean(),
                                 loss_mcse=k * M.mcse(x), lower=1 - k / (1 + eta), upper=eta / (k + eta)))
    M.save(out, "single_failure_loss", rows)


_D = None


def _init(D):
    global _D
    _D = D


def rel_error(num, den, T, ev, HS):
    """Percentage error of RMST at each horizon, one row per replication, from the hazard ratios num / den."""
    S = np.cumprod(1 - np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0), -1)
    S = np.concatenate([np.ones((len(S), 1)), S], 1)
    t = np.r_[0.0, ev, max(HS[-1], ev[-1])]
    return np.stack([100 * ((S * np.diff(np.minimum(t, h))).sum(1) / np.minimum(T, h).mean() - 1) for h in HS], 1)


def _audit(a):
    """Bias over cell resamples; each resample of the batch is copied `copies` times to the planned sample size."""
    k, rule, b, outer, R, copies = a
    D = _D
    rng = np.random.default_rng([20261803, k])
    beta, interval, target = RULES[rule]
    cum, tot, _ = cum_intensity(D, b, beta, interval)
    life, tested = D["life"][D["idx"][b]].astype(int), len(tot)
    n = tested * copies
    HS = GRID * D["H"][b]
    m, v = np.zeros((outer, len(HS))), np.zeros((outer, len(HS)))
    for q in range(outer + 1):  # the last pass uses the batch itself with 20,000 replications
        full = q == outer
        p = np.tile(np.arange(tested) if full else rng.integers(0, tested, tested), copies)
        lam, T = calibrate(tot[p], target), life[p]
        ev = np.unique(T[T <= HS[-1]])
        reps = 20 if full else 1
        est, nve = [], []
        if len(ev):
            A = np.zeros((n, len(ev)))
            risk = T[:, None] >= ev
            for i, c in enumerate(p):
                A[i, risk[i]] = np.minimum(lam * cum[c][ev[risk[i]]], AMAX)
            W = np.exp(A) * risk
            WF = W * (T[:, None] == ev)
        for _ in range(reps):
            if not len(ev):
                est.append(np.zeros((R, len(HS))))
                nve.append(np.zeros((R, len(HS))))
                continue
            E = rng.exponential(size=(R if not full else 1000, n))
            obs = (A[None] < E[:, :, None])
            num, den = np.einsum("rnj,nj->rj", obs, WF), np.einsum("rnj,nj->rj", obs, W)
            est.append(rel_error(num, den, T, ev, HS))
            if full:  # naive Kaplan-Meier on the same draws
                o = obs & risk
                nve.append(rel_error((o & (T[:, None] == ev)).sum(1), o.sum(1), T, ev, HS))
        e = np.concatenate(est)
        if full:
            pt, se = e.mean(0), e.std(0, ddof=1) / math.sqrt(len(e))
            e = np.concatenate(nve)
            npt, nse = e.mean(0), e.std(0, ddof=1) / math.sqrt(len(e))
        else:
            m[q], v[q] = e.mean(0), e.var(0, ddof=1) / len(e)
    t9 = float(np.quantile(D["life"][D["idx"][b]], 0.9))
    rows = []
    for j, h in enumerate(HS):
        x = m[:, j]
        lo, md, hi = np.quantile(x, [0.025, 0.5, 0.975])
        rows.append(dict(rule=rule, batch=b, H_over_H0=GRID[j], H=h, H_over_t90=h / t9, known=pt[j], known_mcse=se[j], naive=npt[j], naive_mcse=nse[j],
                         resample_mean=x.mean(), p2_5=lo, p50=md, p97_5=hi, share_above_1=(x > 1).mean(), inner_share=v[:, j].mean() / max(x.var(ddof=1), 1e-30)))
    return rows


def part_audit(D, out, outer=3000, R=2000, copies=1, name="audit_by_rule_and_horizon"):
    tasks = [(3 * i + j, r, b, outer, R, copies) for i, r in enumerate(AUDIT) for j, b in enumerate(M.BATCHES)]
    with ProcessPoolExecutor(2, initializer=_init, initargs=(D,)) as ex:
        rows = [x for y in ex.map(_audit, tasks) for x in y]
    M.save(out, name, rows)


def part_enlarged(D, out):
    part_audit(D, out, copies=4, name="audit_four_copies")


def part_candidates(D, out, eps=1.0):
    import run_candidate_estimators as Z

    a = pd.read_csv(out / "audit_by_rule_and_horizon.csv")
    a = a[(a.known.abs() <= eps) & (a.p97_5 <= eps) & (a.p2_5 >= -eps)].sort_values("H_over_H0").groupby(["rule", "batch"], sort=False).tail(1)
    rows = []
    for k, (rule, b) in enumerate((r, b) for r in AUDIT for b in M.BATCHES):
        h = float(a[(a.rule == rule) & (a.batch == b)].H.iloc[0])
        T, ev, A, _ = design(D, b, rule, h)
        e = M.known_weight_mc(T, ev, A, h, 20000, np.random.default_rng([20261804, k]))
        rows.append(dict(rule=rule, batch=b, H=h, H_over_H0=h / D["H"][b], failures=int((T <= h).sum()), naive=e[:, 0].mean(),
                         naive_mcse=M.mcse(e[:, 0]), known=e[:, 1].mean(), known_mcse=M.mcse(e[:, 1])))
    M.save(out, "longest_passing_horizon", rows)
    hor = {b: [("H0", float(D["H"][b]))] for b in M.BATCHES}
    for r in rows:
        if r["rule"] == AUDIT[0] and r["H_over_H0"] < 0.999:
            hor[r["batch"]].append(("longest", r["H"]))
    Z.horizons = lambda _D: hor
    Z.part_candidates(D, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["rules", "loss", "audit", "enlarged", "candidates"])
    a = ap.parse_args()
    root = HERE.parent
    out = root / "results" / "rule_checks"
    out.mkdir(parents=True, exist_ok=True)
    D = mc.load_matr_design(root / "results" / "derived_trajectories.npz", root)
    for n, f in (("rules", part_rules), ("loss", part_loss), ("audit", part_audit), ("enlarged", part_enlarged), ("candidates", part_candidates)):
        if a.part in (None, n):
            f(D, out)
