#!/usr/bin/env python3
"""Share of the bias with known weights from failures with large censoring odds relative to the number at risk (Section S6.2, Table S14).

omega of a failure is the ratio of the censoring odds of the failing unit to the number at risk.
The bias is split over failure times with the telescoping identity of Section S6.1, and the part that arises at
failure times with at least one failure whose omega exceeds 0.1 is reported.

Reads results/derived_trajectories.npz and results/matr_primary/ (no raw data) and writes
results/masked_failures/, where "masked" marks such a failure and "rule" is a replacement policy. Run from the
repository root:

    python code/run_large_censoring_odds.py              # about 4 min on 2 cores
    python code/run_large_censoring_odds.py --part study1

batteries  MATR at H_0 under six policies (200,000 exact-law replications, seed [20261224, 3, policy, batch]).
study1     Simulation Study 1: the runs of run_mechanism_checks.py --part scale behind
           sim1_bias_origin.csv, with the same seeds (20261602).
study2     Simulation Study 2: the samples of run_mechanism_checks.py --part wiener (seed 20261603), with
           20 exact-law replications of each (seed [20261224, 6, scenario, sample, horizon]).
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_mechanism_checks as M  # noqa: E402
import run_bias_by_policy as C  # noqa: E402
import src.matr_ipcw as core  # noqa: E402

mc, sim, rs, fp = M.mc, M.sim, M.rs, M.fp
BATCHES = M.BATCHES
MASK = 0.1
SEED = 20261224
RULES = ("per-cycle, beta=1", "per-cycle, beta=4", "every 25, beta=4", "every 50, beta=4", "every 25, beta=1", "per-cycle, beta=1, 60%")


def hazards_before(T, before, lam, ev):
    A = np.full((len(T), len(ev)), np.nan)
    for i, t in enumerate(T):
        on = t >= ev
        A[i, on] = lam * before[i][ev[on]]
    return A


def draws(T, ev, A, R, rng, chunk=1000):
    """Naive and known-weight hazard increments over R exact-law replications, in chunks."""
    risk = ~np.isnan(A)
    A0 = np.where(risk, A, 0.0)
    W = np.exp(np.minimum(A0, 600.0))   # a unit with a larger hazard is never observed
    F = (T[:, None] == ev)
    WF, WR = W * F, W * risk
    for s in range(0, R, chunk):
        E = rng.exponential(size=(min(chunk, R - s), len(T)))
        o = ((A0[None] < E[:, :, None]) & risk[None]).astype(float)

        def ratio(n, d):
            return np.divide(n, d, out=np.zeros_like(n), where=d > 0)
        yield (ratio(np.einsum("rnj,nj->rj", o, F.astype(float)), o.sum(1)),
               ratio(np.einsum("rnj,nj->rj", o, WF), np.einsum("rnj,nj->rj", o, WR)))


def rmst(lam_hat, ev, H):
    on = ev <= H
    return M.area(np.cumprod(1 - lam_hat[..., on], -1), ev[on], H) if on.any() else np.full(lam_hat.shape[:-1], float(H))


def masking(T, ev, A):
    risk = ~np.isnan(A)
    eta = np.expm1(np.minimum(np.where(risk, A, 0.0), 600.0))
    F = T[:, None] == ev
    k = risk.sum(0)
    return k, F, eta, F & (eta > MASK * k)


def part_batteries(D, out, R=200000, **_):
    rows = []
    for a, rule in enumerate(RULES):
        for c, b in enumerate(BATCHES):
            H = float(D["H"][b])
            T, ev, A, _lam = C.design(D, b, rule, H)
            k, F, _eta, m = masking(T, ev, A)
            lam = F.sum(0) / k
            acc = sum(M.rmst_contributions(h[1], lam, ev, H).sum(0) for h in draws(T, ev, A, R, np.random.default_rng([SEED, 3, a, c])))
            acc = 100 * acc / R / np.minimum(T, H).mean()
            rows.append(dict(rule=rule, batch=b, known=acc.sum(), failures=int(F.sum()), masked=int(m.sum()), share_from_masked=acc[m.any(0)].sum() / acc.sum()))
    M.save(out, "batteries", rows)


# ------------------------------------------------------------------ Simulation Study 1
def _study1(a):
    """The replications of run_mechanism_checks._origin_worker, with the part due to failures with censoring odds above one tenth of the number at risk."""
    name, N, beta, tgt, cohorts, ndraw, seed = a
    rng = np.random.default_rng([seed, 9, N, int(10 * beta), int(100 * tgt)])
    tau, lam0 = sim.calibrate(beta, tgt)
    us = sim.US
    acc, cnt, ratios, per = np.zeros(2), np.zeros(2), [], []
    for _ in range(cohorts):
        T, h = sim.gen(N, rng)
        mu = np.minimum(T, sim.H).mean()
        risk, F = T[:, None] >= us, T[:, None] == us
        k = risk.sum(0)
        lam = np.where(k > 0, F.sum(0) / np.maximum(k, 1), 0.0)
        m = None
        c0 = np.zeros(2)
        for _d in range(ndraw):
            Tt, Dl, Lam, _C = sim.policy(T, h, beta, tau, lam0, rng)
            if m is None:
                eta = np.expm1(np.minimum(Lam[:, :sim.H], 600.0))
                r = (eta / np.maximum(k, 1))[F]
                m = (F & (eta > MASK * k)).any(0)
                cnt += [F.sum(), (r > MASK).sum()]
                ratios.append(r)
            S, _e = rs.wkm_curve(Tt, Dl, Lam)
            prev = np.r_[1.0, S[:-1]]
            lh = np.where(prev > 0, 1 - S / np.where(prev > 0, prev, 1.0), 0.0)
            c = M.rmst_contributions(lh, lam, us, float(sim.H)) * 100 / mu
            c0 += [c.sum(), c[m].sum()]
        acc += c0
        per.append(c0 / ndraw)
    acc /= cohorts * ndraw
    r = np.concatenate(ratios)
    x = np.array(per)
    return dict(setting=name, N=N, beta=beta, target=tgt, known=acc[0], share_from_masked=acc[1] / acc[0], unmasked_bias=acc[0] - acc[1],
                unmasked_mcse=M.mcse(x[:, 0] - x[:, 1]), masked_pct_of_failures=100 * cnt[1] / cnt[0], median_ratio=np.median(r), p90_ratio=np.quantile(r, 0.9))


def part_study1(D, out, workers=2, **_):
    s = M.SEEDS["scale"]
    o = [("reference", 100, 1.0, 0.4), ("small", 15, 1.0, 0.4), ("heavy", 100, 1.0, 0.8), ("steep", 100, 3.0, 0.4), ("severe", 50, 3.0, 0.8),
         ("severe", 25, 3.0, 0.8)]
    with ProcessPoolExecutor(workers) as ex:
        M.save(out, "study1", list(ex.map(_study1, [(*t, 1500, 10, s) for t in o])))


# ------------------------------------------------------------------ Simulation Study 2
def _study2(a):
    """Samples of run_mechanism_checks._wiener_worker; 20 exact-law replications per sample."""
    j, name, r = a
    s = M.WIENER[name]
    rng = np.random.default_rng([M.SEEDS["wiener"], j, r])
    paths, life = fp.first_passage_cohort(s.n, rng, s.sigma_w, s.drift_sd)
    scale = core.unit_equal_iqr_scale([p[:-1] for p in paths])
    z = [p / scale for p in paths]
    tau = core.unit_equal_quantile([q[:-1] for q in z], 0.70)
    lam = core.calibrate_lambda0(z, s.beta, tau, s.target, policy_start=0)
    T = np.asarray(life, int)
    before = [np.r_[0.0, 0.0, np.cumsum(np.exp(s.beta * (q[:-1] - tau)))][: len(q) + 1] for q in z]
    out = []
    last = np.array([s.beta * (q[-2] - tau) for q in z])
    for tag, H in (("median", float(np.median(life))), ("late", 0.88 * float(np.quantile(life, 0.9)))):
        ev = np.unique(T[T <= H])
        A = hazards_before(T, before, lam, ev)
        k, F, eta, m = masking(T, ev, A)
        mu = np.minimum(T, H).mean()
        la = F.sum(0) / k
        c = np.zeros(len(ev))
        nv = 0.0
        for n_, h in draws(T, ev, A, 20, np.random.default_rng([SEED, 6, j, r, tag == "late"])):
            c += M.rmst_contributions(h, la, ev, H).sum(0)
            nv += rmst(n_, ev, H).sum()
        c *= 100 / 20 / mu
        ra = (eta / k)[F]
        out.append(dict(scenario=name, horizon=tag, naive=100 * (nv / 20 / mu - 1), known=c.sum(), known_masked=c[m.any(0)].sum(), failures=int(F.sum()),
                        masked=int(m.sum()), median_ratio=np.median(ra), max_ratio=ra.max(), max_odds=float(eta[F].max()), log_rise=np.median(last[T <= H])))
    return out


def part_study2(D, out, workers=2, R=1000, **_):
    with ProcessPoolExecutor(workers) as ex:
        d = pd.DataFrame([x for r in ex.map(_study2, [(j, n, r) for j, n in enumerate(M.WIENER) for r in range(R)], chunksize=25) for x in r])
    rows = []
    for (n, h), g in d.groupby(["scenario", "horizon"], sort=False):
        rows.append(dict(scenario=n, horizon=h, naive=g.naive.mean(), known=g.known.mean(), known_mcse=M.mcse(g.known), share_of_naive=g.known.mean() / g.naive.mean(),
                         share_from_masked=g.known_masked.sum() / g.known.sum(), failures_per_sample=g.failures.mean(), masked_per_sample=g.masked.mean(),
                         samples_with_masked=(g.masked > 0).mean(), masked_pct_of_failures=100 * g.masked.sum() / g.failures.sum(), median_ratio=g.median_ratio.median(),
                         median_max_ratio=g.max_ratio.median(), median_max_odds=g.max_odds.median(), median_log_rise=g.log_rise.median()))
    M.save(out, "study2", rows)


PARTS = dict(batteries=part_batteries, study1=part_study1, study2=part_study2)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", nargs="+", choices=list(PARTS), default=list(PARTS))
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    root = HERE.parent
    folder = root / "results" / "masked_failures"
    folder.mkdir(parents=True, exist_ok=True)
    DD = mc.load_matr_design(root / "results" / "derived_trajectories.npz", root)
    for name in args.part:
        PARTS[name](DD, folder, workers=args.workers)
