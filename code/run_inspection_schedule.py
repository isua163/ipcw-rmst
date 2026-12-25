#!/usr/bin/env python3
"""Known-weight bias by inspection interval, averaged over inspection schedules (Section 5.3; Figure 3A; Table S15, Panel B).

A periodic policy needs a first inspection as well as an interval. The policies of Table S15, Panel A, start at cycle 51. Here
the first inspection runs over every cycle 51, ..., 50 + interval. The centering constant is recomputed on the
inspected epochs and the baseline hazard recalibrated to 40% replacement for every schedule, as in
run_bias_by_policy.py. For each failure up to H_0 the script records its replacement probability before failure.

schedule_sweep.csv   one row per policy, first inspection, and batch
schedule_summary.csv means and ranges over schedules
terminal_rise.csv    rise of the signal over the last 25 and 50 cycles before the last decision epoch, cells failing by H_0

Reads results/derived_trajectories.npz and results/matr_primary/ (no raw data) and writes
results/inspection_schedule/. Run from the repository root (about 1 min):

    python code/run_inspection_schedule.py

Seed: [20261902, beta, interval, first inspection - 51, batch]; 20,000 exact-law replications per row.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_bias_by_policy as rc  # noqa: E402

M, mc, core, RUN_IN, AMAX = rc.M, rc.mc, rc.core, rc.RUN_IN, rc.AMAX
RULES = [(4.0, i) for i in (1, 5, 10, 25, 50, 75)] + [(1.0, i) for i in (1, 25, 50)]
R = 20000


def epochs(n, interval, shift):
    return np.arange(RUN_IN + shift, n - 1, interval)


def design(D, b, beta, interval, shift, tau):
    cum, tot = [], []
    for g in D["idx"][b]:
        z = D["z"][g]
        m = np.zeros(len(z))
        ix = epochs(len(z), interval, shift)
        m[ix] = np.exp(beta * (z[ix] - tau))
        c = np.zeros(len(z) + 1)
        c[2:] = np.cumsum(m[:-1])
        cum.append(c)
        tot.append(m[ix].sum())
    lam = rc.calibrate(np.asarray(tot), 0.40)
    T = D["life"][D["idx"][b]].astype(int)
    ev = np.unique(T[T <= D["H"][b]])
    A = np.full((len(T), len(ev)), np.nan)
    for i, c in enumerate(cum):
        on = T[i] >= ev
        A[i, on] = np.minimum(lam * c[ev[on]], AMAX)
    return T, ev, A, lam


def main():
    root = HERE.parent
    out = root / "results" / "inspection_schedule"
    out.mkdir(parents=True, exist_ok=True)
    D = mc.load_matr_design(root / "results" / "derived_trajectories.npz", root)
    zs = [D["z"][i] for i in np.argsort(np.asarray(D["ids"], object))]
    s15 = pd.read_csv(root / "results" / "rule_checks" / "rules.csv").set_index(["rule", "batch"])
    names = {(4.0, 1): "per-cycle, beta=4", (4.0, 25): "every 25, beta=4", (4.0, 50): "every 50, beta=4",
             (1.0, 1): "per-cycle, beta=1", (1.0, 25): "every 25, beta=1"}
    rows = []
    for beta, iv in RULES:
        for s in range(iv):
            tau = float(core.unit_equal_quantile([z[epochs(len(z), iv, s)] for z in zs], 0.70))
            for j, b in enumerate(M.BATCHES):
                T, ev, A, lam = design(D, b, beta, iv, s, tau)
                if s == 0 and (beta, iv) in names:
                    assert abs(lam / s15.lam[names[beta, iv], b] - 1) < 1e-7
                e = M.known_weight_mc(T, ev, A, D["H"][b], R, np.random.default_rng([20261902, int(beta), iv, s, j]))
                i, c = np.where(T[:, None] == ev)
                p, k = -np.expm1(-A[i, c]), (~np.isnan(A)).sum(0)[c]
                rows.append(dict(beta=beta, interval=iv, first_inspection=RUN_IN + 1 + s, batch=b, baseline_hazard=lam,
                                 level_even_odds=math.log(math.log(2) / lam) / beta, naive=e[:, 0].mean(), known=e[:, 1].mean(),
                                 known_mcse=M.mcse(e[:, 1]), failures=len(p), masked=int((np.expm1(A[i, c]) / k > 0.1).sum()),
                                 p_above_99=int((p > 0.99).sum()), p_5_to_95=int(((p >= 0.05) & (p <= 0.95)).sum()), p_below_5=int((p < 0.05).sum())))
        print(beta, iv, flush=True)
    d = pd.DataFrame(rows)
    d["share"] = 100 * d.known / d.naive
    d.to_csv(out / "schedule_sweep.csv", index=False)
    g = d.groupby(["beta", "interval", "batch"], sort=False)
    a = g.agg(schedules=("share", "size"), naive=("naive", "mean"), known=("known", "mean"), known_min=("known", "min"), known_max=("known", "max"),
              share_min=("share", "min"), share_max=("share", "max"), masked=("masked", "mean"), masked_min=("masked", "min"), masked_max=("masked", "max"),
              p_above_99=("p_above_99", "mean"), p_5_to_95=("p_5_to_95", "mean"), p_below_5=("p_below_5", "mean"),
              level_even_odds=("level_even_odds", "mean"), hazard_median=("baseline_hazard", "median")).reset_index()
    a.insert(6, "share", 100 * a.known / a.naive)
    a.to_csv(out / "schedule_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(a.round(3).to_string(index=False))
    t = []
    for b in M.BATCHES:
        z = [D["z"][q] for q in D["idx"][b] if D["life"][q] <= D["H"][b]]
        t.append(dict(batch=b, cells=len(z), **{f"rise_{w}": float(np.median([x[-2] - x[-2 - w] for x in z])) for w in (25, 50)}))
    pd.DataFrame(t).to_csv(out / "terminal_rise.csv", index=False)
    print(pd.DataFrame(t).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
