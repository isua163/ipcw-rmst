#!/usr/bin/env python3
"""Candidate estimators on 20,000 paired replications (Figure S5; Table S29, Panel A; Table S36, Panel B).

Extends the 2,000 paired replications of run_mechanism_checks.py --part paired and run_bias_by_policy.py --part
candidates to 20,000. The random stream is the same (seed 20261002), so the first 2,000 replications are the
archived ones, which the script checks. Horizons: H_0 in every batch, 0.75 H_0 in June, 0.95 H_0 in April (the
longest horizons that meet the tolerance under the moderate policy (beta = 1) at 40% replacement).

Reads results/derived_trajectories.npz, results/matr_primary/, and
results/rule_checks/candidates_by_horizon_replicates.csv (no raw data) and writes results/candidates_20000/.
Run from the repository root (about 20 min on 2 cores):

    python code/run_candidates_20000.py
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# one BLAS thread per worker: with more, two workers compete for the cores and run ten times slower
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_candidate_estimators as Z  # noqa: E402

M, mc, ARMS = Z.M, Z.mc, Z.ARMS
SHORT = {"MATR-06-30": 0.75, "MATR-04-12": 0.95}


def horizons(D):
    h = {b: [("H0", float(D["H"][b]))] for b in M.BATCHES}
    for b, x in SHORT.items():
        h[b].append(("longest", x * float(D["H"][b])))
    return h


def summary(d):
    rows = []
    for (b, lab, H), g in d.groupby(["batch", "horizon", "H"], sort=False):
        best = min((a for a in ARMS if a not in ("known",)), key=lambda a: g[a].abs().mean())
        for a in ARMS:
            dk, db = g[a] - g.known, g[a].abs() - g[best].abs()
            rows.append(dict(batch=b, horizon=lab, H=H, arm=a, replications=len(g), bias=g[a].mean(), mcse=M.mcse(g[a]), mape=g[a].abs().mean(),
                             mape_mcse=M.mcse(g[a].abs()), minus_known=dk.mean(), minus_known_mcse=M.mcse(dk), lowest_mape_arm=best,
                             mape_minus_lowest=db.mean(), mape_minus_lowest_mcse=M.mcse(db)))
    return pd.DataFrame(rows)


def main(R, workers):
    root = HERE.parent
    out = root / "results" / "candidates_20000"
    out.mkdir(parents=True, exist_ok=True)
    D = mc.load_matr_design(root / "results" / "derived_trajectories.npz", root)
    rng = np.random.default_rng(mc.MAIN_SEED)

    def tasks():
        for rep in range(R):
            U = [rng.random(max(len(p) - 1, 0)) for p in D["z"]]
            yield rep, {b: [U[i] for i in D["idx"][b]] for b in M.BATCHES}

    rows, it = [], tasks()
    with ProcessPoolExecutor(workers, initializer=Z._init, initargs=(M._light(D), horizons(D))) as ex:
        while chunk := [t for _, t in zip(range(200), it)]:
            for r in ex.map(Z._worker, chunk, chunksize=10):
                rows.extend(r)
            if (chunk[-1][0] + 1) % 1000 == 0:
                print("replications", chunk[-1][0] + 1, flush=True)
    d = pd.DataFrame(rows)
    old = pd.read_csv(root / "results" / "rule_checks" / "candidates_by_horizon_replicates.csv")
    m = d.merge(old, on=["replicate", "batch", "horizon"], suffixes=("", "_old"))
    assert len(m) == len(old[old.replicate < R])
    for a in ARMS:
        np.testing.assert_allclose(m[a], m[a + "_old"], atol=1e-8)
    d.to_csv(out / "replicates.csv.gz", index=False, compression=dict(method="gzip", mtime=0), float_format="%.8g")
    s = summary(d)
    s.to_csv(out / "summary.csv", index=False)
    print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replications", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    main(a.replications, a.workers)
