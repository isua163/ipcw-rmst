#!/usr/bin/env python3
"""Merge the chunks written by matr_bootstrap_run.py into replicate_results.csv.

The script stops if a key (outer_b, batch_label, beta, inner_r, arm) repeats or if any
requested outer resample, batch, inner replication, or arm is missing.

Usage:
    python code/matr_bootstrap_merge.py --dir results/matr_bootstrap --B 4000 --R-inner 32
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

BATCHES = ("MATR-05-12", "MATR-06-30", "MATR-04-12")
ARMS = ("naive", "oracle_tv_ipcw", "crossfit_tv_ipcw")
KEY = ["outer_b", "batch_label", "beta", "inner_r", "arm"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--B", type=int, default=4000)
    ap.add_argument("--R-inner", type=int, default=32)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--output", type=Path, default=None)
    a = ap.parse_args()
    chunks = sorted(a.dir.glob("replicates_chunk*.csv"))
    if not chunks:
        raise FileNotFoundError(f"no replicates_chunk*.csv in {a.dir}")
    x = pd.concat([pd.read_csv(p) for p in chunks], ignore_index=True)
    x["beta"] = x["beta"].astype(float)
    dup = x.duplicated(KEY)
    if dup.any():
        raise RuntimeError(f"{int(dup.sum())} duplicated keys across chunks, e.g. {x.loc[dup, KEY].head(3).to_dict('records')}")
    y = x[(x.beta == a.beta) & x.arm.isin(ARMS)]
    want = a.B * len(BATCHES) * a.R_inner * len(ARMS)
    have = y.groupby(KEY).ngroups
    missing_outer = sorted(set(range(a.B)) - set(y.outer_b.astype(int)))
    print(f"chunks: {[p.name for p in chunks]}; rows {len(x)}; beta={a.beta} keys {have}/{want}")
    if have != want or missing_outer:
        raise RuntimeError(f"incomplete: {want - have} keys missing; first missing outer resamples {missing_outer[:10]}")
    out = a.output or a.dir / "replicate_results.csv"
    x.to_csv(out, index=False)
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
