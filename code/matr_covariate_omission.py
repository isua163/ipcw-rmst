#!/usr/bin/env python3
"""
Omission of the replacement covariate for one ridge value (Section S10.3, Table S30 Panel B).

The imposed policy acts on IR (beta = 1, 40% expected replacement). The cross-fitted censoring
model uses IR, Tmax, or both. For every replication the script writes naive KM, known-weight
IPCW-KM, and the three fitted IPCW-KM estimates. The horizon is the batch median lifetime
rounded to a full cycle, and replication r uses the seed 20260724 + 10000019 r.

Called by matr_ridge_grid.py. Table S30 Panel A and Figure 3A-B come from matr_horizon_covariates.py
and matr_insample_specification.py, which use the paired replications of Table 4.

Usage:
    python code/matr_covariate_omission.py --root . --matr DATA/MATR --R 200 --ridge-slope 16 --out-dir OUT
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from matr_primary_analysis import _as_bool, _load_audit_module, _read_csv  # noqa: E402
from src._survival import km, rmrl_from_survival  # noqa: E402
from src.covariate_model import crossfit_censor_cumhaz  # noqa: E402
from src.matr_ipcw import (  # noqa: E402
    build_ir_signal, calibrate_lambda0, overlay_from_uniforms, standardize_policy_paths, weighted_product_limit,
)
from src.sensitivity_common import build_tmax  # noqa: E402

BATCHES = ("MATR-05-12", "MATR-06-30", "MATR-04-12")
RUN_IN = 50


def load_cohort(root: Path, matr: Path):
    """Unit ids, batches, lifetimes, and the raw IR and Tmax signals, ordered by unit id."""
    rows = [r for r in _read_csv(root / "results" / "matr_cohort" / "endpoint_review.csv") if _as_bool(r["primary_IR_cohort"])]
    if len(rows) != 124:
        raise RuntimeError(f"expected 124 cells, got {len(rows)}")
    reader = _load_audit_module(root)
    cells = {c.unit_id: c for c in reader.harmonize(reader.read_raw_cells(matr, []))}
    ids, batches, life, ir, tmax = [], [], [], [], []
    for r in sorted(rows, key=lambda x: x["unit_id"]):
        T = int(float(r["author_reconstructed_lifetime"]))
        arrays = cells[r["unit_id"]].arrays
        ids.append(r["unit_id"])
        batches.append(r["batch_label"])
        life.append(T)
        ir.append(build_ir_signal(arrays.get("IR", []), T, RUN_IN, 5))
        tmax.append(build_tmax(arrays.get("Tmax", []), T, RUN_IN, 5))
    return ids, np.asarray(batches, object), np.asarray(life, float), ir, tmax


def rmst(curve, H):
    return float(rmrl_from_survival(curve[0], curve[1], 0.0, H))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--matr", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--fold-assignment", type=Path, default=None, help="default results/matr_primary/fold_assignment.csv")
    ap.add_argument("--R", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20260724)
    ap.add_argument("--ridge-slope", type=float, default=16.0)
    a = ap.parse_args()
    root, out = a.root.resolve(), a.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    ids, batches, life, ir, tmax = load_cohort(root, a.matr.resolve())
    fold_csv = a.fold_assignment or root / "results" / "matr_primary" / "fold_assignment.csv"
    fold_by_id = {r["unit_id"]: int(r["fold"]) for r in _read_csv(fold_csv)}
    folds = np.asarray([fold_by_id[u] for u in ids], int)
    z, _, tau = standardize_policy_paths(ir, policy_start=RUN_IN)
    zt, _, _ = standardize_policy_paths(tmax, policy_start=RUN_IN)
    covariates = {"IR-only": [x[:, None] for x in z], "Tmax-only": [x[:, None] for x in zt],
                  "IR+Tmax": [np.column_stack([x, y]) for x, y in zip(z, zt)]}
    index = {b: np.flatnonzero(batches == b) for b in BATCHES}
    lam = {b: calibrate_lambda0([z[i] for i in ix], 1.0, tau, 0.40, policy_start=RUN_IN) for b, ix in index.items()}

    rows = []
    for rep in range(a.R):
        rng = np.random.default_rng(a.seed + 10000019 * rep)
        uniforms = [rng.random(max(len(p) - 1, 0)) for p in z]
        for b, ix in index.items():
            H = int(round(float(np.median(life[ix]))))
            truth = float(np.mean(np.minimum(life[ix], H)))
            t, e, _, known = overlay_from_uniforms([z[i] for i in ix], 1.0, tau, lam[b], [uniforms[i] for i in ix],
                                                   policy_start=RUN_IN)
            values = [("policy_IR", "naive", rmst(km(t, e), H)),
                      ("policy_IR", "oracle_product_limit", rmst(weighted_product_limit(t, e, known), H))]
            for name, paths in covariates.items():
                observed = [paths[i][:int(round(T))] for i, T in zip(ix, t)]
                cum, _ = crossfit_censor_cumhaz(observed, t, e, folds[ix], RUN_IN, a.ridge_slope)
                values.append((name, "crossfit_tv_ipcw", rmst(weighted_product_limit(t, e, cum), H)))
            for name, estimator, v in values:
                rows.append(dict(replicate=rep, batch=b, n_units=len(ix), H=H, truth=truth,
                                 realized_censor=float(np.mean(e == 0)), signal_set=name, estimator=estimator,
                                 estimate=v, bias_pct=100 * (v - truth) / truth))
        print(f"replicate {rep + 1}/{a.R}", flush=True)

    d = pd.DataFrame(rows)
    d.to_csv(out / "replicates.csv", index=False)
    g = d.groupby(["batch", "signal_set", "estimator"]).bias_pct
    s = pd.DataFrame({"n": g.size(), "mean": g.mean(), "sd": g.std(ddof=1).fillna(0.0)})
    s["mcse"] = s["sd"] / np.sqrt(s.n)
    s["p2p5"], s["median"], s["p97p5"] = g.quantile(0.025), g.median(), g.quantile(0.975)
    s.reset_index().to_csv(out / "summary.csv", index=False)
    (out / "report.json").write_text(json.dumps({"R": a.R, "seed": a.seed, "ridge_slope": a.ridge_slope, "lambda0": lam}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
