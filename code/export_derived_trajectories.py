#!/usr/bin/env python3
"""Export results/derived_trajectories.npz, the input of every analysis that needs no raw data.

The file holds, per unit, the end-of-life time, the batch or condition label, and derived signals:

* MATR (124 cells): the causal log-IR-ratio signal used by the policy, the raw IR series,
  and the causal Tmax signal;
* XJTU-SY (15 bearings): the horizontal-RMS trajectory.

Before writing, the script rebuilds the policy design from these signals and compares it with
results/matr_primary/policy_design.json (scale, threshold, batch baselines, horizons, and
complete-data RMST) and checks the XJTU horizon (161 records). It stops if any check fails.

Usage:
    python code/export_derived_trajectories.py --root . --matr DATA/MATR --xjtu DATA/XJTU-SY

Use --skip-xjtu or --skip-matr to export one dataset.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from src.sensitivity_common import build_tmax  # noqa: E402
from src.matr_ipcw import (  # noqa: E402
    build_ir_signal, calibrate_lambda0, standardize_policy_paths,
)


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def export_matr(root: Path, matr: Path, out: dict) -> None:
    primary = _load(HERE / "matr_primary_analysis.py", "primary_mod")
    audit = primary._load_audit_module(root)

    endpoint = [r for r in primary._read_csv(root / "results" / "matr_cohort" / "endpoint_review.csv")
                if primary._as_bool(r["primary_IR_cohort"])]
    if len(endpoint) != 124:
        raise RuntimeError(f"expected 124 primary cells, found {len(endpoint)}")
    cells = audit.harmonize(audit.read_raw_cells(matr, []))
    by_id = {c.unit_id: c for c in cells}

    ids, batches, life, ir_sig, ir_raw, tmax_sig = [], [], [], [], [], []
    for row in sorted(endpoint, key=lambda r: r["unit_id"]):
        uid = row["unit_id"]
        cell = by_id[uid]
        T = int(float(row["author_reconstructed_lifetime"]))
        ir = np.asarray(cell.arrays.get("IR", []), float)
        ids.append(uid)
        batches.append(row["batch_label"])
        life.append(T)
        ir_raw.append(ir)
        ir_sig.append(build_ir_signal(ir, T, baseline_cycles=50, smooth_window=5))
        tmax_sig.append(build_tmax(cell.arrays.get("Tmax", []), T, 50, 5))

    # Check against the archived primary policy design before writing anything.
    design = json.loads((root / "results" / "matr_primary" / "policy_design.json").read_text("utf-8"))
    z, scale, tau = standardize_policy_paths(ir_sig, policy_start=50)
    problems = []
    if abs(scale - design["policy_scale_value"]) > 1e-12:
        problems.append(f"scale {scale} != {design['policy_scale_value']}")
    if abs(tau - design["tau"]) > 1e-12:
        problems.append(f"tau {tau} != {design['tau']}")
    lab = np.asarray(batches, object)
    life_arr = np.asarray(life, float)
    for b, lam_pub in design["lambda0_by_beta_batch"]["1.0"].items():
        idx = np.flatnonzero(lab == b)
        lam = calibrate_lambda0([z[i] for i in idx], 1.0, tau, 0.40, policy_start=50)
        if abs(lam / lam_pub - 1.0) > 1e-9:
            problems.append(f"lambda0[{b}] {lam} != {lam_pub}")
        H = float(np.median(life_arr[idx]))
        if H != design["horizons"][b]:
            problems.append(f"H[{b}] {H} != {design['horizons'][b]}")
        truth = float(np.mean(np.minimum(life_arr[idx], H)))
        if abs(truth - design["truth_net_rmst"][b]) > 1e-9:
            problems.append(f"truth[{b}] {truth} != {design['truth_net_rmst'][b]}")
    if problems:
        raise RuntimeError("MATR export does not match the archived primary design: " + "; ".join(problems))
    print(f"MATR: 124 cells match the archived primary policy design (scale={scale:.6g}, tau={tau:.6g})")

    out["matr_unit_id"] = np.asarray(ids)
    out["matr_batch"] = np.asarray(batches)
    out["matr_lifetime"] = life_arr
    out["matr_ir_signal"] = np.asarray(ir_sig, dtype=object)
    out["matr_ir_raw"] = np.asarray(ir_raw, dtype=object)
    out["matr_tmax_signal"] = np.asarray(tmax_sig, dtype=object)


def export_xjtu(xjtu: Path, out: dict) -> None:
    from src.data_xjtu import health_threshold, infer_xjtu_conditions, load_all_hi
    trajs, names = load_all_hi(str(xjtu))
    if len(trajs) != 15:
        raise RuntimeError(f"expected 15 XJTU bearings, found {len(trajs)}")
    H = float(np.quantile([len(h) for h in trajs], 0.5))
    if H != 161.0:
        raise RuntimeError(f"XJTU median trajectory length {H} != 161")
    tau = float(health_threshold(trajs, 70.0, "unit"))
    print(f"XJTU: 15 bearings, H={H:g}, tau={tau:.6g}")
    out["xjtu_name"] = np.asarray([str(n) for n in names])
    out["xjtu_condition"] = np.asarray(infer_xjtu_conditions(names)).astype(str)
    out["xjtu_rms"] = np.asarray([np.asarray(h, float) for h in trajs], dtype=object)
    out["xjtu_tau_unit_p70"] = np.asarray(tau)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--matr", type=Path)
    p.add_argument("--xjtu", type=Path)
    p.add_argument("--skip-matr", action="store_true")
    p.add_argument("--skip-xjtu", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    root = a.root.resolve()
    out: dict = {}
    if not a.skip_matr:
        if a.matr is None:
            p.error("--matr is required unless --skip-matr is given")
        export_matr(root, a.matr.resolve(), out)
    if not a.skip_xjtu:
        if a.xjtu is None:
            p.error("--xjtu is required unless --skip-xjtu is given")
        export_xjtu(a.xjtu.resolve(), out)
    path = a.out or (root / "results" / "derived_trajectories.npz")
    np.savez_compressed(path, **out)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB), sha256 {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
