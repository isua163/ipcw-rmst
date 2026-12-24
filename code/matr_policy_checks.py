#!/usr/bin/env python3
"""Exact replacement fractions and unit-level check of the policy simulator on MATR
(Table 1, Section S2.3).

1. replacement_fractions.csv, replacement_by_unit.csv: exact probabilities under the imposed
   policy (no simulation) that a cell is replaced before min(T_i, H) and before T_i; the latter
   averages 40% by calibration.
2. calibration_check.csv: for each cell, the frequency over R replications of observation
   continuing to u is compared with the exact G_i(u-) at six times between the end of the
   baseline window and T_i. The cumulative hazard returned to the known-weight estimators is
   also compared with an independent formula.

Usage:
    python code/matr_policy_checks.py --root . --matr DATA/MATR --R 10000
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from src.matr_ipcw import calibrate_lambda0, overlay_from_uniforms, standardize_policy_paths  # noqa: E402

PRIMARY_BATCHES = ("MATR-05-12", "MATR-06-30", "MATR-04-12")


def _load_primary():
    spec = importlib.util.spec_from_file_location("matr_primary", HERE / "matr_primary_analysis.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load matr_primary_analysis.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def log_g_before(z: np.ndarray, beta: float, tau: float, lam0: float, u: int, policy_start: int) -> float:
    """-log G(u-): policy hazard summed over eligible records with time < u (record j has time j+1)."""
    T = len(z)
    last = min(u - 2, T - 2)
    if last < policy_start:
        return 0.0
    eta = beta * (np.asarray(z[policy_start:last + 1], float) - tau)
    return float(lam0 * np.exp(eta).sum())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=HERE.parent)
    ap.add_argument("--matr", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--target-censor", type=float, default=0.40)
    ap.add_argument("--baseline-cycles", type=int, default=50)
    ap.add_argument("--smooth-window", type=int, default=5)
    ap.add_argument("--R", type=int, default=10000, help="policy draws for the calibration check")
    ap.add_argument("--seed", type=int, default=20261218)
    a = ap.parse_args()
    root = a.root.resolve()
    out = (a.out_dir or root / "results" / "matr_policy_checks").resolve()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    P = _load_primary()
    unit_ids, batches, lifetimes, raw_paths = P._load_primary_cohort(root, a.matr.resolve(), a.baseline_cycles, a.smooth_window)
    z_paths, policy_scale, tau = standardize_policy_paths(raw_paths, policy_start=a.baseline_cycles)
    ps = a.baseline_cycles
    labels = np.asarray(batches, object)
    print(f"loaded {len(unit_ids)} cells in {time.time() - t0:.0f} s; policy scale={policy_scale:.6g}; tau={tau:.6g}", flush=True)

    design_path = root / "results" / "matr_primary" / "policy_design.json"
    design = json.loads(design_path.read_text(encoding="utf-8")) if design_path.exists() else None

    unit_rows, batch_rows, cal_rows = [], [], []
    rng = np.random.default_rng(a.seed)
    for batch in PRIMARY_BATCHES:
        idx = np.flatnonzero(labels == batch)
        paths = [z_paths[i] for i in idx]
        T = lifetimes[idx].astype(int)
        H = float(np.median(lifetimes[idx]))
        lam0 = calibrate_lambda0(paths, a.beta, tau, a.target_censor, policy_start=ps)
        if design is not None:
            ref = float(design["lambda0_by_beta_batch"][str(float(a.beta))][batch])
            if not math.isclose(lam0, ref, rel_tol=1e-6):
                raise RuntimeError(f"{batch}: lambda0 {lam0} differs from primary design {ref}")
        p_before, p_whole = [], []
        for k, i in enumerate(idx):
            m = int(math.ceil(min(T[k], H)))
            pb = 1.0 - math.exp(-log_g_before(paths[k], a.beta, tau, lam0, m, ps))
            pw = 1.0 - math.exp(-log_g_before(paths[k], a.beta, tau, lam0, int(T[k]), ps))
            p_before.append(pb); p_whole.append(pw)
            unit_rows.append({"batch": batch, "unit_id": unit_ids[i], "T": int(T[k]), "H": H,
                              "p_replaced_before_min_T_H": pb, "p_replaced_whole_trajectory": pw})
        batch_rows.append({"batch": batch, "n_units": len(idx), "H": H, "lambda0": lam0,
                           "expected_replaced_whole_trajectory": float(np.mean(p_whole)),
                           "expected_replaced_before_min_T_H": float(np.mean(p_before)),
                           "expected_units_replaced_before_min_T_H": float(np.sum(p_before)),
                           "n_units_reaching_H": int(np.sum(T >= H))})

        # unit-level calibration check
        checks = [np.unique(np.round(np.linspace(ps + 2, Tk, 6)).astype(int)) for Tk in T]
        counts = [np.zeros(len(c)) for c in checks]
        max_formula_gap = 0.0
        for r in range(a.R):
            uniforms = [rng.random(len(p)) for p in paths]
            tt, ev, _, before = overlay_from_uniforms(paths, a.beta, tau, lam0, uniforms, policy_start=ps)
            for k in range(len(paths)):
                counts[k] += tt[k] >= checks[k]
            k0 = r % len(paths)
            L = int(tt[k0])
            for u in (L, max(1, L // 2)):
                max_formula_gap = max(max_formula_gap, abs(float(before[k0][u]) - log_g_before(paths[k0], a.beta, tau, lam0, u, ps)))
        zs = []
        for k, i in enumerate(idx):
            for u, cnt in zip(checks[k], counts[k]):
                g = math.exp(-log_g_before(paths[k], a.beta, tau, lam0, int(u), ps))
                f = cnt / a.R
                # normal approximation only where at least 10 draws are expected on each side
                ok = a.R * min(g, 1.0 - g) >= 10.0
                z = (f - g) / math.sqrt(g * (1 - g) / a.R) if ok else float("nan")
                cal_rows.append({"batch": batch, "unit_id": unit_ids[i], "u": int(u), "T": int(T[k]),
                                 "exact_G": g, "empirical_frequency": f, "z": z})
                if not math.isnan(z):
                    zs.append(z)
        zs = np.asarray(zs)
        batch_rows[-1].update({"calibration_draws": a.R, "calibration_checks": int(zs.size),
                               "z_mean": float(zs.mean()), "z_sd": float(zs.std(ddof=1)),
                               "z_max_abs": float(np.abs(zs).max()),
                               "max_abs_logG_formula_gap": max_formula_gap})
        print(f"{batch}: H={H:g}; whole trajectory {np.mean(p_whole):.3f}; before min(T,H) {np.mean(p_before):.3f}; "
              f"z mean {zs.mean():+.3f}, sd {zs.std(ddof=1):.3f}, max|z| {np.abs(zs).max():.2f}; "
              f"formula gap {max_formula_gap:.1e}", flush=True)

    pd.DataFrame(unit_rows).to_csv(out / "replacement_by_unit.csv", index=False)
    pd.DataFrame(batch_rows).to_csv(out / "replacement_fractions.csv", index=False)
    pd.DataFrame(cal_rows).to_csv(out / "calibration_check.csv", index=False)
    (out / "report.json").write_text(json.dumps({
        "analysis": "MATR exact replacement fractions and unit-level policy calibration check",
        "beta": a.beta, "target_censor": a.target_censor, "policy_start": ps, "tau": tau,
        "policy_scale": policy_scale, "R_calibration": a.R, "seed": a.seed,
        "runtime_s": round(time.time() - t0, 1), "batches": batch_rows,
    }, indent=2), encoding="utf-8")
    print("MATR ADDITIONAL CHECKS COMPLETED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
