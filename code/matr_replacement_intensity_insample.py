#!/usr/bin/env python3
"""In-sample arm (rho = 0) of the replacement-intensity and baseline-hazard sweeps
(Tables S17 and S18, Figure 5A), on the 200 paired replications (seed 20261002).

Reads results/matr_replacement_intensity/intensity_crossfitted.csv and writes
intensity_summary.csv, which holds all arms.

Usage (about 10 s):
    python code/matr_replacement_intensity_insample.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from src._survival import km, rmrl_from_survival  # noqa: E402
from src.matr_ipcw import (  # noqa: E402
    calibrate_lambda0,
    fit_same_sample_cumhaz,
    overlay_from_uniforms,
    standardize_policy_paths,
    weighted_product_limit,
)

BATCHES = ("MATR-05-12", "MATR-06-30", "MATR-04-12")
RUN_IN = 50
BETA = 1.0
TARGET = 0.40
MAIN_SEED = 20261002
INTENSITY_TARGETS = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60)
BASELINE_MULTIPLIERS = (0.5, 2.0)


def _mcse(x: np.ndarray) -> float:
    arr = np.asarray(x, float)
    arr = arr[np.isfinite(arr)]
    return float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else np.nan


def _run_one_design(args):
    b, des, zb, ub_all, lam, tau_val, H, tr = args
    rows = []
    for rep, ub in enumerate(ub_all):
        times, events, observed, oracle = overlay_from_uniforms(
            zb, BETA, tau_val, lam, ub, policy_start=RUN_IN
        )
        g, s, _ = km(times, events)
        v_naive = float(rmrl_from_survival(g, s, 0.0, H))
        gk, sk = weighted_product_limit(times, events, oracle, weight_cap=None)
        v_known = float(rmrl_from_survival(gk, sk, 0.0, H))
        cum_in, fit_in = fit_same_sample_cumhaz(
            observed, events, policy_start=RUN_IN, ridge_slope=0.0
        )
        gi, si = weighted_product_limit(times, events, cum_in, weight_cap=None)
        v_in = float(rmrl_from_survival(gi, si, 0.0, H))
        rows.append(
            dict(
                replicate=rep,
                batch=b,
                design=des,
                naive=100.0 * (v_naive - tr) / tr,
                known_pl=100.0 * (v_known - tr) / tr,
                insample_rho0=100.0 * (v_in - tr) / tr,
                fit_success=bool(fit_in.success),
                slope=float(fit_in.slope),
            )
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--npz", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    root = args.root.resolve()
    npz_path = (args.npz or root / "results" / "derived_trajectories.npz").resolve()
    policy_json = root / "results" / "matr_primary" / "policy_design.json"
    folder = root / "results" / "matr_replacement_intensity"
    inten_csv = folder / "intensity_crossfitted.csv"

    d = np.load(npz_path, allow_pickle=True)
    batches = [str(x) for x in d["matr_batch"]]
    life = np.asarray(d["matr_lifetime"], float)
    ir = [np.asarray(x, float) for x in d["matr_ir_signal"]]
    z, scale, tau = standardize_policy_paths(ir, policy_start=RUN_IN)

    design_json = json.loads(policy_json.read_text("utf-8"))
    assert abs(scale - design_json["policy_scale_value"]) < 1e-12
    assert abs(tau - design_json["tau"]) < 1e-12

    lab = np.asarray(batches, object)
    idx_map = {b: np.flatnonzero(lab == b) for b in BATCHES}
    lam_ref = {
        b: calibrate_lambda0([z[i] for i in idx_map[b]], BETA, tau, TARGET, policy_start=RUN_IN)
        for b in BATCHES
    }
    H_map = {b: float(np.median(life[idx_map[b]])) for b in BATCHES}
    truth_map = {b: float(np.mean(np.minimum(life[idx_map[b]], H_map[b]))) for b in BATCHES}

    rng = np.random.default_rng(MAIN_SEED)
    all_uniforms = [[rng.random(max(len(p) - 1, 0)) for p in z] for _ in range(200)]

    tasks = []
    for b in BATCHES:
        ix = idx_map[b]
        zb = [z[i] for i in ix]
        ub_all = [[all_uniforms[rep][i] for i in ix] for rep in range(200)]
        H = H_map[b]
        tr = truth_map[b]
        for t in INTENSITY_TARGETS:
            lam = lam_ref[b] if t == TARGET else calibrate_lambda0(zb, BETA, tau, t, policy_start=RUN_IN)
            tasks.append((b, f"target_{t:.2f}", zb, ub_all, lam, tau, H, tr))
        for m in BASELINE_MULTIPLIERS:
            tasks.append((b, f"baseline_x{m:g}", zb, ub_all, m * lam_ref[b], tau, H, tr))

    t0 = time.time()
    all_rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_run_one_design, tasks):
            all_rows.extend(res)
    print(f"Completed 24 batch-designs x 200 paired reps in {time.time() - t0:.1f} s")

    df = pd.DataFrame(all_rows)
    print("All 4,800 in-sample rho=0 fits converged:", bool(df["fit_success"].all()))

    inten_sum = pd.read_csv(inten_csv)
    max_diff_naive, max_diff_known = 0.0, 0.0
    summary_rows = []
    for (b, des), g in df.groupby(["batch", "design"]):
        ref_n = inten_sum[(inten_sum.batch == b) & (inten_sum.design == des) & (inten_sum.arm == "naive")].iloc[0]
        ref_k = inten_sum[(inten_sum.batch == b) & (inten_sum.design == des) & (inten_sum.arm == "known_pl")].iloc[0]
        max_diff_naive = max(max_diff_naive, abs(g["naive"].mean() - ref_n["signed"]))
        max_diff_known = max(max_diff_known, abs(g["known_pl"].mean() - ref_k["signed"]))
        x = g["insample_rho0"]
        d_k, da_k = x - g["known_pl"], x.abs() - g["known_pl"].abs()
        d_n, da_n = x - g["naive"], x.abs() - g["naive"].abs()
        summary_rows.append(
            dict(
                batch=b,
                design=des,
                arm="insample_rho0",
                n=len(x),
                signed=x.mean(),
                signed_mcse=_mcse(x),
                mae=x.abs().mean(),
                mae_mcse=_mcse(x.abs()),
                minus_known_pl_signed=d_k.mean(),
                minus_known_pl_signed_mcse=_mcse(d_k),
                minus_known_pl_abs=da_k.mean(),
                minus_known_pl_abs_mcse=_mcse(da_k),
                minus_naive_signed=d_n.mean(),
                minus_naive_signed_mcse=_mcse(d_n),
                minus_naive_abs=da_n.mean(),
                minus_naive_abs_mcse=_mcse(da_n),
                expected_replacement=ref_n["expected_replacement"],
                realized_replacement=ref_n["realized_replacement"],
            )
        )

    print(f"Reproduction check max |diff|: naive={max_diff_naive:.3e}, known_pl={max_diff_known:.3e}")
    new_sum = pd.DataFrame(summary_rows)

    print("\n=== Table S17 (10%-60%): In-sample rho=0 ===")
    for b in BATCHES:
        print(f"[{b}]")
        sub = new_sum[(new_sum.batch == b) & (new_sum.design.str.startswith("target_"))].sort_values("design")
        for _, r in sub.iterrows():
            print(f"  {r.design}: {r.signed:+.2f} ({r.signed_mcse:.2f})  | MAPE {r.mae:.2f} ({r.mae_mcse:.2f})")

    print("\n=== Table S18 (0.5x, 1.0x, 2.0x): In-sample rho=0 ===")
    for b in BATCHES:
        print(f"[{b}]")
        for des in ("baseline_x0.5", "target_0.40", "baseline_x2"):
            r = new_sum[(new_sum.batch == b) & (new_sum.design == des)].iloc[0]
            print(f"  {des:14s}: {r.signed:+.2f} ({r.signed_mcse:.2f})  | MAPE {r.mae:.2f} ({r.mae_mcse:.2f})")

    all_arms = pd.concat([inten_sum, new_sum], ignore_index=True)
    all_arms.to_csv(folder / "intensity_summary.csv", index=False)
    print(f"wrote {folder / 'intensity_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
