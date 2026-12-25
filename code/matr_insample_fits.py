#!/usr/bin/env python3
"""In-sample censoring models on the 200 paired MATR replications (Table 4, Figure 3C-D, Tables S19 and S37).

1. In-sample IPCW-KM with ridge 0, 1, 2, 4, 16, 64, the Jeffreys-prior penalty, and ridge 0
   with weights truncated at 10 and 20, on the replications of matr_estimators.py
   (seed 20261002).
2. Relative bias at 0.6, 0.8, and 1.0 H_0 for all arms, reusing the cross-fitted arms of
   results/matr_estimators/paired_replicates.csv, with the exact [H - RMTL_1(H)] minus net RMST.

Usage:
    python code/matr_insample_fits.py --root . --npz results/derived_trajectories.npz
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from first_passage_simulation import fit_cloglog_firth  # noqa: E402
from src._survival import km, rmrl_from_survival  # noqa: E402
from src.matr_ipcw import (  # noqa: E402
    calibrate_lambda0, exact_crude_rmst, fit_same_sample_cumhaz,
    fitted_cumhaz_before, ht_ipcw_rmst, overlay_from_uniforms,
    person_period, standardize_policy_paths, weighted_product_limit,
)
from src.weights import relative_weights  # noqa: E402

BATCHES = ("MATR-05-12", "MATR-06-30", "MATR-04-12")
SHORT = {"MATR-05-12": "May", "MATR-06-30": "June", "MATR-04-12": "April"}
RUN_IN = 50
BETA = 1.0
TARGET = 0.40
H_FRACTIONS = (0.6, 0.8, 1.0)
RIDGES = (0.0, 1.0, 2.0, 4.0, 16.0, 64.0)


def mcse(x: pd.Series | np.ndarray) -> float:
    arr = np.asarray(x, float)
    arr = arr[np.isfinite(arr)]
    return float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else np.nan


def rmst_curve(grid, surv, horizons):
    return [float(rmrl_from_survival(grid, surv, 0.0, float(h))) for h in horizons]


def weighted_rmst(times, events, cum, horizons, cap=None):
    grid, surv = weighted_product_limit(times, events, cum, weight_cap=cap)
    return rmst_curve(grid, surv, horizons)


def fail_time_tail_diagnostics(times, events, cum, H):
    """Event-time diagnostics up to H, plus whether the largest log-weight lands on a failing unit."""
    tt = np.asarray(times, float)
    ev = np.asarray(events, int)
    fails = np.unique(tt[(ev == 1) & (tt <= H)])
    if fails.size == 0:
        return dict(min_n=np.nan, min_ess=np.nan, max_logw=np.nan,
                    max_weight=np.nan, max_inc=np.nan, largest_on_fail=np.nan)
    min_n, min_ess, max_logw, max_inc = 1e9, 1.0, -np.inf, 0.0
    largest_on_fail = False
    for u0 in fails:
        u = int(u0)
        idx = np.flatnonzero(tt >= u0)
        logw = np.array([cum[i][min(u, len(cum[i]) - 1)] for i in idx], float)
        w = relative_weights(logw, None)
        dead = (tt[idx] == u0) & (ev[idx] == 1)
        min_n = min(min_n, len(idx))
        min_ess = min(min_ess, float(w.sum() ** 2 / (len(idx) * (w ** 2).sum())))
        pos = int(np.argmax(logw))
        if float(logw[pos]) > max_logw:
            max_logw = float(logw[pos])
            # Check if any unit tying for max_logw at this event time is failing
            largest_on_fail = bool(np.any(dead[logw >= max_logw - 1e-12]))
        max_inc = max(max_inc, float(w[dead].sum() / w.sum()))
    max_w = float(np.exp(min(max_logw, 700.0))) if np.isfinite(max_logw) else np.nan
    return dict(min_n=int(min_n), min_ess=min_ess, max_logw=max_logw,
                max_weight=max_w, max_inc=max_inc, largest_on_fail=float(largest_on_fail))


def load_design_from_npz(npz_path: Path, root: Path):
    d = np.load(npz_path, allow_pickle=True)
    ids = [str(x) for x in d["matr_unit_id"]]
    batches = [str(x) for x in d["matr_batch"]]
    life = np.asarray(d["matr_lifetime"], float)
    ir = [np.asarray(x, float) for x in d["matr_ir_signal"]]
    z, scale, tau = standardize_policy_paths(ir, policy_start=RUN_IN)

    design_json = root / "results" / "matr_primary" / "policy_design.json"
    if design_json.exists():
        design = json.loads(design_json.read_text("utf-8"))
        assert abs(scale - design["policy_scale_value"]) < 1e-12, "policy_scale_value mismatch"
        assert abs(tau - design["tau"]) < 1e-12, "tau mismatch"
    else:
        design = None

    lab = np.asarray(batches, object)
    lam, H, truth, idx, exact_gaps = {}, {}, {}, {}, []
    for b in BATCHES:
        ix = np.flatnonzero(lab == b)
        idx[b] = ix
        zb = [z[i] for i in ix]
        lam[b] = calibrate_lambda0(zb, BETA, tau, TARGET, policy_start=RUN_IN)
        if design is not None:
            assert abs(lam[b] / design["lambda0_by_beta_batch"]["1.0"][b] - 1.0) < 1e-9, f"lambda0 mismatch {b}"
        H[b] = float(np.median(life[ix]))
        truth[b] = {}
        for f in H_FRACTIONS:
            hf = f * H[b]
            tr = float(np.mean(np.minimum(life[ix], hf)))
            truth[b][f] = tr
            crude, _ = exact_crude_rmst(zb, BETA, tau, lam[b], hf, policy_start=RUN_IN)
            exact_gaps.append(dict(
                batch=b, batch_short=SHORT[b], h_frac=f, H=hf,
                net_rmst=tr, H_minus_RMTL1=crude,
                estimand_gap_cycles=crude - tr,
                estimand_gap_pct=100.0 * (crude - tr) / tr,
            ))
    return dict(ids=ids, z=z, life=life, lam=lam, H=H, truth=truth, idx=idx,
                tau=tau, exact_gaps=pd.DataFrame(exact_gaps))


def run_insample(D: dict, R: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    z, tau = D["z"], D["tau"]
    out_rows, diag_rows = [], []
    t0 = time.time()

    for rep in range(R):
        uniforms = [rng.random(max(len(p) - 1, 0)) for p in z]
        for b in BATCHES:
            ix = D["idx"][b]
            zb = [z[i] for i in ix]
            ub = [uniforms[i] for i in ix]
            times, events, observed, oracle = overlay_from_uniforms(
                zb, BETA, tau, D["lam"][b], ub, policy_start=RUN_IN
            )
            hs = [f * D["H"][b] for f in H_FRACTIONS]

            def emit(arm, vals, slope=np.nan, cum=None):
                for f, h, v in zip(H_FRACTIONS, hs, vals):
                    tr = D["truth"][b][f]
                    out_rows.append(dict(
                        replicate=rep, batch=b, h_frac=f, H=h, arm=arm,
                        estimate=v, signed_pct=100.0 * (v - tr) / tr, slope=slope,
                    ))
                if cum is not None:
                    dg = fail_time_tail_diagnostics(times, events, cum, D["H"][b])
                    dg.update(replicate=rep, batch=b, arm=arm, slope=slope)
                    diag_rows.append(dg)

            grid, surv, _ = km(times, events)
            emit("naive", rmst_curve(grid, surv, hs))
            emit("known_pl", weighted_rmst(times, events, oracle, hs), cum=oracle)
            emit("known_ht", [ht_ipcw_rmst(times, events, oracle, h) for h in hs])

            for rho in RIDGES:
                cum, fit = fit_same_sample_cumhaz(observed, events, policy_start=RUN_IN, ridge_slope=rho)
                arm_name = f"insample_ridge{rho:g}"
                emit(arm_name, weighted_rmst(times, events, cum, hs), fit.slope, cum)
                if rho == 0.0:
                    emit("insample_ridge0_cap10", weighted_rmst(times, events, cum, hs, cap=10.0), fit.slope)
                    emit("insample_ridge0_cap20", weighted_rmst(times, events, cum, hs, cap=20.0), fit.slope)

            x, y = person_period(observed, events, policy_start=RUN_IN)
            a_f, g_f, ok = fit_cloglog_firth(x, y)
            if not ok:
                raise RuntimeError(f"In-sample Firth fit failed at rep={rep}, batch={b}")
            cum_f = [fitted_cumhaz_before(p, a_f, g_f, policy_start=RUN_IN) for p in observed]
            emit("insample_firth", weighted_rmst(times, events, cum_f, hs), g_f, cum_f)

        if (rep + 1) % 25 == 0 or rep == R - 1:
            print(f"in-sample CRN replicate {rep + 1}/{R}  ({time.time() - t0:.1f} s)", flush=True)

    return pd.DataFrame(out_rows), pd.DataFrame(diag_rows)


def summarize_insample_vs_crossfit(df_in: pd.DataFrame, diag_in: pd.DataFrame,
                                   archive_pr: pd.DataFrame | None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Summarize H_0 in-sample performance, tail-weight attribution, and paired diff vs cross-fitting."""
    w_in = df_in[df_in.h_frac == 1.0].pivot_table(index=["batch", "replicate"], columns="arm", values="signed_pct")
    w_cf = None
    checks = []
    if archive_pr is not None:
        w_cf = archive_pr[archive_pr.h_frac == 1.0].pivot_table(index=["batch", "replicate"], columns="arm", values="signed_pct")
        # Exact reproduction check on naive and known_pl
        for chk_arm in ("naive", "known_pl", "known_ht"):
            if chk_arm in w_cf.columns and chk_arm in w_in.columns:
                common = w_in[chk_arm].index.intersection(w_cf[chk_arm].index)
                diff = (w_in.loc[common, chk_arm] - w_cf.loc[common, chk_arm]).abs().max()
                checks.append(dict(arm=chk_arm, n_paired=len(common), max_abs_diff_pct=float(diff)))

    map_cf = {
        "insample_ridge0": "ridge0",
        "insample_ridge0_cap10": "ridge0_cap10",
        "insample_ridge1": "ridge1",
        "insample_ridge2": "ridge2",
        "insample_ridge4": "ridge4",
        "insample_ridge16": "ridge16",
        "insample_ridge64": "ridge64",
        "insample_firth": "firth",
    }

    summary_rows, tail_rows = [], []
    for b in BATCHES:
        db = w_in.loc[b]
        for arm in db.columns:
            x = db[arm]
            row = dict(
                batch=b, batch_short=SHORT[b], arm=arm, n=len(x),
                rel_bias=x.mean(), mcse=mcse(x),
                mape=x.abs().mean(), mape_mcse=mcse(x.abs()),
            )
            if arm != "naive":
                d_known = x - db["known_pl"]
                d_naive = x - db["naive"]
                da_naive = x.abs() - db["naive"].abs()
                row.update(
                    minus_known_pl=d_known.mean(), minus_known_pl_mcse=mcse(d_known),
                    minus_naive=d_naive.mean(), minus_naive_mcse=mcse(d_naive),
                    abs_minus_naive=da_naive.mean(), abs_minus_naive_mcse=mcse(da_naive),
                )
            if w_cf is not None and arm in map_cf and map_cf[arm] in w_cf.columns:
                cf_arm = map_cf[arm]
                cf_s = w_cf.loc[b, cf_arm].reindex(db.index)
                if cf_s.notna().all():
                    d_cf = x - cf_s
                    da_cf = x.abs() - cf_s.abs()
                    row.update(
                        cf_rel_bias=cf_s.mean(), cf_mape=cf_s.abs().mean(),
                        insample_minus_cf=d_cf.mean(), insample_minus_cf_mcse=mcse(d_cf),
                        insample_minus_cf_abs=da_cf.mean(), insample_minus_cf_abs_mcse=mcse(da_cf),
                    )
            summary_rows.append(row)

        # Contribution of the largest weights
        dg_b = diag_in[diag_in.batch == b]
        for arm, g in dg_b.groupby("arm", sort=False):
            g = g.set_index("replicate")
            cmodel = (db[arm] - db["known_pl"]).reindex(g.index)
            gt10 = g["max_weight"] > 10.0
            gt1000 = g["max_weight"] > 1000.0
            tail_rows.append(dict(
                batch=b, batch_short=SHORT[b], arm=arm,
                mean_slope=g["slope"].mean(),
                median_min_ess=g["min_ess"].median(),
                p05_min_ess=g["min_ess"].quantile(0.05),
                max_weight_overall=g["max_weight"].max(),
                max_logw_overall=g["max_logw"].max(),
                max_inc_overall=g["max_inc"].max(),
                frac_largest_on_fail=g["largest_on_fail"].mean(),
                n_maxw_gt10=int(gt10.sum()),
                n_maxw_gt1000=int(gt1000.sum()),
                cmodel_bias_total_pp=float(cmodel.mean()),
                cmodel_contrib_gt10_pp=float(cmodel[gt10].sum() / len(cmodel)),
                cmodel_min_pp=float(cmodel.min()),
                cmodel_max_pp=float(cmodel.max()),
            ))

    return pd.DataFrame(summary_rows), pd.DataFrame(tail_rows), pd.DataFrame(checks)


def summarize_horizon_multipenalty(df_in: pd.DataFrame, archive_pr: pd.DataFrame | None,
                                   exact_gaps: pd.DataFrame) -> pd.DataFrame:
    """Multi-penalty horizon sensitivity (0.6, 0.8, 1.0 H0) on the 200 paired CRN draws."""
    frames = [df_in[["replicate", "batch", "h_frac", "H", "arm", "signed_pct"]]]
    if archive_pr is not None:
        keep_cf = ["ridge0", "ridge0_cap10", "ridge4", "ridge16", "firth", "nested"]
        sub = archive_pr[archive_pr.arm.isin(keep_cf)][["replicate", "batch", "h_frac", "H", "arm", "signed_pct"]].copy()
        sub["arm"] = "crossfit_" + sub["arm"]
        frames.append(sub)
    comb = pd.concat(frames, ignore_index=True)

    rows = []
    for (b, f), g in comb.groupby(["batch", "h_frac"], sort=False):
        wide = g.pivot_table(index="replicate", columns="arm", values="signed_pct")
        for arm in wide.columns:
            x = wide[arm].dropna()
            r = dict(
                batch=b, batch_short=SHORT[b], h_frac=f,
                H=float(g["H"].iloc[0]), arm=arm, n=len(x),
                rel_bias=x.mean(), mcse=mcse(x),
                mape=x.abs().mean(), mape_mcse=mcse(x.abs()),
            )
            if "known_pl" in wide.columns and arm not in ("naive", "known_pl", "known_ht"):
                d = x - wide["known_pl"].reindex(x.index)
                r["cmodel_bias_pp"] = d.mean()
                r["cmodel_mcse_pp"] = mcse(d)
            rows.append(r)
    out = pd.DataFrame(rows).merge(
        exact_gaps[["batch", "h_frac", "net_rmst", "estimand_gap_cycles", "estimand_gap_pct"]],
        on=["batch", "h_frac"], how="left",
    )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--npz", type=Path, default=None, help="default <root>/results/derived_trajectories.npz")
    ap.add_argument("--out", type=Path, default=None, help="default <root>/results/matr_insample_fits")
    ap.add_argument("--R", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261002)
    a = ap.parse_args()

    root = a.root.resolve()
    npz_path = (a.npz or root / "results" / "derived_trajectories.npz").resolve()
    if not npz_path.exists() and (root / "derived_trajectories.npz").exists():
        npz_path = (root / "derived_trajectories.npz").resolve()
    out = (a.out or root / "results" / "matr_insample_fits").resolve()
    out.mkdir(parents=True, exist_ok=True)

    D = load_design_from_npz(npz_path, root)
    df_in, diag_in = run_insample(D, a.R, a.seed)
    df_in.to_csv(out / "matr_insample_replicates.csv", index=False)
    diag_in.to_csv(out / "matr_insample_event_diagnostics.csv", index=False)

    arc_path = root / "results" / "matr_estimators" / "paired_replicates.csv"
    archive_pr = pd.read_csv(arc_path) if arc_path.exists() else None
    if archive_pr is None:
        print(f"[INFO] {arc_path} not found; cross-fit paired comparison skipped.", flush=True)

    s_in, tail_in, checks = summarize_insample_vs_crossfit(df_in, diag_in, archive_pr)
    h_multi = summarize_horizon_multipenalty(df_in, archive_pr, D["exact_gaps"])

    s_in.round(4).to_csv(out / "matr_insample_vs_crossfit_summary.csv", index=False)
    tail_in.round(4).to_csv(out / "matr_insample_tail_diagnostics.csv", index=False)
    h_multi.round(4).to_csv(out / "matr_horizon_multipenalty_summary.csv", index=False)
    D["exact_gaps"].round(4).to_csv(out / "matr_horizon_exact_gaps.csv", index=False)
    if len(checks):
        checks.to_csv(out / "reproduction_check.csv", index=False)
        print("\n=== CRN Reproduction Check vs matr_estimators ===")
        print(checks.to_string(index=False))

    print("\n=== In-sample vs Cross-fitted at H0 (rho=0, 4, 16, cap10, firth) ===")
    key_arms = ["naive", "known_pl", "insample_ridge0", "insample_ridge0_cap10",
                "insample_ridge4", "insample_ridge16", "insample_firth"]
    cols = [c for c in ["batch_short", "arm", "rel_bias", "mcse", "mape", "minus_known_pl",
                        "cf_rel_bias", "cf_mape", "insample_minus_cf", "insample_minus_cf_mcse"]
            if c in s_in.columns]
    print(s_in[s_in.arm.isin(key_arms)][cols].round(3).to_string(index=False))
    print(f"\n[OK] All outputs written to: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
