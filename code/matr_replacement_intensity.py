#!/usr/bin/env python3
"""Replacement-intensity and baseline-hazard sweeps, cross-fitted arms (Tables S17 and S18, Figure 5A).

The cloglog policy is recalibrated to 10, 20, 30, 40, 50, and 60% expected replacement, and the
40% baseline is multiplied by 0.5 and 2. All design points reuse the uniforms of the 200
paired replications (seed 20261002), so the 40% point reproduces Table 4 and the points are
paired with one another. ``matr_replacement_intensity_insample.py`` adds the in-sample arm.

Parts
-----
intensity   run replications --rep-start to --rep-stop and write one file per chunk to
            <out>/replicates; an existing chunk is skipped unless --overwrite is given.
summarize   read the chunks and write intensity_crossfitted.csv and reproduction_checks.csv.

Usage:
    python code/matr_replacement_intensity.py --part intensity --rep-start 0 --rep-stop 50
    python code/matr_replacement_intensity.py --part summarize
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import matr_estimators as mu  # noqa: E402
from src._survival import km, rmrl_from_survival  # noqa: E402
from src.matr_ipcw import (  # noqa: E402
    calibrate_lambda0, expected_censor_fraction, fit_crossfit_cumhaz, ht_ipcw_rmst,
    overlay_from_uniforms, weighted_product_limit,
)

BATCHES = mu.BATCHES
RUN_IN = mu.RUN_IN
BETA = mu.BETA
TARGET = 0.40
MAIN_SEED = 20261002
# (arm name, ridge on the slope, absolute weight cap)
FIT_ARMS = (("rho0", 0.0, None), ("rho0_cap10", 0.0, 10.0), ("rho4", 4.0, None), ("rho16", 16.0, None))
INTENSITY_TARGETS = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60)
BASELINE_MULTIPLIERS = (0.5, 2.0)


# ------------------------------------------------------------------ estimators
def pct(v, truth):
    return 100.0 * (v - truth) / truth


def naive_rmst(times, events, H):
    g, s, _ = km(times, events)
    return float(rmrl_from_survival(g, s, 0.0, float(H)))


def ipcw_rmst(times, events, cum, H, cap=None):
    g, s = weighted_product_limit(times, events, cum, weight_cap=cap)
    return float(rmrl_from_survival(g, s, 0.0, float(H)))


def add(rows, base, arm, value, truth, **extra):
    rows.append({**base, "arm": arm, "estimate": value,
                 "signed_pct": pct(value, truth) if np.isfinite(value) else np.nan, **extra})


def known_and_fitted(rows, base, times, events, observed, oracle, folds, H, truth):
    """Naive, known-weight and cross-fitted arms on one set of replacement times."""
    add(rows, base, "naive", naive_rmst(times, events, H), truth)
    add(rows, base, "known_pl", ipcw_rmst(times, events, oracle, H), truth)
    add(rows, base, "known_ht", ht_ipcw_rmst(times, events, oracle, H), truth)
    fits = {}
    for arm, rho, cap in FIT_ARMS:
        if rho not in fits:
            try:
                cum, f = fit_crossfit_cumhaz(observed, events, folds, policy_start=RUN_IN, ridge_slope=rho)
                fits[rho] = (cum, float(np.mean([x.slope for x in f])), "")
            except Exception as exc:  # recorded, not hidden
                fits[rho] = (None, np.nan, f"{type(exc).__name__}: {exc}")
        cum, slope, err = fits[rho]
        if cum is None:
            add(rows, base, arm, np.nan, truth, fit_success=False, slope=np.nan, error=err)
            continue
        add(rows, base, arm, ipcw_rmst(times, events, cum, H, cap), truth,
            fit_success=True, slope=slope, max_logw=max_event_logweight(times, events, cum, H))


def max_event_logweight(times, events, cum, H):
    tt = np.asarray(times, float)
    ev = np.asarray(events, int)
    best = -np.inf
    for u0 in np.unique(tt[(ev == 1) & (tt <= H)]):
        u = int(u0)
        for i in np.flatnonzero(tt >= u0):
            best = max(best, float(cum[i][min(u, len(cum[i]) - 1)]))
    return best


def chunk_path(out: Path, start: int, stop: int) -> Path:
    return out / "replicates" / f"intensity_{start:05d}-{stop:05d}.csv"


def write_chunk(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(path)


# ------------------------------------------------------------------ replications
def main_uniforms(z, rep_start, rep_stop):
    """Yield (rep, uniforms) for the paired replications, advancing the stream past the skipped ones."""
    rng = np.random.default_rng(MAIN_SEED)
    for rep in range(rep_stop):
        u = [rng.random(max(len(p) - 1, 0)) for p in z]
        if rep >= rep_start:
            yield rep, u


def run_intensity(D, out, rep_start, rep_stop, overwrite):
    path = chunk_path(out, rep_start, rep_stop)
    if path.exists() and not overwrite:
        print(f"skip existing {path}")
        return
    z, tau = D["z"], D["tau"]
    designs = {}
    for batch in BATCHES:
        zb = [z[i] for i in D["idx"][batch]]
        for t in INTENSITY_TARGETS:
            lam = D["lam"][batch] if t == TARGET else calibrate_lambda0(zb, BETA, tau, t, policy_start=RUN_IN)
            designs[(batch, f"target_{t:.2f}")] = lam
        for m in BASELINE_MULTIPLIERS:
            designs[(batch, f"baseline_x{m:g}")] = m * D["lam"][batch]
    rows, t0 = [], time.time()
    for rep, uniforms in main_uniforms(z, rep_start, rep_stop):
        for batch in BATCHES:
            ix = D["idx"][batch]
            zb = [z[i] for i in ix]
            ub = [uniforms[i] for i in ix]
            H = D["H"][batch]
            truth = D["truth"][batch][1.0]
            for (bb, design), lam in designs.items():
                if bb != batch:
                    continue
                times, events, observed, oracle = overlay_from_uniforms(zb, BETA, tau, lam, ub, policy_start=RUN_IN)
                base = dict(replicate=rep, batch=batch, design=design, lambda0=lam,
                            expected_replacement=expected_censor_fraction(zb, BETA, tau, lam, policy_start=RUN_IN),
                            realized_replacement=float(np.mean(events == 0)), H=H, truth=truth)
                known_and_fitted(rows, base, times, events, observed, oracle, D["folds"][ix], H, truth)
        print(f"intensity replicate {rep} done  {time.time() - t0:.0f} s", flush=True)
    write_chunk(path, rows)
    print(f"wrote {path}")


# ------------------------------------------------------------------ summaries
def mcse(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan


def read_chunks(out: Path) -> pd.DataFrame:
    files = sorted((out / "replicates").glob("intensity_*.csv"))
    if not files:
        raise FileNotFoundError(f"no intensity_*.csv in {out / 'replicates'}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def paired_table(df, keys, ref_arms=("known_pl", "naive")):
    """Mean signed error, MAE and paired differences per keys + arm."""
    rows = []
    wide = df.pivot_table(index=[*keys, "unit"], columns="arm", values="signed_pct")
    for key, g in wide.groupby(level=list(range(len(keys)))):
        key = key if isinstance(key, tuple) else (key,)
        for arm in g.columns:
            x = g[arm].dropna()
            r = dict(zip(keys, key), arm=arm, n=len(x), signed=x.mean(), signed_mcse=mcse(x),
                     mae=x.abs().mean(), mae_mcse=mcse(x.abs()))
            for ref in ref_arms:
                if ref in g.columns and arm != ref:
                    both = g[[arm, ref]].dropna()
                    d = both[arm] - both[ref]
                    da = both[arm].abs() - both[ref].abs()
                    r[f"minus_{ref}_signed"] = d.mean()
                    r[f"minus_{ref}_signed_mcse"] = mcse(d)
                    r[f"minus_{ref}_abs"] = da.mean()
                    r[f"minus_{ref}_abs_mcse"] = mcse(da)
            rows.append(r)
    return pd.DataFrame(rows)


def summarize(root: Path, out: Path):
    inten = read_chunks(out)
    inten["unit"] = inten["replicate"]
    paired_table(inten, ["batch", "design"]).merge(
        inten.groupby(["batch", "design"])[["expected_replacement", "realized_replacement"]].mean().reset_index(),
        on=["batch", "design"]).to_csv(out / "intensity_crossfitted.csv", index=False)
    print(f"intensity: {inten.replicate.nunique()} replicates")
    a = pd.read_csv(root / "results" / "matr_estimators" / "paired_replicates.csv")
    a = a[a.h_frac == 1.0].replace({"arm": {"ridge0": "rho0", "ridge4": "rho4", "ridge16": "rho16",
                                            "ridge0_cap10": "rho0_cap10"}})
    m = inten[inten.design == "target_0.40"].merge(a, on=["replicate", "batch", "arm"], suffixes=("", "_ref"))
    checks = pd.DataFrame([dict(part="intensity 40% vs Table 4", rows=len(m),
                                max_abs_diff=float((m.estimate - m.estimate_ref).abs().max()))])
    checks.to_csv(out / "reproduction_checks.csv", index=False)
    print(checks.to_string(index=False))


# ------------------------------------------------------------------ main
def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", choices=("intensity", "summarize"), required=True)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--npz", type=Path, default=None, help="default <root>/results/derived_trajectories.npz")
    p.add_argument("--out", type=Path, default=None, help="default <root>/results/matr_replacement_intensity")
    p.add_argument("--rep-start", type=int, default=0)
    p.add_argument("--rep-stop", type=int, default=200)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    root = a.root.resolve()
    npz_path = (a.npz or root / "results" / "derived_trajectories.npz").resolve()
    out = (a.out or root / "results" / "matr_replacement_intensity").resolve()
    if a.part == "summarize":
        summarize(root, out)
    else:
        run_intensity(mu.load_design(npz_path, root), out, a.rep_start, a.rep_stop, a.overwrite)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
