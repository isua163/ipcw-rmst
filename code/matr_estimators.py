#!/usr/bin/env python3
"""All MATR estimators on the 200 paired replications (Tables 4 and 6, Figure 2, Tables S19 and S37).

Reads results/derived_trajectories.npz and rebuilds the design of
results/matr_primary/policy_design.json: global unit-weighted IQR scaling, 70th-percentile
threshold, batch baselines calibrated to 40% expected replacement, beta = 1, 50-cycle
baseline window, batch-median horizons, folds of results/matr_cohort/fold_assignment.csv,
and seed 20261002, so replication r uses the same uniforms as matr_primary_analysis.py.

Within a replication every arm uses the same replacement times:

* naive Kaplan-Meier; known-weight IPCW-KM (no truncation, truncation at 10 and 20) and IPCW-HT;
* cross-fitted cloglog models with ridge 0, 1, 2, 4, 16, 64 and the Jeffreys-prior penalty
  (arm ``firth``); ridge 0 with weights truncated at 10;
* nested selection of the ridge from {0, 1, 2, 4, 16} by inner unit-level censoring log loss;
* measurement error in the model covariate with ridge 0, 4, 16: IR plus independent noise of
  SD 0.5, IR lagged 10 cycles, or IR measured every 25 cycles and carried forward. The
  imposed policy still acts on the true IR signal at every cycle.

Every arm is evaluated at 0.6, 0.8, and 1.0 of the horizon H_0. Diagnostics at failure times
(smallest risk set, smallest ESS/n, largest weight, largest weighted hazard increment) are saved.

A second part estimates the known-weight errors at H_0 from --R-known independent
replications (default 20,000, seed 20261219).

Usage (about 45 min):
    python code/matr_estimators.py --root . --npz results/derived_trajectories.npz --out results/matr_estimators
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from src._survival import km, rmrl_from_survival  # noqa: E402
from src.matr_ipcw import (  # noqa: E402
    calibrate_lambda0, fit_cloglog_fast, fitted_cumhaz_before, ht_ipcw_rmst,
    overlay_from_uniforms, person_period, standardize_policy_paths, weighted_product_limit,
)
from src.weights import relative_weights  # noqa: E402
from first_passage_simulation import fit_cloglog_firth  # noqa: E402

BATCHES = ("MATR-05-12", "MATR-06-30", "MATR-04-12")
RUN_IN = 50
BETA = 1.0
H_FRACTIONS = (0.6, 0.8, 1.0)
RIDGES = (0.0, 1.0, 2.0, 4.0, 16.0, 64.0)
NESTED_GRID = (0.0, 1.0, 2.0, 4.0, 16.0)
PROXIES = ("noise", "lag10", "inspect25")
PROXY_RIDGES = (0.0, 4.0, 16.0)


# ---------------------------------------------------------------- estimators
def rmst_curve(grid, surv, horizons):
    return [float(rmrl_from_survival(grid, surv, 0.0, float(h))) for h in horizons]


def weighted_rmst(times, events, cum, horizons, cap=None):
    grid, surv = weighted_product_limit(times, events, cum, weight_cap=cap)
    return rmst_curve(grid, surv, horizons)


def event_diagnostics(times, events, cum, H):
    """Observable diagnostics over event times u <= H (weights relative within risk set)."""
    tt = np.asarray(times, float)
    ev = np.asarray(events, int)
    fails = np.unique(tt[(ev == 1) & (tt <= H)])
    if fails.size == 0:
        return dict(min_n=np.nan, min_ess=np.nan, max_logw=np.nan, max_inc=np.nan)
    min_n, min_ess, max_logw, max_inc = 1e9, 1.0, -np.inf, 0.0
    for u0 in fails:
        u = int(u0)
        idx = np.flatnonzero(tt >= u0)
        logw = np.array([cum[i][min(u, len(cum[i]) - 1)] for i in idx])
        w = relative_weights(logw, None)
        dead = (tt[idx] == u0) & (ev[idx] == 1)
        min_n = min(min_n, len(idx))
        min_ess = min(min_ess, float(w.sum() ** 2 / (len(idx) * (w ** 2).sum())))
        max_logw = max(max_logw, float(logw.max()))
        max_inc = max(max_inc, float(w[dead].sum() / w.sum()))
    return dict(min_n=min_n, min_ess=min_ess, max_logw=max_logw, max_inc=max_inc)


def crossfit(paths_obs, events, folds, fitter):
    out = [None] * len(paths_obs)
    slopes = []
    for f in np.unique(folds):
        train = np.flatnonzero(folds != f)
        x, y = person_period(paths_obs, events, train, policy_start=RUN_IN)
        a, g = fitter(x, y)
        slopes.append(g)
        for i in np.flatnonzero(folds == f):
            out[i] = fitted_cumhaz_before(paths_obs[i], a, g, policy_start=RUN_IN)
    return out, float(np.mean(slopes))


def ridge_fitter(rho):
    def fit(x, y):
        r = fit_cloglog_fast(x, y, ridge_slope=rho)
        if not r.success:
            raise RuntimeError(f"ridge {rho}: {r.message}")
        return r.intercept, r.slope
    return fit


def firth_fitter(x, y):
    a, g, ok = fit_cloglog_firth(x, y)
    if not ok:
        raise RuntimeError("Firth fit failed")
    return a, g


def cloglog_logloss(x, y, a, g):
    mu = np.exp(np.clip(a + g * x, -25.0, 25.0))
    p = np.clip(-np.expm1(-mu), 1e-15, 1 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


def nested_crossfit(paths_obs, events, folds, inner_seed):
    """Outer folds as given; ridge chosen by inner 4-fold unit-level log loss."""
    out = [None] * len(paths_obs)
    chosen = []
    rng = np.random.default_rng(inner_seed)
    for f in np.unique(folds):
        train = np.flatnonzero(folds != f)
        inner = np.arange(len(train)) % 4
        rng.shuffle(inner)
        losses = []
        for rho in NESTED_GRID:
            num, den = 0.0, 0
            for k in range(4):
                tr = train[inner != k]
                te = train[inner == k]
                x, y = person_period(paths_obs, events, tr, policy_start=RUN_IN)
                r = fit_cloglog_fast(x, y, ridge_slope=rho)
                if not r.success:
                    num = np.inf
                    break
                xt, yt = person_period(paths_obs, events, te, policy_start=RUN_IN)
                num += cloglog_logloss(xt, yt, r.intercept, r.slope) * len(yt)
                den += len(yt)
            losses.append(num / max(den, 1))
        rho = NESTED_GRID[int(np.argmin(losses))]
        chosen.append(rho)
        x, y = person_period(paths_obs, events, train, policy_start=RUN_IN)
        r = fit_cloglog_fast(x, y, ridge_slope=rho)
        for i in np.flatnonzero(folds == f):
            out[i] = fitted_cumhaz_before(paths_obs[i], r.intercept, r.slope, policy_start=RUN_IN)
    return out, chosen


# ---------------------------------------------------------------- proxies
def proxy_paths(z, kind, rng):
    if kind == "noise":
        return [p + 0.5 * rng.standard_normal(len(p)) for p in z]
    if kind == "lag10":
        return [np.concatenate([np.full(10, p[0]), p[:-10]]) if len(p) > 10 else p.copy() for p in z]
    if kind == "inspect25":
        return [p[(np.arange(len(p)) // 25) * 25] for p in z]
    raise ValueError(kind)


# ---------------------------------------------------------------- design
def load_design(npz_path: Path, root: Path):
    d = np.load(npz_path, allow_pickle=True)
    ids = [str(x) for x in d["matr_unit_id"]]
    batches = [str(x) for x in d["matr_batch"]]
    life = np.asarray(d["matr_lifetime"], float)
    ir = [np.asarray(x, float) for x in d["matr_ir_signal"]]
    z, scale, tau = standardize_policy_paths(ir, policy_start=RUN_IN)
    design = json.loads((root / "results" / "matr_primary" / "policy_design.json").read_text("utf-8"))
    assert abs(scale - design["policy_scale_value"]) < 1e-12 and abs(tau - design["tau"]) < 1e-12
    with open(root / "results" / "matr_primary" / "fold_assignment.csv", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    key = "unit_id" if "unit_id" in rows[0] else list(rows[0])[0]
    fcol = [c for c in rows[0] if "fold" in c.lower()][0]
    fold_by = {r[key]: int(r[fcol]) for r in rows}
    folds = np.array([fold_by[i] for i in ids], int)
    lab = np.asarray(batches, object)
    lam, H, truth, idx = {}, {}, {}, {}
    for b in BATCHES:
        ix = np.flatnonzero(lab == b)
        idx[b] = ix
        lam[b] = calibrate_lambda0([z[i] for i in ix], BETA, tau, 0.40, policy_start=RUN_IN)
        assert abs(lam[b] / design["lambda0_by_beta_batch"]["1.0"][b] - 1) < 1e-9
        H[b] = float(np.median(life[ix]))
        truth[b] = {f: float(np.mean(np.minimum(life[ix], f * H[b]))) for f in H_FRACTIONS}
    return dict(ids=ids, z=z, life=life, folds=folds, lam=lam, H=H, truth=truth, idx=idx, tau=tau)


def run_paired(D, R, seed, out_rows, diag_rows, nested_rows, t0, log_every=10):
    rng = np.random.default_rng(seed)
    z, tau = D["z"], D["tau"]
    for rep in range(R):
        uniforms = [rng.random(max(len(p) - 1, 0)) for p in z]
        prng = np.random.default_rng([seed, rep, 7])   # proxy noise: separate stream
        for b in BATCHES:
            ix = D["idx"][b]
            zb = [z[i] for i in ix]
            ub = [uniforms[i] for i in ix]
            times, events, observed, oracle = overlay_from_uniforms(zb, BETA, tau, D["lam"][b], ub, policy_start=RUN_IN)
            fb = D["folds"][ix]
            hs = [f * D["H"][b] for f in H_FRACTIONS]

            def emit(arm, vals, slope=np.nan, cum=None):
                for f, h, v in zip(H_FRACTIONS, hs, vals):
                    tr = D["truth"][b][f]
                    out_rows.append(dict(replicate=rep, batch=b, h_frac=f, H=h, arm=arm, estimate=v,
                                         signed_pct=100 * (v - tr) / tr, slope=slope))
                if cum is not None:
                    dg = event_diagnostics(times, events, cum, D["H"][b])
                    dg.update(replicate=rep, batch=b, arm=arm)
                    diag_rows.append(dg)

            grid, surv, _ = km(times, events)
            emit("naive", rmst_curve(grid, surv, hs))
            emit("known_pl", weighted_rmst(times, events, oracle, hs), cum=oracle)
            emit("known_pl_cap10", weighted_rmst(times, events, oracle, hs, cap=10.0))
            emit("known_pl_cap20", weighted_rmst(times, events, oracle, hs, cap=20.0))
            emit("known_ht", [ht_ipcw_rmst(times, events, oracle, h) for h in hs])
            for rho in RIDGES:
                cum, sl = crossfit(observed, events, fb, ridge_fitter(rho))
                emit(f"ridge{rho:g}", weighted_rmst(times, events, cum, hs), sl, cum)
                if rho == 0.0:
                    emit("ridge0_cap10", weighted_rmst(times, events, cum, hs, cap=10.0))
            cum, sl = crossfit(observed, events, fb, firth_fitter)
            emit("firth", weighted_rmst(times, events, cum, hs), sl, cum)
            cum, chosen = nested_crossfit(observed, events, fb, inner_seed=[seed, rep, 11])
            emit("nested", weighted_rmst(times, events, cum, hs), cum=cum)
            nested_rows.append(dict(replicate=rep, batch=b, **{f"fold{k}": c for k, c in enumerate(chosen)}))
            for kind in PROXIES:
                alt_full = proxy_paths(zb, kind, prng)
                alt_obs = [a[:len(o)] for a, o in zip(alt_full, observed)]
                for rho in PROXY_RIDGES:
                    cum, sl = crossfit(alt_obs, events, fb, ridge_fitter(rho))
                    emit(f"{kind}_ridge{rho:g}", weighted_rmst(times, events, cum, hs), sl, cum)
        if (rep + 1) % log_every == 0:
            print(f"paired replicate {rep + 1}/{R}  {time.time() - t0:.0f} s", flush=True)


def run_known(D, R, seed):
    rng = np.random.default_rng(seed)
    z, tau = D["z"], D["tau"]
    acc = {b: {"pl": [], "ht": [], "naive": []} for b in BATCHES}
    for _ in range(R):
        uniforms = [rng.random(max(len(p) - 1, 0)) for p in z]
        for b in BATCHES:
            ix = D["idx"][b]
            times, events, _, oracle = overlay_from_uniforms(
                [z[i] for i in ix], BETA, tau, D["lam"][b], [uniforms[i] for i in ix], policy_start=RUN_IN)
            H = D["H"][b]
            tr = D["truth"][b][1.0]
            grid, surv = weighted_product_limit(times, events, oracle)
            acc[b]["pl"].append(100 * (rmrl_from_survival(grid, surv, 0.0, H) - tr) / tr)
            acc[b]["ht"].append(100 * (ht_ipcw_rmst(times, events, oracle, H) - tr) / tr)
            g2, s2, _ = km(times, events)
            acc[b]["naive"].append(100 * (rmrl_from_survival(g2, s2, 0.0, H) - tr) / tr)
    rows = []
    for b in BATCHES:
        for k, v in acc[b].items():
            v = np.asarray(v)
            rows.append(dict(batch=b, arm=k, R=len(v), mean=v.mean(), mcse=v.std(ddof=1) / np.sqrt(len(v)),
                             mean_abs=np.abs(v).mean()))
    return rows


def write(path, rows):
    import pandas as pd
    pd.DataFrame(rows).to_csv(path, index=False)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--npz", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--R", type=int, default=200)
    p.add_argument("--seed", type=int, default=20261002)
    p.add_argument("--R-known", type=int, default=20000)
    p.add_argument("--seed-known", type=int, default=20261219)
    p.add_argument("--part", choices=("paired", "known", "both"), default="both")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    D = load_design(a.npz, a.root)
    t0 = time.time()
    if a.part in ("known", "both"):
        write(a.out / "known_probability_precise.csv", run_known(D, a.R_known, a.seed_known))
        print(f"known-probability part done {time.time() - t0:.0f} s", flush=True)
    if a.part in ("paired", "both"):
        out_rows, diag_rows, nested_rows = [], [], []
        run_paired(D, a.R, a.seed, out_rows, diag_rows, nested_rows, t0)
        write(a.out / "paired_replicates.csv", out_rows)
        write(a.out / "paired_event_diagnostics.csv", diag_rows)
        write(a.out / "nested_selection.csv", nested_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
