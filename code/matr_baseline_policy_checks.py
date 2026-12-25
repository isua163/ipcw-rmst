#!/usr/bin/env python3
"""Time-varying baselines, sampling scale, failure-probability error, and policy rules for MATR
(Section S10.4, Table S31; Section S7.2, Table S16).

Reads results/derived_trajectories.npz and results/matr_primary/ (no raw data).

A. Policy rules (Table S16): continuous cloglog policies at 10% and 40% replacement, a
   steep-slope rule (beta = 4), and inspections every 25 or 50 cycles (seed 20260730);
   known-weight, in-sample (rho = 0), and cross-fitted (rho = 0, 4, 16) IPCW-KM.
B. Time-varying baselines (Table S31): constant baseline, four-bin piecewise-constant baseline,
   and quadratic-time baseline, in sample and cross-fitted, on the 200 paired replications
   (seed 20261002).
C. Bias relative to the complete-data unit-sampling standard error, and the error in the
   failure probability 1 - S(H_0), on the same replications.

Usage (about 1 min):
    python code/matr_baseline_policy_checks.py
    python code/matr_baseline_policy_checks.py --quick-check
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from src._survival import km, rmrl_from_survival, step_eval  # noqa: E402
from src.matr_ipcw import (  # noqa: E402
    calibrate_lambda0,
    fit_cloglog_fast,
    fit_same_sample_cumhaz,
    fitted_cumhaz_before,
    overlay_from_uniforms,
    person_period,
    standardize_policy_paths,
    weighted_product_limit,
)
from src import sensitivity_common as sc  # noqa: E402

BATCHES = ("MATR-05-12", "MATR-06-30", "MATR-04-12")
RUN_IN = 50
BETA = 1.0
MAIN_SEED = 20261002
POLICY_SEED = 20260730


def _mcse(x: np.ndarray) -> float:
    arr = np.asarray(x, float)
    arr = arr[np.isfinite(arr)]
    return float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else float("nan")


def _max_event_weight(times, events, cum, H: float) -> float:
    tt = np.asarray(times, float)
    ev = np.asarray(events, int)
    fails = np.unique(tt[(ev == 1) & (tt <= H)])
    if fails.size == 0:
        return float("nan")
    best = -np.inf
    for u0 in fails:
        u = int(round(float(u0)))
        for i in np.flatnonzero(tt >= u0):
            best = max(best, float(cum[i][min(u, len(cum[i]) - 1)]))
    return float(np.exp(min(best, 700.0))) if np.isfinite(best) else float("nan")


# ---------------------------------------------------------------------------
# Overflow-safe multi-parameter cloglog GLM (matches _cloglog_terms precision)
# ---------------------------------------------------------------------------

def _cloglog_glm_terms(coef: np.ndarray, X: np.ndarray, y: np.ndarray, pen: np.ndarray):
    eta = X @ coef
    if np.max(np.abs(eta)) > 40.0:
        p = len(coef)
        return float("inf"), np.full(p, np.nan), np.full((p, p), np.nan)
    mu = np.exp(eta)
    is_ev = y > 0.5
    nll = float(mu[~is_ev].sum())
    if np.any(is_ev):
        nll -= float(np.log(np.clip(-np.expm1(-mu[is_ev]), 1e-300, 1.0)).sum())

    d = mu.copy()
    h = mu.copy()
    if np.any(is_ev):
        m = mu[is_ev]
        r = np.empty_like(m)
        h1 = np.empty_like(m)
        small = m < 1e-5
        large = m > 50.0
        mid = ~(small | large)
        if np.any(small):
            ms = m[small]
            r[small] = 1.0 - ms / 2.0 + ms * ms / 12.0
            h1[small] = ms / 2.0 - ms * ms / 6.0
        if np.any(mid):
            mm = m[mid]
            em1 = np.expm1(mm)
            em = em1 + 1.0
            r[mid] = mm / em1
            h1[mid] = mm * (((mm - 1.0) * em) + 1.0) / (em1 * em1)
        if np.any(large):
            r[large] = 0.0
            h1[large] = 0.0
        d[is_ev] = -r
        h[is_ev] = np.maximum(h1, 1e-12)

    obj = nll + 0.5 * float(np.sum(pen * coef * coef))
    grad = X.T @ d + pen * coef
    hess = (X.T * h) @ X + np.diag(pen)
    return obj, grad, hess


def fit_cloglog_glm(X: np.ndarray, y: np.ndarray, pen: np.ndarray, max_iter: int = 80, tol: float = 1e-7):
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    pen = np.asarray(pen, float)
    p_dim = X.shape[1]
    n_ev = int((y > 0.5).sum())
    coef = np.zeros(p_dim, float)
    if n_ev == 0:
        coef[0] = -25.0
        if p_dim > 1 and np.allclose(X[:, : p_dim - 1].sum(axis=1), 1.0):
            coef[: p_dim - 1] = -25.0
        return coef, True
    rate = float(np.clip(y.mean(), 1e-10, 1.0 - 1e-10))
    a0 = math.log(-math.log1p(-rate))
    if p_dim > 1 and np.allclose(X[:, : p_dim - 1].sum(axis=1), 1.0):
        coef[: p_dim - 1] = a0
    else:
        coef[0] = a0

    for _ in range(max_iter):
        obj, grad, hess = _cloglog_glm_terms(coef, X, y, pen)
        if not np.isfinite(obj) or not np.all(np.isfinite(grad)):
            return coef, False
        gnorm = float(np.linalg.norm(grad, ord=np.inf))
        if gnorm < tol:
            return coef, True
        hess = hess + 1e-10 * np.eye(p_dim)
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.pinv(hess) @ grad
        directional = float(np.dot(grad, step))
        if not np.isfinite(directional) or directional <= 0.0:
            step = grad / max(float(np.linalg.norm(grad)), 1.0)
            directional = float(np.dot(grad, step))
        accepted = False
        fac = 1.0
        for _ls in range(40):
            cand = coef - fac * step
            c_obj, c_grad, _ = _cloglog_glm_terms(cand, X, y, pen)
            if np.isfinite(c_obj) and (
                c_obj <= obj - 1e-4 * fac * directional
                or (
                    c_obj <= obj + 1e-12 * max(1.0, abs(obj))
                    and np.all(np.isfinite(c_grad))
                    and float(np.linalg.norm(c_grad, ord=np.inf)) < gnorm
                )
            ):
                coef = cand
                accepted = True
                break
            fac *= 0.5
        if not accepted:
            return coef, bool(gnorm <= max(1e-5, 100.0 * tol))
        if float(np.linalg.norm(fac * step, ord=np.inf)) < tol * (1.0 + float(np.linalg.norm(coef, ord=np.inf))):
            return coef, True
    _, grad, _ = _cloglog_glm_terms(coef, X, y, pen)
    return coef, bool(np.all(np.isfinite(grad)) and float(np.linalg.norm(grad, ord=np.inf)) <= 1e-5)


def person_period_with_cycles(paths, events, indices, policy_start: int = RUN_IN):
    ev = np.asarray(events, int)
    start = max(0, int(policy_start))
    xs, ts, ys = [], [], []
    for i in indices:
        z = np.asarray(paths[i], float)
        L = len(z)
        if ev[i] == 0:
            if L <= start:
                continue
            zz = z[start:]
            tt = np.arange(start + 1, L + 1, dtype=float)
            yy = np.zeros(len(zz), float)
            yy[-1] = 1.0
        else:
            if L <= start + 1:
                continue
            zz = z[start:-1]
            tt = np.arange(start + 1, L, dtype=float)
            yy = np.zeros(len(zz), float)
        xs.append(zz)
        ts.append(tt)
        ys.append(yy)
    return np.concatenate(xs), np.concatenate(ts), np.concatenate(ys)


def fit_predict_tv_baseline(
    observed, events, train_idx, eval_idx, kind: str, rho_slope: float = 0.0, n_bins: int = 4
):
    """Fit piecewise-constant (pw4) or quadratic-time (tquad) baseline cloglog and predict cumhaz_before."""
    xtr, ttr, ytr = person_period_with_cycles(observed, events, train_idx, policy_start=RUN_IN)
    ev_t = ttr[ytr > 0.5]

    if kind == "pw4":
        if len(ev_t) < n_bins * 2:
            fit = fit_cloglog_fast(xtr, ytr, ridge_slope=rho_slope)
            preds = [fitted_cumhaz_before(observed[i], fit.intercept, fit.slope, policy_start=RUN_IN) for i in eval_idx]
            return preds, bool(fit.success), float(fit.slope)
        qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
        knots = np.unique(np.quantile(ev_t, qs))
        n_b = len(knots) + 1
        bins = np.searchsorted(knots, ttr, side="left")
        X = np.zeros((len(xtr), n_b + 1), float)
        X[np.arange(len(xtr)), bins] = 1.0
        X[:, -1] = xtr
        pen = np.zeros(n_b + 1, float)
        pen[:-1] = 1e-6  # minimal bin stabilization against empty edge bins
        pen[-1] = rho_slope
        coef, ok = fit_cloglog_glm(X, ytr, pen)

        preds = []
        for i in eval_idx:
            z = np.asarray(observed[i], float)
            L = len(z)
            out = np.zeros(L + 1, float)
            if L > RUN_IN + 1:
                t_eval = np.arange(RUN_IN + 1, L, dtype=float)
                b_eval = np.searchsorted(knots, t_eval, side="left")
                eta = np.clip(coef[b_eval] + coef[-1] * z[RUN_IN:-1], -25.0, 25.0)
                out[RUN_IN + 2 :] = np.cumsum(np.exp(eta))
            preds.append(out)
        return preds, ok, float(coef[-1])

    if kind == "tquad":
        if len(ev_t) < 4:
            fit = fit_cloglog_fast(xtr, ytr, ridge_slope=rho_slope)
            preds = [fitted_cumhaz_before(observed[i], fit.intercept, fit.slope, policy_start=RUN_IN) for i in eval_idx]
            return preds, bool(fit.success), float(fit.slope)
        t_mean = float(ttr.mean())
        t_sd = max(float(ttr.std(ddof=0)), 1.0)
        ts = (ttr - t_mean) / t_sd
        X = np.column_stack([np.ones_like(xtr), ts, ts * ts, xtr])
        pen = np.array([0.0, 1e-6, 1e-6, rho_slope], float)
        coef, ok = fit_cloglog_glm(X, ytr, pen)

        preds = []
        for i in eval_idx:
            z = np.asarray(observed[i], float)
            L = len(z)
            out = np.zeros(L + 1, float)
            if L > RUN_IN + 1:
                t_eval = np.arange(RUN_IN + 1, L, dtype=float)
                ts_e = (t_eval - t_mean) / t_sd
                eta = np.clip(coef[0] + coef[1] * ts_e + coef[2] * ts_e * ts_e + coef[3] * z[RUN_IN:-1], -25.0, 25.0)
                out[RUN_IN + 2 :] = np.cumsum(np.exp(eta))
            preds.append(out)
        return preds, ok, float(coef[3])

    raise ValueError(f"Unknown tv baseline kind: {kind}")


def crossfit_tv_baseline(observed, events, folds, kind: str, rho_slope: float = 0.0):
    folds = np.asarray(folds, int)
    preds = [None] * len(observed)
    ok_all = True
    slopes = []
    for f in sorted(np.unique(folds)):
        tr = np.flatnonzero(folds != f)
        te = np.flatnonzero(folds == f)
        p_te, ok, sl = fit_predict_tv_baseline(observed, events, tr, te, kind=kind, rho_slope=rho_slope)
        ok_all &= ok
        slopes.append(sl)
        for i, arr in zip(te, p_te):
            preds[i] = arr
    return preds, ok_all, float(np.mean(slopes))


# ---------------------------------------------------------------------------
# Design loader from derived_trajectories.npz
# ---------------------------------------------------------------------------

def load_matr_design(npz_path: Path, root: Path):
    d = np.load(npz_path, allow_pickle=True)
    ids = [str(x) for x in d["matr_unit_id"]]
    batches = [str(x) for x in d["matr_batch"]]
    life = np.asarray(d["matr_lifetime"], float)
    ir = [np.asarray(x, float) for x in d["matr_ir_signal"]]
    z, scale, tau = standardize_policy_paths(ir, policy_start=RUN_IN)

    design = json.loads((root / "results" / "matr_primary" / "policy_design.json").read_text("utf-8"))
    assert abs(scale - design["policy_scale_value"]) < 1e-12
    assert abs(tau - design["tau"]) < 1e-12

    with open(root / "results" / "matr_primary" / "fold_assignment.csv", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    key = "unit_id" if "unit_id" in rows[0] else list(rows[0])[0]
    fcol = [c for c in rows[0] if "fold" in c.lower()][0]
    fold_by = {r[key]: int(r[fcol]) for r in rows}
    folds = np.array([fold_by[i] for i in ids], int)

    lab = np.asarray(batches, object)
    idx, lam, H, truth, complete_se_pct, complete_fail_prob = {}, {}, {}, {}, {}, {}
    for b in BATCHES:
        ix = np.flatnonzero(lab == b)
        idx[b] = ix
        lam[b] = calibrate_lambda0([z[i] for i in ix], BETA, tau, 0.40, policy_start=RUN_IN)
        assert abs(lam[b] / design["lambda0_by_beta_batch"]["1.0"][b] - 1.0) < 1e-9
        H[b] = float(np.median(life[ix]))
        trunc_t = np.minimum(life[ix], H[b])
        truth[b] = float(np.mean(trunc_t))
        complete_se_pct[b] = 100.0 * float(np.std(trunc_t, ddof=1) / math.sqrt(len(ix))) / truth[b]
        complete_fail_prob[b] = float(np.mean(life[ix] <= H[b]))

    return dict(
        ids=ids,
        is_sorted=(ids == sorted(ids)),
        batches=lab,
        z=z,
        life=life,
        folds=folds,
        lam=lam,
        H=H,
        truth=truth,
        idx=idx,
        tau=tau,
        complete_se_pct=complete_se_pct,
        complete_fail_prob=complete_fail_prob,
    )


# ---------------------------------------------------------------------------
# Part A: Policy-rule sensitivity (Table S16)
# ---------------------------------------------------------------------------

def _part_a_worker(args):
    rep, z_sorted, idx_by_batch, folds_sorted, H_map, truth_map, rule_specs, tau_by_rule, lam_by_key = args
    rng = np.random.default_rng(POLICY_SEED + 10000019 * rep)
    uniforms = [rng.random(max(len(x) - 1, 0)) for x in z_sorted]

    # Pre-build core-like namespace for scheduled helpers
    import src.matr_ipcw as core_mod

    rows = []
    for rname, beta, interval, target in rule_specs:
        tau_r = tau_by_rule[rname]
        for b in BATCHES:
            ix = idx_by_batch[b]
            zb = [z_sorted[i] for i in ix]
            ub = [uniforms[i] for i in ix]
            fb = folds_sorted[ix]
            H = H_map[b]
            tr = truth_map[b]
            lam = lam_by_key[(rname, target, b)]

            tt, ee, obs, oracle = sc.overlay_scheduled(zb, beta, tau_r, lam, ub, RUN_IN, interval)

            # Naive & Known-weight
            gn, sn, _ = km(tt, ee)
            v_naive = float(rmrl_from_survival(gn, sn, 0.0, H))
            gk, sk = weighted_product_limit(tt, ee, oracle)
            v_known = float(rmrl_from_survival(gk, sk, 0.0, H))

            rec_base = dict(
                replicate=rep,
                rule=rname,
                target=target,
                batch=b,
                truth=tr,
                naive_cycles=v_naive,
                realized_repl=float(np.mean(ee == 0)),
            )

            def add_arm(arm_name, val, ok=True, max_w=float("nan")):
                rows.append(
                    dict(
                        **rec_base,
                        arm=arm_name,
                        estimate=val,
                        signed_pct=100.0 * (val - tr) / tr if np.isfinite(val) else float("nan"),
                        shift_from_naive_cycles=val - v_naive if np.isfinite(val) else float("nan"),
                        fit_success=bool(ok),
                        max_event_weight=max_w,
                    )
                )

            add_arm("naive", v_naive, True, 1.0)
            add_arm("known_pl", v_known, True, _max_event_weight(tt, ee, oracle, H))

            # In-sample rho=0 (uncapped & W<=10)
            try:
                xin, yin = sc.person_period_scheduled(obs, ee, None, RUN_IN, interval)
                fit_in = core_mod.fit_cloglog_fast(xin, yin, ridge_slope=0.0)
                if fit_in.success:
                    cum_in = [
                        sc.fitted_cumhaz_scheduled(p, fit_in.intercept, fit_in.slope, RUN_IN, interval)
                        for p in obs
                    ]
                    gi, si = weighted_product_limit(tt, ee, cum_in)
                    v_in = float(rmrl_from_survival(gi, si, 0.0, H))
                    gic, sic = weighted_product_limit(tt, ee, cum_in, weight_cap=10.0)
                    v_inc = float(rmrl_from_survival(gic, sic, 0.0, H))
                    mw_in = _max_event_weight(tt, ee, cum_in, H)
                    add_arm("insample_rho0", v_in, True, mw_in)
                    add_arm("insample_rho0_cap10", v_inc, True, min(mw_in, 10.0) if np.isfinite(mw_in) else float("nan"))
                else:
                    add_arm("insample_rho0", float("nan"), False)
                    add_arm("insample_rho0_cap10", float("nan"), False)
            except Exception:
                add_arm("insample_rho0", float("nan"), False)
                add_arm("insample_rho0_cap10", float("nan"), False)

            # Cross-fitted rho=0 (uncapped & W<=10), rho=4, rho=16
            for rho, tag in ((0.0, "cf_rho0"), (4.0, "cf_rho4"), (16.0, "cf_rho16")):
                try:
                    cum_cf, _ff = sc.fit_crossfit_scheduled(core_mod, obs, ee, fb, RUN_IN, interval, rho)
                    gc, scv = weighted_product_limit(tt, ee, cum_cf)
                    v_cf = float(rmrl_from_survival(gc, scv, 0.0, H))
                    mw_cf = _max_event_weight(tt, ee, cum_cf, H)
                    add_arm(tag, v_cf, True, mw_cf)
                    if rho == 0.0:
                        gcc, scc = weighted_product_limit(tt, ee, cum_cf, weight_cap=10.0)
                        v_cfc = float(rmrl_from_survival(gcc, scc, 0.0, H))
                        add_arm("cf_rho0_cap10", v_cfc, True, min(mw_cf, 10.0) if np.isfinite(mw_cf) else float("nan"))
                except Exception:
                    add_arm(tag, float("nan"), False)
                    if rho == 0.0:
                        add_arm("cf_rho0_cap10", float("nan"), False)
    return rows


def run_part_a(D, root: Path, R: int, workers: int | None):
    import src.matr_ipcw as core_mod

    # Units are ordered by unit_id, which fixes the random stream of seed 20260730
    order = np.argsort(np.asarray(D["ids"], object))
    z_sorted = [D["z"][i] for i in order]
    batches_sorted = D["batches"][order]
    folds_sorted = D["folds"][order]
    idx_by_batch = {b: np.flatnonzero(batches_sorted == b) for b in BATCHES}

    rule_defs = {
        "continuous_cloglog": (1.0, 1),
        "soft_threshold": (4.0, 1),
        "periodic_25": (4.0, 25),
        "periodic_50": (4.0, 50),
    }
    # The exact 5 rows of Table S16
    rule_specs = [
        ("continuous_cloglog", 1.0, 1, 0.10),
        ("continuous_cloglog", 1.0, 1, 0.40),
        ("soft_threshold", 4.0, 1, 0.40),
        ("periodic_25", 4.0, 25, 0.40),
        ("periodic_50", 4.0, 50, 0.40),
    ]
    tau_by_rule = {
        r: sc.scheduled_tau(core_mod, z_sorted, 0.70, RUN_IN, interval)
        for r, (_beta, interval) in rule_defs.items()
    }
    lam_by_key = {}
    gap_rows = []
    for rname, beta, interval, target in rule_specs:
        for b in BATCHES:
            zb = [z_sorted[i] for i in idx_by_batch[b]]
            lam = sc.calibrate_lambda0_scheduled(zb, beta, tau_by_rule[rname], target, RUN_IN, interval)
            lam_by_key[(rname, target, b)] = lam
            crude, _ = sc.exact_crude_scheduled(zb, beta, tau_by_rule[rname], lam, D["H"][b], RUN_IN, interval)
            oper = sc.exact_any_exit_scheduled(zb, beta, tau_by_rule[rname], lam, D["H"][b], RUN_IN, interval)
            gap_rows.append(
                dict(
                    rule=rname,
                    target=target,
                    batch=b,
                    crude_minus_net_cycles=crude - D["truth"][b],
                    oper_minus_net_cycles=oper - D["truth"][b],
                )
            )
    gaps_df = pd.DataFrame(gap_rows)

    tasks = [
        (rep, z_sorted, idx_by_batch, folds_sorted, D["H"], D["truth"], rule_specs, tau_by_rule, lam_by_key)
        for rep in range(R)
    ]
    all_rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_part_a_worker, tasks):
            all_rows.extend(res)
    df = pd.DataFrame(all_rows)

    # Summarize by (rule, target, batch, arm)
    sum_rows = []
    for (rname, target, b, arm), g in df.groupby(["rule", "target", "batch", "arm"], sort=False):
        x = g["signed_pct"].dropna()
        sh = g["shift_from_naive_cycles"].dropna()
        mw = g["max_event_weight"].dropna()
        sd = float(x.std(ddof=1)) if len(x) > 1 else float("nan")
        sum_rows.append(
            dict(
                rule=rname,
                target=target,
                batch=b,
                arm=arm,
                n_ok=int(g["fit_success"].sum()),
                n_total=len(g),
                rel_bias_pct=round(float(x.mean()), 3),
                mcse_pct=round(_mcse(x), 3),
                mape_pct=round(float(x.abs().mean()), 3),
                sd_pct=round(sd, 3),
                bias_over_sd=round(float(x.mean() / sd), 2) if (np.isfinite(sd) and sd > 0) else float("nan"),
                shift_from_naive_cycles=round(float(sh.mean()), 2),
                max_event_weight_p95=round(float(np.quantile(mw, 0.95)), 2) if len(mw) else float("nan"),
                max_event_weight_overall=round(float(mw.max()), 2) if len(mw) else float("nan"),
            )
        )
    sum_df = pd.DataFrame(sum_rows).merge(gaps_df, on=["rule", "target", "batch"], how="left")
    return sum_df


# ---------------------------------------------------------------------------
# Parts B & C: MATR time-varying baseline + Bias/SD + Horizon failure risk
# ---------------------------------------------------------------------------

def _part_bc_worker(args):
    rep, ub_by_batch, D_light = args
    rows = []
    for b in BATCHES:
        zb = D_light["zb"][b]
        ub = ub_by_batch[b]
        fb = D_light["fb"][b]
        H = D_light["H"][b]
        tr = D_light["truth"][b]
        f0 = D_light["fail_prob"][b]
        lam = D_light["lam"][b]
        tau = D_light["tau"]

        times, events, obs, oracle = overlay_from_uniforms(zb, BETA, tau, lam, ub, policy_start=RUN_IN)

        def eval_arm(arm_name, cum, ok=True, slope=float("nan"), cap=None):
            if cum is None:
                grid, surv, _ = km(times, events)
                max_w = 1.0
            else:
                grid, surv = weighted_product_limit(times, events, cum, weight_cap=cap)
                max_w = _max_event_weight(times, events, cum, H)
            v = float(rmrl_from_survival(grid, surv, 0.0, H))
            s_H = float(step_eval(H, grid, surv)[0])
            fail_err_pp = 100.0 * ((1.0 - s_H) - f0)
            rows.append(
                dict(
                    replicate=rep,
                    batch=b,
                    arm=arm_name,
                    estimate=v,
                    signed_pct=100.0 * (v - tr) / tr,
                    fail_err_pp=fail_err_pp,
                    fit_success=bool(ok),
                    slope=slope,
                    max_event_weight=max_w,
                )
            )

        eval_arm("naive", None)
        eval_arm("known_pl", oracle)

        # Constant-baseline (2-param) in-sample & 5-fold CF
        cum_cin, fit_cin = fit_same_sample_cumhaz(obs, events, policy_start=RUN_IN, ridge_slope=0.0)
        eval_arm("const_in0", cum_cin, fit_cin.success, fit_cin.slope)

        # 5-fold CF constant baseline (rho=0 and rho=16)
        for rho, tag in ((0.0, "const_cf0"), (16.0, "const_cf16")):
            preds = [None] * len(obs)
            sls = []
            for f in sorted(np.unique(fb)):
                tr_i = np.flatnonzero(fb != f)
                te_i = np.flatnonzero(fb == f)
                x, y = person_period(obs, events, tr_i, policy_start=RUN_IN)
                ft = fit_cloglog_fast(x, y, ridge_slope=rho)
                sls.append(ft.slope)
                for i in te_i:
                    preds[i] = fitted_cumhaz_before(obs[i], ft.intercept, ft.slope, policy_start=RUN_IN)
            eval_arm(tag, preds, True, float(np.mean(sls)))

        # 4-bin piecewise-constant time-varying baseline (5-param): in-sample, CF rho=0, CF rho=4
        all_i = np.arange(len(obs))
        cum_pwin, ok_pwin, sl_pwin = fit_predict_tv_baseline(obs, events, all_i, all_i, kind="pw4", rho_slope=0.0)
        eval_arm("pw4_in0", cum_pwin, ok_pwin, sl_pwin)
        cum_pwcf0, ok_pwcf0, sl_pwcf0 = crossfit_tv_baseline(obs, events, fb, kind="pw4", rho_slope=0.0)
        eval_arm("pw4_cf0", cum_pwcf0, ok_pwcf0, sl_pwcf0)
        cum_pwcf4, ok_pwcf4, sl_pwcf4 = crossfit_tv_baseline(obs, events, fb, kind="pw4", rho_slope=4.0)
        eval_arm("pw4_cf4", cum_pwcf4, ok_pwcf4, sl_pwcf4)

        # Smooth quadratic-time baseline (4-param): in-sample & CF rho=0
        cum_tqin, ok_tqin, sl_tqin = fit_predict_tv_baseline(obs, events, all_i, all_i, kind="tquad", rho_slope=0.0)
        eval_arm("tquad_in0", cum_tqin, ok_tqin, sl_tqin)
        cum_tqcf0, ok_tqcf0, sl_tqcf0 = crossfit_tv_baseline(obs, events, fb, kind="tquad", rho_slope=0.0)
        eval_arm("tquad_cf0", cum_tqcf0, ok_tqcf0, sl_tqcf0)
    return rows


def run_parts_bc(D, R: int, workers: int | None):
    rng = np.random.default_rng(MAIN_SEED)
    z = D["z"]
    D_light = dict(
        zb={b: [z[i] for i in D["idx"][b]] for b in BATCHES},
        fb={b: D["folds"][D["idx"][b]] for b in BATCHES},
        H=D["H"],
        truth=D["truth"],
        fail_prob=D["complete_fail_prob"],
        lam=D["lam"],
        tau=D["tau"],
    )
    tasks = []
    for rep in range(R):
        uniforms = [rng.random(max(len(p) - 1, 0)) for p in z]
        ub_by_batch = {b: [uniforms[i] for i in D["idx"][b]] for b in BATCHES}
        tasks.append((rep, ub_by_batch, D_light))

    all_rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_part_bc_worker, tasks):
            all_rows.extend(res)
    df = pd.DataFrame(all_rows)

    arm_order = [
        "naive", "known_pl", "const_in0", "const_cf0", "const_cf16",
        "pw4_in0", "pw4_cf0", "pw4_cf4", "tquad_in0", "tquad_cf0",
    ]
    rows = []
    for b in BATCHES:
        gb = df[df.batch == b]
        se_unit = D["complete_se_pct"][b]
        for arm in arm_order:
            g = gb[gb.arm == arm]
            x = g["signed_pct"].dropna()
            fe = g["fail_err_pp"].dropna()
            mw = g["max_event_weight"].dropna()
            sd = float(x.std(ddof=1)) if len(x) > 1 else float("nan")
            rows.append(
                dict(
                    batch=b,
                    arm=arm,
                    n_ok=int(g["fit_success"].sum()),
                    rel_bias_pct=round(float(x.mean()), 3),
                    mcse_pct=round(_mcse(x), 3),
                    mape_pct=round(float(x.abs().mean()), 3),
                    cond_sd_pct=round(sd, 3),
                    bias_over_cond_sd=round(float(x.mean() / sd), 2) if (np.isfinite(sd) and sd > 0) else float("nan"),
                    complete_unit_se_pct=round(se_unit, 2),
                    bias_over_unit_se=round(float(x.mean() / se_unit), 2),
                    fail_prob_bias_pp=round(float(fe.mean()), 2),
                    fail_prob_mcse_pp=round(_mcse(fe), 2),
                    mean_slope=round(float(g["slope"].mean()), 3) if g["slope"].notna().any() else float("nan"),
                    max_weight_overall=round(float(mw.max()), 1) if len(mw) else float("nan"),
                )
            )
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--npz", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("results/matr_baseline_policy_checks"))
    ap.add_argument("--R", type=int, default=200)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--quick-check", action="store_true", help="Fast smoke test (R=20)")
    args = ap.parse_args()

    root = args.root.resolve()
    npz_path = (args.npz or root / "results" / "derived_trajectories.npz").resolve()
    out_dir = (root / args.out_dir if not args.out_dir.is_absolute() else args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    R = 20 if args.quick_check else args.R

    D = load_matr_design(npz_path, root)
    print(f"Loaded MATR design (124 cells, ids_sorted={D['is_sorted']}), R={R}", flush=True)

    t0 = time.time()
    print("\n=== Part A: Policy-rule sensitivity (Table S16) ===", flush=True)
    part_a = run_part_a(D, root, R=R, workers=args.workers)
    part_a.to_csv(out_dir / "matr_policy_rules_expanded.csv", index=False)
    for rname, target in [
        ("continuous_cloglog", 0.10),
        ("continuous_cloglog", 0.40),
        ("soft_threshold", 0.40),
        ("periodic_25", 0.40),
        ("periodic_50", 0.40),
    ]:
        sub = part_a[(part_a.rule == rname) & (part_a.target == target)]
        print(f"\n-- Rule: {rname} (target={target:.0%}) --")
        cols = ["batch", "arm", "n_ok", "rel_bias_pct", "mcse_pct", "mape_pct",
                "shift_from_naive_cycles", "crude_minus_net_cycles", "max_event_weight_overall"]
        print(sub[cols].to_string(index=False))
    print(f"[Part A done in {time.time() - t0:.1f} s]", flush=True)

    t1 = time.time()
    print("\n=== Parts B & C: MATR time-varying baseline + Bias/SD + Horizon failure risk ===", flush=True)
    part_bc = run_parts_bc(D, R=R, workers=args.workers)
    part_bc.to_csv(out_dir / "matr_tv_baseline_and_inference.csv", index=False)
    print(part_bc.to_string(index=False))
    print(f"[Parts B & C done in {time.time() - t1:.1f} s]", flush=True)
    print(f"\nDone. Wrote outputs to {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
