#!/usr/bin/env python3
"""Nested cross-validation of the ridge and cumulative censoring-survival accuracy for MATR (Table S39).

For every candidate ridge the script reports held-out scores and the error of the fitted
log censoring survival against its known value. Nested selection chooses the penalty within
each outer training fold from inner cross-fitted censoring likelihood; the known censoring
survival is never used for selection.

Usage:
    python code/matr_nested_ridge.py --root . --matr DATA/MATR --R 200 --ridges 4 16 64
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd


def _row_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float | int]:
    y = np.asarray(y, float)
    p = np.clip(np.asarray(p, float), 1e-15, 1.0 - 1e-15)
    prevalence = float(y.mean()) if len(y) else float("nan")
    brier = float(np.mean((p - y) ** 2)) if len(y) else float("nan")
    null = prevalence * (1.0 - prevalence) if np.isfinite(prevalence) else float("nan")
    logloss = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log1p(-p))) if len(y) else float("nan")
    return {
        "n_rows": int(len(y)),
        "n_events": int(y.sum()) if len(y) else 0,
        "prevalence": prevalence,
        "mean_predicted": float(p.mean()) if len(p) else float("nan"),
        "brier": brier,
        "brier_no_skill_ratio": brier / null if np.isfinite(null) and null > 0.0 else float("nan"),
        "log_loss": logloss,
    }


def _probabilities_from_fit(fit: Any, x: np.ndarray) -> np.ndarray:
    mu = np.exp(np.clip(float(fit.intercept) + float(fit.slope) * np.asarray(x, float), -30.0, 30.0))
    return np.clip(-np.expm1(-mu), 1e-15, 1.0 - 1e-15)


def _score_crossfit_candidate(core: Any, observed: Sequence[np.ndarray], events: np.ndarray,
                              folds: np.ndarray, ridge: float, policy_start: int
                              ) -> tuple[list[np.ndarray], list[Any], dict[str, float | int]]:
    predictions, fits = core.fit_crossfit_cumhaz(
        observed, events, folds, policy_start=policy_start, ridge_slope=float(ridge)
    )
    yy: list[np.ndarray] = []
    pp: list[np.ndarray] = []
    for fit, fold_id in zip(fits, sorted(np.unique(folds))):
        test = np.flatnonzero(folds == fold_id)
        x, y = core.person_period(observed, events, test, policy_start=policy_start)
        yy.append(y)
        pp.append(_probabilities_from_fit(fit, x))
    return predictions, fits, _row_metrics(np.concatenate(yy), np.concatenate(pp))


def _nested_outer_predictions(core: Any, observed: Sequence[np.ndarray], events: np.ndarray,
                              folds: np.ndarray, ridges: Sequence[float], policy_start: int
                              ) -> tuple[list[np.ndarray], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    predictions: list[np.ndarray | None] = [None] * len(observed)
    selection_rows: list[dict[str, Any]] = []
    inner_rows: list[dict[str, Any]] = []
    yy: list[np.ndarray] = []
    pp: list[np.ndarray] = []

    candidates = sorted({float(x) for x in ridges})
    for outer_fold in sorted(np.unique(folds)):
        train = np.flatnonzero(folds != outer_fold)
        test = np.flatnonzero(folds == outer_fold)
        if len(np.unique(folds[train])) < 2:
            raise RuntimeError("nested ridge selection requires at least two inner unit folds")

        losses: list[tuple[float, float]] = []
        for ridge in candidates:
            _, _, metrics = _score_crossfit_candidate(
                core,
                [observed[i] for i in train],
                events[train],
                folds[train],
                ridge,
                policy_start,
            )
            loss = float(metrics["log_loss"])
            losses.append((loss, ridge))
            inner_rows.append({
                "outer_fold": int(outer_fold),
                "candidate_ridge": ridge,
                **metrics,
            })
        best_loss, selected = min(losses, key=lambda z: (z[0], z[1]))

        x_train, y_train = core.person_period(observed, events, train, policy_start=policy_start)
        fit = core.fit_cloglog_fast(x_train, y_train, ridge_slope=selected)
        if not fit.success:
            raise RuntimeError(f"outer-fold ridge fit failed for fold {outer_fold}: {fit.message}")
        for i in test:
            predictions[i] = core.fitted_cumhaz_before(
                observed[i], fit.intercept, fit.slope, policy_start=policy_start
            )
        x_test, y_test = core.person_period(observed, events, test, policy_start=policy_start)
        p_test = _probabilities_from_fit(fit, x_test)
        yy.append(y_test)
        pp.append(p_test)
        selection_rows.append({
            "outer_fold": int(outer_fold),
            "selected_ridge": selected,
            "inner_log_loss": best_loss,
            "outer_train_units": int(len(train)),
            "outer_test_units": int(len(test)),
            "outer_test_rows": int(len(y_test)),
            "outer_test_events": int(y_test.sum()),
            "outer_test_log_loss": float(_row_metrics(y_test, p_test)["log_loss"]),
            "intercept": float(fit.intercept),
            "slope": float(fit.slope),
            "fit_success": bool(fit.success),
            "fit_method": str(fit.method),
        })

    if any(x is None for x in predictions):
        raise RuntimeError("nested outer-fold predictions are incomplete")
    metrics = _row_metrics(np.concatenate(yy), np.concatenate(pp))
    metrics["mean_fitted_slope"] = float(np.mean([r["slope"] for r in selection_rows]))
    return [np.asarray(x, float) for x in predictions], selection_rows, inner_rows, metrics  # type: ignore[arg-type]


def _g_diagnostic(core: Any, times: np.ndarray, oracle: Sequence[np.ndarray], fitted: Sequence[np.ndarray],
                  u: int) -> dict[str, float | int] | None:
    at = np.flatnonzero(times >= u)
    if len(at) == 0:
        return None
    log_g = np.asarray([-oracle[i][min(u, len(oracle[i]) - 1)] for i in at], float)
    log_ghat = np.asarray([-fitted[i][min(u, len(fitted[i]) - 1)] for i in at], float)
    err = log_ghat - log_g
    if np.std(log_g) > 0.0 and len(log_g) > 2:
        slope = float(np.cov(log_g, log_ghat, ddof=1)[0, 1] / np.var(log_g, ddof=1))
        intercept = float(log_ghat.mean() - slope * log_g.mean())
    else:
        slope = intercept = float("nan")
    diag = core.weight_diagnostics(times, fitted, [u])[0]
    return {
        "time": int(u),
        "n_at_risk": int(len(at)),
        "mean_logG_error": float(err.mean()),
        "rmse_logG": float(np.sqrt(np.mean(err ** 2))),
        "p05_logG_error": float(np.quantile(err, 0.05)),
        "p95_logG_error": float(np.quantile(err, 0.95)),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "ess_over_n_at_risk": float(diag["ess_over_n_at_risk"]),
        "max_log_weight": float(diag["max_log_weight"]),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--matr", required=True, type=Path)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--ridges", type=float, nargs="+", default=[4, 16, 64])
    ap.add_argument("--R", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20260725)
    ap.add_argument("--target-censor", type=float, default=0.40)
    ap.add_argument("--baseline-cycles", type=int, default=50)
    ap.add_argument("--skip-nested-selection", action="store_true")
    args = ap.parse_args()

    root = args.root.resolve()
    out = (args.out_dir or root / "results" / "matr_nested_ridge").resolve()
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(root / "code" / "src"))
    import sensitivity_common as c

    data, _, _, core, surv = c.load_primary_data(root, args.matr.resolve(), args.baseline_cycles, 5)
    idx = {b: np.flatnonzero(data.batches == b) for b in c.PRIMARY_BATCHES}
    horizon = {b: float(np.median(data.life[ii])) for b, ii in idx.items()}
    z, _, tau = core.standardize_policy_paths(data.ir_raw, policy_start=args.baseline_cycles)
    lam = {
        b: core.calibrate_lambda0(
            [z[i] for i in ii], 1.0, tau, args.target_censor, policy_start=args.baseline_cycles
        )
        for b, ii in idx.items()
    }

    rng = np.random.default_rng(args.seed)
    g_rows: list[dict[str, Any]] = []
    score_rows: list[dict[str, Any]] = []
    nested_g_rows: list[dict[str, Any]] = []
    nested_score_rows: list[dict[str, Any]] = []
    nested_selection_rows: list[dict[str, Any]] = []
    nested_inner_rows: list[dict[str, Any]] = []
    nested_estimator_rows: list[dict[str, Any]] = []

    for replicate in range(args.R):
        uniforms = [rng.random(max(len(x) - 1, 0)) for x in z]
        for batch, ii in idx.items():
            tt, ev, obs, oracle = core.overlay_from_uniforms(
                [z[i] for i in ii], 1.0, tau, lam[batch], [uniforms[i] for i in ii],
                policy_start=args.baseline_cycles,
            )
            folds = data.folds[ii]
            for ridge in sorted({float(x) for x in args.ridges}):
                fitted, fits, metrics = _score_crossfit_candidate(
                    core, obs, ev, folds, ridge, args.baseline_cycles
                )
                score_rows.append({
                    "replicate": replicate,
                    "batch": batch,
                    "ridge": ridge,
                    **metrics,
                    "mean_fitted_slope": float(np.mean([f.slope for f in fits])),
                })
                for fraction in (0.25, 0.50, 1.0):
                    u = max(1, int(round(fraction * horizon[batch])))
                    row = _g_diagnostic(core, tt, oracle, fitted, u)
                    if row is not None:
                        g_rows.append({
                            "replicate": replicate,
                            "batch": batch,
                            "ridge": ridge,
                            "checkpoint_fraction": fraction,
                            **row,
                        })

            if not args.skip_nested_selection:
                selected, selections, inner, metrics = _nested_outer_predictions(
                    core, obs, ev, folds, args.ridges, args.baseline_cycles
                )
                nested_score_rows.append({"replicate": replicate, "batch": batch, **metrics})
                nested_selection_rows.extend(
                    {"replicate": replicate, "batch": batch, **row} for row in selections
                )
                nested_inner_rows.extend(
                    {"replicate": replicate, "batch": batch, **row} for row in inner
                )
                for fraction in (0.25, 0.50, 1.0):
                    u = max(1, int(round(fraction * horizon[batch])))
                    row = _g_diagnostic(core, tt, oracle, selected, u)
                    if row is not None:
                        nested_g_rows.append({
                            "replicate": replicate,
                            "batch": batch,
                            "checkpoint_fraction": fraction,
                            **row,
                        })

                truth = float(np.mean(np.minimum(data.life[ii], horizon[batch])))
                nt, ns, _ = surv.km(tt, ev)
                st, ss = core.weighted_product_limit(tt, ev, selected)
                ot, os = core.weighted_product_limit(tt, ev, oracle)
                estimates = {
                    "naive": float(surv.rmrl_from_survival(nt, ns, 0.0, horizon[batch])),
                    "nested_selected_tv_ipcw": float(surv.rmrl_from_survival(st, ss, 0.0, horizon[batch])),
                    "oracle_product_limit": float(surv.rmrl_from_survival(ot, os, 0.0, horizon[batch])),
                    "oracle_ht": float(core.ht_ipcw_rmst(tt, ev, oracle, horizon[batch])),
                }
                for arm, estimate in estimates.items():
                    nested_estimator_rows.append({
                        "replicate": replicate,
                        "batch": batch,
                        "arm": arm,
                        "H": horizon[batch],
                        "truth": truth,
                        "estimate": estimate,
                        "signed_error_pct": 100.0 * (estimate - truth) / truth,
                        "absolute_error_pct": abs(100.0 * (estimate - truth) / truth),
                    })
        if (replicate + 1) % 5 == 0 or replicate + 1 == args.R:
            print(f"replicate {replicate + 1}/{args.R}", flush=True)

    score_df = pd.DataFrame(score_rows)
    g_df = pd.DataFrame(g_rows)
    score_df.to_csv(out / "ridge_row_scores.csv", index=False)
    g_df.to_csv(out / "ridge_cumulative_G_diagnostics.csv", index=False)
    score_summary = (
        score_df.groupby(["batch", "ridge"])
        .agg(
            log_loss=("log_loss", "mean"),
            brier_no_skill_ratio=("brier_no_skill_ratio", "mean"),
            mean_fitted_slope=("mean_fitted_slope", "mean"),
            events=("n_events", "sum"),
            rows=("n_rows", "sum"),
        )
        .reset_index()
    )
    score_summary.to_csv(out / "ridge_row_score_summary.csv", index=False)
    g_summary = (
        g_df.groupby(["batch", "ridge", "checkpoint_fraction"])
        .agg(
            mean_logG_error=("mean_logG_error", "mean"),
            rmse_logG=("rmse_logG", "mean"),
            calibration_slope=("calibration_slope", "mean"),
            p10_ess_over_n=("ess_over_n_at_risk", lambda x: np.quantile(x, 0.10)),
            p95_max_log_weight=("max_log_weight", lambda x: np.quantile(x, 0.95)),
        )
        .reset_index()
    )
    g_summary.to_csv(out / "ridge_cumulative_G_summary.csv", index=False)

    if not args.skip_nested_selection:
        nested_score_df = pd.DataFrame(nested_score_rows)
        nested_g_df = pd.DataFrame(nested_g_rows)
        nested_selection_df = pd.DataFrame(nested_selection_rows)
        pd.DataFrame(nested_inner_rows).to_csv(out / "nested_inner_ridge_scores.csv", index=False)
        nested_selection_df.to_csv(out / "nested_selection_folds.csv", index=False)
        nested_score_df.to_csv(out / "nested_selected_row_scores.csv", index=False)
        nested_g_df.to_csv(out / "nested_selected_cumulative_G_diagnostics.csv", index=False)
        selection_frequency = (
            nested_selection_df.groupby(["batch", "selected_ridge"])
            .size().rename("outer_fold_selections").reset_index()
        )
        selection_frequency["selection_fraction"] = selection_frequency.groupby("batch")[
            "outer_fold_selections"
        ].transform(lambda x: x / x.sum())
        selection_frequency.to_csv(out / "nested_selection_frequency.csv", index=False)
        nested_score_summary = (
            nested_score_df.groupby("batch")
            .agg(
                log_loss=("log_loss", "mean"),
                brier_no_skill_ratio=("brier_no_skill_ratio", "mean"),
                mean_fitted_slope=("mean_fitted_slope", "mean"),
                events=("n_events", "sum"),
                rows=("n_rows", "sum"),
            )
            .reset_index()
        )
        nested_score_summary.to_csv(out / "nested_selected_row_score_summary.csv", index=False)
        nested_g_summary = (
            nested_g_df.groupby(["batch", "checkpoint_fraction"])
            .agg(
                mean_logG_error=("mean_logG_error", "mean"),
                rmse_logG=("rmse_logG", "mean"),
                calibration_slope=("calibration_slope", "mean"),
                p10_ess_over_n=("ess_over_n_at_risk", lambda x: np.quantile(x, 0.10)),
                p95_max_log_weight=("max_log_weight", lambda x: np.quantile(x, 0.95)),
            )
            .reset_index()
        )
        nested_g_summary.to_csv(out / "nested_selected_cumulative_G_summary.csv", index=False)
        estimator_df = pd.DataFrame(nested_estimator_rows)
        estimator_df.to_csv(out / "nested_selected_estimator_replicates.csv", index=False)
        estimator_summary = (
            estimator_df.groupby(["batch", "arm"])
            .agg(
                n_overlays=("replicate", "count"),
                mean_signed_error_pct=("signed_error_pct", "mean"),
                mean_absolute_error_pct=("absolute_error_pct", "mean"),
                mcse_signed_error_pct=("signed_error_pct", lambda x: x.std(ddof=1) / np.sqrt(len(x))),
            )
            .reset_index()
        )
        estimator_summary.to_csv(out / "nested_selected_estimator_summary.csv", index=False)

    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
