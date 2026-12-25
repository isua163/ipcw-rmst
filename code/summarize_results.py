#!/usr/bin/env python3
"""Build summary tables and figure source data from the archived replication files.

Reads only results/ and needs no raw data. Run it after any analysis script to refresh

  results/matr_estimators/       estimator_summary.csv, paired_differences.csv
  results/matr_primary/          restricted_time_estimands.csv
  results/matr_fold_rescaling/   scores_and_positivity.csv (Table S40)
  results/matr_bootstrap/        cell_composition.csv
  results/first_passage/         summary.csv
  results/xjtu_scaled_policy/    summary.csv
  results/simulation/            comparison_summary.csv
  results/simulation_expanded/   support_compact.csv, diagnostics_vs_error_*.csv
  figure_source_data/            Figure_1.csv, Figure_2.csv, Figure_3AB.csv, Figure_3CD.csv,
                                 Figure_4A.csv, Figure_4BC.csv, Figure_5A.csv, Figure_5B.csv

Files whose values have not changed are left as they are. With --check nothing is written: every
table is recomputed and compared with the stored file.

Usage (from the repository root):
    python code/summarize_results.py
    python code/summarize_results.py --check
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ARM_FOLD = "nested_preprocessing_crossfit"  # cross-fitted model with within-fold rescaling
BATCHES = ["MATR-05-12", "MATR-06-30", "MATR-04-12"]
SHORT = {"MATR-05-12": "May", "MATR-06-30": "June", "MATR-04-12": "April"}
LONG = {"MATR-05-12": "May 2017", "MATR-06-30": "June 2017", "MATR-04-12": "April 2018"}


def mcse(x) -> float:
    x = np.asarray(x, float)
    return float(x.std(ddof=1) / np.sqrt(len(x)))


def read(path: Path) -> pd.DataFrame:
    """Read a CSV file; an uncompressed file from a new run takes precedence over the archived .gz."""
    plain = path.with_suffix("")
    if path.suffix == ".gz" and plain.exists():
        path = plain
    return pd.read_csv(path, encoding="utf-8-sig")


# ------------------------------------------------------------------ MATR
def matr_errors(res: Path) -> pd.DataFrame:
    """Percentage error per replication, batch, and arm at H_0 (cross-fitted, known, and in-sample arms)."""
    cf = read(res / "matr_estimators/paired_replicates.csv")
    ins = read(res / "matr_insample_fits/matr_insample_replicates.csv")
    d = pd.concat([cf, ins[~ins.arm.isin(cf.arm.unique())]])
    d = d[d.h_frac == 1.0]
    return d.pivot_table(index=["batch", "replicate"], columns="arm", values="signed_pct")


def estimator_tables(w: pd.DataFrame):
    rows, pairs = [], []
    for b in BATCHES:
        d = w.loc[b].dropna(axis=1, how="all")
        for a in d.columns:
            rows.append(dict(batch=b, arm=a, mean=d[a].mean(), mcse=mcse(d[a]), mape=d[a].abs().mean(),
                             mape_mcse=mcse(d[a].abs()), n=len(d)))
            if a == "naive":
                continue
            k, n, ab = d[a] - d.known_pl, d[a] - d.naive, d[a].abs() - d.naive.abs()
            pairs.append(dict(batch=b, arm=a, minus_known=k.mean(), minus_known_mcse=mcse(k), minus_naive=n.mean(),
                              minus_naive_mcse=mcse(n), abs_minus_naive=ab.mean(), abs_minus_naive_mcse=mcse(ab)))
    return pd.DataFrame(rows), pd.DataFrame(pairs)


def restricted_time_estimands(res: Path) -> pd.DataFrame:
    g = read(res / "matr_primary/estimand_gap.csv")
    g = g[g.beta == 1.0].set_index("scope").loc[BATCHES]
    return pd.DataFrame({"batch": BATCHES, "H": g.H.values, "net_rmst": g.truth_net_rmst.values,
                         "H_minus_RMTL1": g.exact_crude_rmst.values, "operating_time": g.exact_any_exit_rmst.values,
                         "H_minus_RMTL1_minus_net": g.estimand_gap.values, "operating_minus_net": g.any_exit_minus_net.values,
                         "RMTL_replacement": g.crude_minus_any_exit.values})


def fold_rescaling(res: Path) -> pd.DataFrame:
    """Held-out scores pooled over folds and replications, and weight diagnostics (Table S40)."""
    d = res / "matr_fold_rescaling"
    h, w, e = (read(d / f) for f in ("heldout_calibration.csv", "weight_diagnostics.csv", "event_time_diagnostics.csv.gz"))
    w = w[(w.arm == ARM_FOLD) & (w.checkpoint_fraction_H == 1.0)]
    e = e[e.arm == ARM_FOLD]
    rows = []
    for b in BATCHES:
        g, wb = h[h.batch == b], w[w.scope == b]
        n = g.n_rows
        rate = g.n_censor_events.sum() / n.sum()
        brier = (g.brier_score * n).sum() / n.sum()
        r = e[e.scope == b].groupby("replicate").agg(n=("n_at_risk", "min"), ess=("ess_over_n_at_risk", "min"),
                                                      mw=("max_weight", "max"), inc=("weighted_hazard_increment", "max"))
        rows.append(dict(batch=b, censor_events=g.n_censor_events.sum(), person_period_rows=n.sum(), folds=len(g),
                         folds_without_events=(g.n_censor_events == 0).sum(), observed_rate=rate,
                         mean_predicted=(g.mean_predicted_censor_probability * n).sum() / n.sum(), brier=brier,
                         scaled_brier=1 - brier / (rate * (1 - rate)), log_loss=(g.log_loss * n).sum() / n.sum(),
                         p10_ess_over_n_at_H=wb.ess_over_n_at_risk.quantile(.1), p95_max_weight_at_H=wb.max_weight.quantile(.95),
                         median_min_risk_set=r.n.median(), p10_min_risk_set=r.n.quantile(.1), p05_min_ess_over_n=r.ess.quantile(.05),
                         p95_max_weight=r.mw.quantile(.95), max_weight=r.mw.max(), max_hazard_increment=r.inc.max(),
                         replications_max_weight_above_100=(r.mw > 100).sum()))
    return pd.DataFrame(rows)


def cell_composition(res: Path) -> pd.DataFrame:
    """Between-resample SD net of inner Monte Carlo variance, from the outer cell bootstrap."""
    x = read(res / "matr_bootstrap/replicate_estimates.csv.gz")
    e = {a: 100 * (x[c] / x.truth_net_rmst - 1) for a, c in
         (("naive", "naive"), ("known", "oracle_tv_ipcw"), ("cf16", "crossfit_tv_ipcw"))}
    stats = {"crossfit_minus_naive": e["cf16"] - e["naive"], "change_in_absolute_error": e["cf16"].abs() - e["naive"].abs(),
             "known_weight_bias": e["known"]}
    rows = []
    for s, v in stats.items():
        g = v.groupby([x.batch_label, x.outer_b])
        m, iv = g.mean(), g.var(ddof=1)
        for b in BATCHES:
            raw = m[b].var(ddof=1)
            inner = iv[b].mean() / x.inner_r.nunique()
            sd = np.sqrt(max(raw - inner, 0.0))
            c = m[b].mean()
            rows.append(dict(batch=b, statistic=s, mean=c, percentile_lo=np.percentile(m[b], 2.5),
                             percentile_hi=np.percentile(m[b], 97.5), sd_boot=sd, inner_share=inner / raw,
                             adjusted_lo=c - 1.96 * sd, adjusted_hi=c + 1.96 * sd))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ simulations and XJTU-SY
FP = ["fp_reference", "fp_heterogeneous", "fp_heavy", "fp_heavy_heterogeneous", "fp_small", "fp_proxy"]


def first_passage_replicates(res: Path) -> pd.DataFrame:
    """Join the per-scenario files of a new run, or read the archived joint file."""
    parts = [res / "first_passage" / f"{s}.csv" for s in FP]
    if all(p.exists() for p in parts):
        return pd.concat([read(p) for p in parts], ignore_index=True)
    return read(res / "first_passage/replicates.csv")


def first_passage(res: Path) -> pd.DataFrame:
    d = first_passage_replicates(res)
    rows = []
    for s, g in d.groupby("scenario", sort=False):
        r = dict(scenario=s, n_rep=len(g), replaced_before_H=g.replaced_before_H.mean(),
                 p90_max_exact_w=np.exp(np.percentile(g.max_exact_logw, 90)))
        for a in ("naive", "known_pl", "known_ht", "ridge0", "ridge4", "ridge16", "firth"):
            e = g[f"err_{a}"]
            r.update({a: e.mean(), f"{a}_mcse": mcse(e), f"{a}_mae": e.abs().mean()})
        r.update({f"slope_{a}": g[f"slope_{a}"].mean() for a in ("ridge0", "ridge4", "ridge16", "firth")})
        rows.append(r)
    return pd.DataFrame(rows)


def xjtu_scaled(res: Path) -> pd.DataFrame:
    d = read(res / "xjtu_scaled_policy/replicates.csv")
    rows = []
    for (k, b), g in d.groupby(["kind", "beta"]):
        r = dict(kind=k, beta=b)
        for a in ("naive", "known_pl", "known_ht", "ridge16", "firth"):
            e = g[f"err_{a}"].dropna()
            r.update({a: e.mean(), f"{a}_se": mcse(e), f"{a}_mae": e.abs().mean(), f"{a}_n": float(len(e))})
        r.update(p_maxw_gt1000=(g.max_exact_logw > np.log(1000)).mean(), med_maxw=np.exp(g.max_exact_logw.median()),
                 rep_before_H=g.replaced_before_H.mean(), ridge16_maxlogw_max=g.max_logw_ridge16.max(),
                 firth_maxlogw_max=g.max_logw_firth.max())
        rows.append(r)
    return pd.DataFrame(rows)


SIM_ARMS = {"naive_km": "naive", "ipcw_tv_same_sample_unpenalized": "in_sample", "ipcw_tv_crossfit_ridge": "cross_fitted",
            "ipcw_tv_oracle": "known_weight"}


def simulation_comparison(res: Path) -> pd.DataFrame:
    """results/simulation was fitted without a penalty; results/simulation_ridge16 repeats it with rho = 16."""
    a, b = read(res / "simulation/estimator_summary.csv"), read(res / "simulation_ridge16/estimator_summary.csv")
    b16 = {"ipcw_tv_same_sample_ridge": "in_sample_rho16", "ipcw_tv_crossfit_ridge": "cross_fitted_rho16"}
    d = pd.concat([a.assign(arm=a.arm.map(SIM_ARMS)), b.assign(arm=b.arm.map(b16))]).dropna(subset=["arm"])
    return d[["scenario", "arm", "mean_bias_pct", "mcse_bias_pct", "mean_absolute_error_pct"]].sort_values(["scenario", "arm"]).reset_index(drop=True)


def support_compact(res: Path) -> pd.DataFrame:
    w = read(res / "simulation_expanded/weight_diagnostics.csv.gz")
    r = w.groupby(["scenario", "arm", "seed", "replicate"]).agg(ess=("ess_over_n_at_risk", "min"), n=("n_at_risk", "min"),
                                                               mw=("max_weight", "max"), lw=("max_log_weight", "max")).reset_index()
    g = r.groupby(["scenario", "arm"])
    q = lambda c, p: g[c].quantile(p)
    return pd.DataFrame({"n_replicates": g.size(), "p10_min_ess_over_n": q("ess", .1), "median_min_n_at_risk": q("n", .5),
                         "p10_min_n_at_risk": q("n", .1), "p95_max_weight": q("mw", .95), "max_max_weight": g.mw.max(),
                         "p95_max_log_weight": q("lw", .95), "max_max_log_weight": g.lw.max()}).reset_index()


DIAG = ["min_n_at_risk_event", "p10_ess_over_n_event", "min_ess_over_n_event", "max_log_weight_event",
        "max_event_hazard_increment", "max_largest_unit_risk_weight_share"]


def diagnostics_vs_error(res: Path):
    """Scenario medians of observable diagnostics, and their rank correlation with error across runs."""
    e = read(res / "simulation_expanded/replicates.csv")
    s = read(res / "simulation_expanded/event_support_replicates.csv")
    key = ["scenario", "seed", "replicate"]
    err = e[e.arm.isin(["naive_km", "ipcw_tv_crossfit_ridge", "ipcw_tv_oracle"])].pivot_table(index=key, columns="arm", values="bias_pct")
    f = s[s.arm == "ipcw_tv_crossfit_ridge"].set_index(key)
    o = s[s.arm == "ipcw_tv_oracle"].set_index(key)
    rows, rho = [], []
    for sc in sorted(set(f.index.get_level_values(0)) - {"large_n"}):
        g, a, b = err.loc[sc], f.loc[sc], o.loc[sc]
        r = dict(scenario=sc, naive=g.naive_km.mean(), fit=g.ipcw_tv_crossfit_ridge.mean(), known=g.ipcw_tv_oracle.mean(),
                 fit_abs=g.ipcw_tv_crossfit_ridge.abs().mean(), known_abs=g.ipcw_tv_oracle.abs().mean())
        r.update({c: a[c].median() for c in DIAG})
        r.update(o_min_n=b.min_n_at_risk_event.median(), o_p10ess=b.p10_ess_over_n_event.median(),
                 o_maxlogw=b.max_log_weight_event.median(), o_share=b.max_largest_unit_risk_weight_share.median())
        rows.append(r)
        for c in ("max_log_weight_event", "min_n_at_risk_event", "p10_ess_over_n_event"):
            rho.append(dict(scenario=sc, diag=c, rho_abs_fit=a[c].corr(g.ipcw_tv_crossfit_ridge.abs(), method="spearman"),
                            rho_abs_known=a[c].corr(g.ipcw_tv_oracle.abs(), method="spearman")))
    t = pd.DataFrame(rows)
    gap = (t.fit - t.known).abs()
    cor = pd.DataFrame([dict(diagnostic=c, spearman_known_weight_bias=t[c].corr(t.known, method="spearman"),
                             spearman_fitted_minus_known=t[c].corr(gap, method="spearman")) for c in DIAG])
    return t, pd.DataFrame(rho), cor


def diagnostics_matr(res: Path) -> pd.DataFrame:
    """Per-replication minimum relative ESS and largest at-risk weight at failure times, rho = 16 and known weights."""
    d = read(res / "matr_primary/event_time_diagnostics.csv.gz")
    d = d[d.beta == 1.0]
    r = d.groupby(["scope", "arm", "replicate"]).agg(ess=("ess_over_n_at_risk", "min"), mw=("max_weight", "max"), n=("n_at_risk", "min"))
    s = read(res / "matr_primary/estimator_summary.csv")
    s = s[s.beta == 1.0].set_index(["scope", "arm"]).mean_signed_gap_pct
    rows = []
    for b in BATCHES:
        f, k = r.loc[(b, "crossfit_tv_ipcw")], r.loc[(b, "oracle_tv_ipcw")]
        rows.append(dict(scope=b, known=s[(b, "oracle_tv_ipcw")], fit=s[(b, "crossfit_tv_ipcw")], f_min_ess_med=f.ess.median(),
                         f_maxw_med=f.mw.median(), o_maxw_med=k.mw.median(), o_maxw_max=k.mw.max(), min_n_med=f.n.median()))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figure source data
COVARIATE_SETS = {"IR": "IR", "Tmax": "Tmax", "IR_Tmax": "IR+Tmax"}


def figure_5a(res: Path) -> pd.DataFrame:
    i = read(res / "matr_replacement_intensity/intensity_summary.csv")
    i = i[(i.batch == "MATR-06-30") & i.design.str.startswith("target_")].copy()
    i.insert(1, "target_pct", (100 * i.design.str.removeprefix("target_").astype(float)).round(6))
    return i[["batch", "target_pct", "arm", "signed", "signed_mcse", "mae", "mae_mcse"]].reset_index(drop=True)


def figures(res: Path, est: pd.DataFrame, pair: pd.DataFrame, targets: pd.DataFrame, sim: pd.DataFrame) -> dict[str, pd.DataFrame]:
    E, P = est.set_index(["batch", "arm"]), pair.set_index(["batch", "arm"])
    kp = read(res / "matr_estimators/known_probability_precise.csv").set_index(["batch", "arm"])
    out = {}
    j = "MATR-06-30"
    rows = [dict(term=t, value=E.loc[(j, a), "mean"], mcse=E.loc[(j, a), "mcse"], value_20000=kp.loc[(j, q), "mean"],
                 mcse_20000=kp.loc[(j, q), "mcse"]) for t, a, q in (("naive", "naive", "naive"), ("known_weight", "known_pl", "pl"))]
    rows += [dict(term=t, value=P.loc[(j, a), "minus_known"], mcse=P.loc[(j, a), "minus_known_mcse"]) for t, a in
             (("censoring_model_insample_rho0", "insample_ridge0"), ("censoring_model_crossfit_rho0", "ridge0"),
              ("censoring_model_crossfit_rho16", "ridge16"))]
    out["Figure_1.csv"] = pd.DataFrame(rows)

    arms = [("naive", "naive"), ("known_weight", "known_pl"), ("insample_rho0", "insample_ridge0"), ("crossfit_rho0", "ridge0"),
            ("crossfit_rho0_cap10", "ridge0_cap10"), ("crossfit_rho4", "ridge4"), ("crossfit_rho16", "ridge16")]
    rows = [dict(batch=SHORT[b], estimator=n, **E.loc[(b, a), ["mean", "mcse", "mape", "mape_mcse"]].to_dict(), replications=200)
            for b in BATCHES for n, a in arms]
    rows += [dict(batch=SHORT[b], estimator="known_weight", mean=kp.loc[(b, "pl"), "mean"], mcse=kp.loc[(b, "pl"), "mcse"],
                  mape=kp.loc[(b, "pl"), "mean_abs"], replications=20000) for b in BATCHES]
    out["Figure_2.csv"] = pd.DataFrame(rows)

    cf = read(res / "matr_horizon_covariates/covariate_omission_rho0_summary.csv").set_index(["batch", "arm"])
    ins = read(res / "matr_insample_specification/covariate_omission_insample_rho0_summary.csv").set_index(["batch", "signal"])
    rows = []
    for b in BATCHES:
        for n, a in (("naive", "naive"), ("known_weight", "known_pl")):
            rows.append(dict(batch=LONG[b], specification=n, fitting="none", mean=E.loc[(b, a), "mean"], mcse=E.loc[(b, a), "mcse"]))
        for n, sig in COVARIATE_SETS.items():
            i, c = ins.loc[(b, sig)], cf.loc[(b, f"{sig}_ridge0")]
            rows.append(dict(batch=LONG[b], specification=n, fitting="in_sample", mean=i.rel_bias, mcse=i.mcse))
            rows.append(dict(batch=LONG[b], specification=n, fitting="cross_fitted", mean=c["mean"], mcse=c["mcse"]))
    out["Figure_3AB.csv"] = pd.DataFrame(rows)

    rows = []
    for b in BATCHES:
        for r in ("0", "1", "2", "4", "16", "64", "firth"):
            a = "firth" if r == "firth" else f"ridge{r}"
            x = E.loc[(b, f"insample_{a}")]
            c = E.loc[(b, a)]
            rows.append(dict(batch=SHORT[b], penalty="Jeffreys" if r == "firth" else r, insample_bias=x["mean"],
                             insample_mape=x["mape"], crossfit_bias=c["mean"], crossfit_mape=c["mape"]))
    out["Figure_3CD.csv"] = pd.DataFrame(rows)

    keep = ["reference", "measurement_noise", "additive_noise", "quadratic_misspec", "strong_selection", "heavy_censoring", "small_n"]
    out["Figure_4A.csv"] = sim[sim.scenario.isin(keep) & sim.arm.isin(SIM_ARMS.values())].reset_index(drop=True)
    out["Figure_4BC.csv"] = read(res / "simulation_supplement/sim_corner_diagnostics_summary.csv")
    out["Figure_5A.csv"] = figure_5a(res)
    t = targets.set_index("batch")
    out["Figure_5B.csv"] = pd.DataFrame([dict(
        batch=SHORT[b], net_rmst=t.loc[b, "net_rmst"], rmtl1_minus_net=t.loc[b, "H_minus_RMTL1_minus_net"],
        oper_minus_net=t.loc[b, "operating_minus_net"],
        **{n: P.loc[(b, a), "minus_naive"] * t.loc[b, "net_rmst"] / 100 for n, a in
           (("crossfit_jeffreys_minus_naive", "firth"), ("crossfit_rho0_minus_naive", "ridge0"), ("insample_rho0_minus_naive", "insample_ridge0"))})
        for b in BATCHES])
    return out


def build(res: Path) -> dict[str, pd.DataFrame]:
    est, pair = estimator_tables(matr_errors(res))
    targets, sim = restricted_time_estimands(res), simulation_comparison(res)
    d_sim, d_draw, d_cor = diagnostics_vs_error(res)
    out = {
        "results/matr_estimators/estimator_summary.csv": est,
        "results/matr_estimators/paired_differences.csv": pair,
        "results/matr_primary/restricted_time_estimands.csv": targets,
        "results/matr_fold_rescaling/scores_and_positivity.csv": fold_rescaling(res),
        "results/matr_bootstrap/cell_composition.csv": cell_composition(res),
        "results/first_passage/summary.csv": first_passage(res),
        "results/xjtu_scaled_policy/summary.csv": xjtu_scaled(res),
        "results/simulation/comparison_summary.csv": sim,
        "results/simulation_expanded/support_compact.csv": support_compact(res),
        "results/simulation_expanded/diagnostics_vs_error_simulation.csv": d_sim,
        "results/simulation_expanded/diagnostics_vs_error_drawlevel_spearman.csv": d_draw,
        "results/simulation_expanded/diagnostics_vs_error_correlations.csv": d_cor,
        "results/simulation_expanded/diagnostics_vs_error_matr.csv": diagnostics_matr(res),
    }
    if (res / "first_passage" / f"{FP[0]}.csv").exists():
        out["results/first_passage/replicates.csv"] = first_passage_replicates(res)
    out.update({f"figure_source_data/{k}": v for k, v in figures(res, est, pair, targets, sim).items()})
    return out


def same(new: pd.DataFrame, path: Path) -> bool:
    if not path.exists():
        return False
    old = read(path)
    if list(old.columns) != list(new.columns) or len(old) != len(new):
        return False
    for c in new:
        if pd.api.types.is_numeric_dtype(new[c]):
            if not np.allclose(new[c].astype(float), pd.to_numeric(old[c]), rtol=1e-9, atol=1e-9, equal_nan=True):
                return False
        elif list(new[c].astype(str)) != list(old[c].astype(str)):
            return False
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--check", action="store_true", help="compare with the stored tables instead of writing them")
    a = ap.parse_args()
    bad = 0
    for name, df in build(a.root / "results").items():
        path = a.root / name
        if a.check:
            ok = same(df, path)
            bad += not ok
            print("OK  " if ok else "DIFF", name)
        elif same(df, path):
            print("unchanged", name)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(path, index=False, lineterminator="\n")
            print("wrote", name)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
