"""Consistency of the archived results."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import matr_bootstrap_summarize as boot
import matr_nested_ridge
from src import matr_ipcw

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
BATCHES = {"MATR-05-12", "MATR-06-30", "MATR-04-12"}


def test_cohort_validation_passed():
    report = json.loads((ROOT / "validation" / "matr_cohort_validation.json").read_text(encoding="utf-8"))
    assert report["status"] == "PASS"


def test_ridge_grid():
    d = RES / "matr_ridge_grid"
    ridge = pd.read_csv(d / "primary_positive_selection_ridge_summary.csv")
    fits = pd.read_csv(d / "primary_positive_selection_fit_summary.csv")
    omission = pd.read_csv(d / "policy_driver_ridge_summary.csv")
    assert set(ridge.ridge_slope) == {4.0, 16.0, 64.0} and set(ridge.batch) == BATCHES
    assert len(ridge) == len(fits) == len(omission) == 9
    assert (ridge.crossfit_minus_naive_pp < 0).all()
    assert (fits.fit_failure_fraction == 0).all()
    assert (omission.omitted_driver_extra_pp > 0).all()


def test_bootstrap_summary_is_reproduced_by_the_compact_file():
    raw = boot.from_compact(pd.read_csv(RES / "matr_bootstrap" / "replicate_estimates.csv.gz"))
    point = pd.read_csv(RES / "matr_primary" / "estimator_summary.csv", encoding="utf-8-sig")
    key = ["batch_label", "statistic"]
    new = boot.summarize(raw, point).sort_values(key).reset_index(drop=True)
    old = pd.read_csv(RES / "matr_bootstrap" / "redesign_summary.csv").sort_values(key).reset_index(drop=True)
    assert new[key].equals(old[key])
    cols = ["outer_mean", "raw_outer_sd", "residual_inner_mc_variance_of_mean", "descriptive_percentile_lo", "descriptive_percentile_hi"]
    np.testing.assert_allclose(new[cols], old[cols], rtol=1e-9)


def test_nested_ridge_predicts_every_unit():
    observed = [np.linspace(-1.0, 1.0, 5 + i % 3) + 0.05 * i for i in range(15)]
    events = np.asarray([0 if i % 3 == 0 else 1 for i in range(15)])
    predictions, selections, inner, metrics = matr_nested_ridge._nested_outer_predictions(
        matr_ipcw, observed, events, np.arange(15) % 5, [4.0, 16.0, 64.0], 0)
    assert len(predictions) == len(inner) == 15 and len(selections) == 5 and metrics["n_rows"] > 0
    assert all(np.all(np.isfinite(x)) for x in predictions)
