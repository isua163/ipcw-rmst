"""XJTU-SY readers and the imposed replacement policy, on fabricated data."""
import numpy as np
import pytest

from src._survival import km, rmrl_from_survival
from src.data_xjtu import (
    _detect_format, _expected_cens_fraction, calibrate_lambda0, health_threshold, infer_xjtu_conditions,
    load_all_hi, rms, static_baseline_summary,
)
from src.xjtu_policy import overlay


def test_rms():
    assert abs(rms(np.full(1000, 2.0)) - 2.0) < 1e-12


def test_csv_reader(tmp_path):
    bearing = tmp_path / "35Hz12kN" / "Bearing1_1"
    bearing.mkdir(parents=True)
    rng = np.random.default_rng(1)
    for i in range(1, 13):
        with (bearing / f"{i}.csv").open("w") as f:
            if i % 2 == 0:
                f.write("Horizontal_vibration_signals,Vertical_vibration_signals\n")
            np.savetxt(f, (0.5 + 0.1 * i) * rng.standard_normal((256, 2)), delimiter=",")
    assert _detect_format(tmp_path) == "csv"
    trajs, names = load_all_hi(str(tmp_path))
    assert len(names) == 1 and len(trajs[0]) == 12       # records are sorted numerically
    assert trajs[0][-1] > trajs[0][0]


def test_mat_reader(tmp_path):
    from scipy.io import savemat
    folder = tmp_path / "originaldata"
    folder.mkdir()
    rng = np.random.default_rng(3)
    for bearing, n in {1: 15, 2: 25, 10: 20}.items():
        savemat(folder / f"bearing{bearing}.mat", {"rawnet": (0.5 + 0.08 * np.arange(n)) * rng.standard_normal((512, 2, n))})
    assert _detect_format(tmp_path) == "mat"
    trajs, _ = load_all_hi(str(tmp_path))
    assert [len(t) for t in trajs] == [15, 25, 20]


def test_operating_conditions():
    labels = infer_xjtu_conditions([f"originaldata/bearing{i}.mat" for i in range(1, 16)])
    assert list(labels) == ["35Hz_12kN"] * 5 + ["37.5Hz_11kN"] * 5 + ["40Hz_10kN"] * 5


def test_threshold_weights_units_equally():
    hi = [np.zeros(100), np.array([10.0, 11.0])]
    assert health_threshold(hi, 70, "record") == 0.0
    assert health_threshold(hi, 70, "unit") >= 10.0


def test_terminal_record_does_not_affect_calibration():
    base = [np.array([0.0, 0.2, 0.4, 10.0]), np.array([0.0, 0.1, 0.3, 12.0])]
    changed = [np.append(x[:-1], 1000.0) for x in base]
    a, b = (calibrate_lambda0(x, beta=2.0, tau=0.25, c_target=0.4) for x in (base, changed))
    assert np.isclose(a, b, rtol=1e-12, atol=0.0)
    assert abs(_expected_cens_fraction(base, 2.0, 0.25, a) - 0.4) < 1e-10


def test_realized_replacement_matches_target():
    hi = [np.linspace(0.0, 1.0 + 0.1 * i, 25 + i) for i in range(8)]
    rng = np.random.default_rng(20260714)
    realized = [np.mean(overlay(hi, 2.0, 0.0, 0.4, 0.5, rng)[0].event == 0) for _ in range(4000)]
    assert abs(float(np.mean(realized)) - 0.4) < 0.015


def test_baseline_covariate_uses_first_record_only():
    assert static_baseline_summary(np.array([2.0, 10.0, 20.0])) == 2.0
    with pytest.raises(ValueError):
        static_baseline_summary(np.array([1.0]), n_records=2)


def test_naive_estimate_is_biased_upward_when_replacement_follows_degradation():
    rng = np.random.default_rng(2)
    hi = []
    for _ in range(400):
        z = rng.gamma(2.0, 0.5)
        life = max(20, int(120 / z))
        hi.append(0.3 + 0.4 * z + 0.5 * (np.arange(life) / life) ** 2 * z)
    H = float(np.percentile([len(h) for h in hi], 90))
    ds, _ = overlay(hi, 2.0, 0.0, 0.4, float(np.percentile(np.concatenate(hi), 70)), rng)
    grid, surv, _ = km(ds.Ttil, ds.event)
    truth = np.mean(np.minimum([len(h) for h in hi], H))
    assert 100 * (rmrl_from_survival(grid, surv, 0.0, H) / truth - 1) > 2.0
