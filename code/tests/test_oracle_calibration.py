"""Unit-level calibration check of the imposed replacement policy.

For fixed synthetic health paths, the empirical frequency over policy draws of
``Ttil_i >= u`` must equal the exact censoring survival ``G_i(u-)`` that the
package supplies to the known-probability estimators, at every checked time
``u <= T_i``.  This checks the simulator and the time indexing of ``G``
directly, unit by unit, instead of through the mean of the Horvitz--Thompson
estimator, whose Monte Carlo mean is unreliable when weights are heavy-tailed.
"""
from __future__ import annotations

import numpy as np

from src.matr_ipcw import (
    calibrate_lambda0, exact_crude_rmst, overlay_from_uniforms,
)


def _paths(n_units: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_units):
        T = int(rng.integers(300, 900))
        t = np.arange(1, T + 1) / T
        out.append(0.4 * rng.standard_normal() + 0.6 * t + 1.4 * t ** 3)
    return out


def exact_g_before(path: np.ndarray, beta: float, tau: float, lambda0: float,
                   u: int, policy_start: int) -> float:
    """Independent formula: G(u-) = prod over eligible records with time < u."""
    z = np.asarray(path, float)
    T = len(z)
    # record index j has time j + 1; eligible indices start .. T - 2
    last = min(u - 2, T - 2)
    if last < policy_start:
        return 1.0
    eta = beta * (z[policy_start:last + 1] - tau)
    return float(np.exp(-lambda0 * np.exp(eta).sum()))


def calibration_zscores(n_units: int = 30, n_draws: int = 3000, seed: int = 7,
                        beta: float = 1.0, policy_start: int = 50):
    paths = _paths(n_units, seed)
    tau = float(np.quantile(np.concatenate([p[policy_start:-1] for p in paths]), 0.7))
    lam0 = calibrate_lambda0(paths, beta, tau, 0.40, policy_start=policy_start)
    rng = np.random.default_rng(seed + 1)
    T = np.array([len(p) for p in paths])
    checks = [np.unique(np.round(np.linspace(policy_start + 2, Ti, 6)).astype(int)) for Ti in T]
    counts = [np.zeros(len(c)) for c in checks]
    oracle_ok = True
    ht = []
    H = float(np.median(T))
    for _ in range(n_draws):
        uniforms = [rng.random(len(p)) for p in paths]
        times, events, _, before = overlay_from_uniforms(
            paths, beta, tau, lam0, uniforms, policy_start=policy_start)
        for i in range(n_units):
            counts[i] += times[i] >= checks[i]
        # the returned oracle cumulative hazard must match the independent formula
        i0 = int(rng.integers(n_units))
        L = int(times[i0])
        for u in (L, max(1, L // 2)):
            g_pkg = float(np.exp(-before[i0][u]))
            g_ind = exact_g_before(paths[i0], beta, tau, lam0, u, policy_start)
            oracle_ok &= abs(g_pkg - g_ind) < 1e-12
        # HT with exact G
        loss = 0.0
        for i in range(n_units):
            if events[i] == 1 and times[i] < H:
                loss += (H - times[i]) * np.exp(before[i][int(times[i])])
        ht.append(H - loss / n_units)
    z = []
    for i in range(n_units):
        for u, c in zip(checks[i], counts[i]):
            g = exact_g_before(paths[i], beta, tau, lam0, int(u), policy_start)
            if 0.0 < g < 1.0:
                z.append((c / n_draws - g) / np.sqrt(g * (1 - g) / n_draws))
    truth = float(np.mean(np.minimum(T, H)))
    ht = np.asarray(ht)
    _, g_term = exact_crude_rmst(paths, beta, tau, lam0, H, policy_start=policy_start)
    return np.asarray(z), oracle_ok, (ht.mean() - truth) / (ht.std(ddof=1) / np.sqrt(len(ht))), g_term


def test_policy_survival_is_calibrated_unit_by_unit():
    z, oracle_ok, ht_z, _ = calibration_zscores(n_units=20, n_draws=1500)
    assert oracle_ok
    assert len(z) > 60
    # standardised residuals of a correct simulator are approximately N(0, 1)
    assert abs(float(np.mean(z))) < 0.4
    assert 0.7 < float(np.std(z)) < 1.3
    assert float(np.max(np.abs(z))) < 4.5
    assert abs(ht_z) < 4.0


if __name__ == "__main__":
    import time
    t0 = time.time()
    z, ok, htz, g = calibration_zscores(n_units=30, n_draws=10000)
    print(f"checks={len(z)} mean_z={z.mean():.3f} sd_z={z.std():.3f} "
          f"max|z|={np.abs(z).max():.2f} oracle_formula_match={ok} HT_z={htz:.2f} "
          f"min G(T-)={g.min():.3f} time={time.time()-t0:.0f}s")
