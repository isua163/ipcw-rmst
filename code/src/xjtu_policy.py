"""Replacement policy imposed on the XJTU-SY trajectories."""
from __future__ import annotations

import numpy as np

from .arms.base import Dataset
from .data_xjtu import calibrate_lambda0, static_baseline_summary


def overlay(trajs, beta, sigma, c, tau, rng):
    """Simulate replacement times on the observed signal ``h * exp(sigma * xi)``.

    The noise is drawn before the uniforms, and the baseline hazard is calibrated to the
    expected replacement fraction ``c`` for these noisy signals. Replacement is possible at
    records 1, ..., n - 1. Returns the observed data and the baseline hazard.
    """
    noises = [rng.standard_normal(len(h)) for h in trajs]
    uniforms = [rng.random(len(h)) for h in trajs]
    observed = [np.asarray(h, float) * np.exp(sigma * z) for h, z in zip(trajs, noises)]
    lam0 = calibrate_lambda0(observed, beta, tau, c)
    times, events, histories, baseline = [], [], [], []
    for h, u in zip(observed, uniforms):
        n = len(h)
        hazard = lam0 * np.exp(np.clip(beta * (h - tau), -700, 700))
        p = -np.expm1(-np.minimum(hazard, 745.0))
        fired = np.flatnonzero(u[: max(n - 1, 0)] < p[: max(n - 1, 0)])
        L = int(fired[0] + 1) if len(fired) else n
        times.append(L)
        events.append(0 if len(fired) else 1)
        histories.append(h[:L])
        baseline.append(static_baseline_summary(h[:L], 1))
    ds = Dataset(np.arange(len(trajs)), np.asarray(times, float), np.asarray(events, int),
                 np.asarray(baseline, float), histories)
    return ds, lam0
