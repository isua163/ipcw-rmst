"""Inverse-probability-of-censoring weighted product-limit estimators.

The static arm fits an exponential proportional-hazards censoring model from a
baseline covariate.  The time-varying arm fits a discrete-time complementary-
log-log censoring model to observed person-period health records.

Time convention used throughout
--------------------------------
Recorded times are positive integers.  At a tied time ``u`` an observed failure
is processed before censoring at ``u``.  Consequently the IPC weight entering
the failure risk set is ``1 / K_i(u-)``.  For a unit that fails at record ``L``,
the terminal failure record is not treated as a non-censoring person-period
observation.  For a unit censored at ``L``, the record that triggers censoring is
included with censoring outcome one.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .base import Arm, Dataset
from .._survival import fit_exp_ph, rmrl_from_survival
from ..weights import (
    effective_logweights, ess_from_relative_weights, relative_weights,
    safe_exp_quantiles, safe_exp_scalar, validate_weight_cap,
)


class IPCWCorrectionArm(Arm):
    """Static fitted IPCW using one observed baseline covariate."""

    def __init__(self, transform="log", weight_cap=None,
                 diagnostic_log_threshold=30.0):
        self.transform = transform
        self.weight_cap = validate_weight_cap(weight_cap)
        self.diagnostic_log_threshold = float(diagnostic_log_threshold)
        self.name = f"ipcw_{transform}"

    def _hx(self, x):
        if self.transform == "log":
            return np.log(np.maximum(x, 1e-8))
        if self.transform == "linear":
            return x
        return np.zeros_like(x)

    def _logweights_at_time(self, u):
        u = float(u)
        idx = np.flatnonzero(self.Ttil_ >= u)
        if len(idx) == 0:
            return idx, np.array([], float)
        return idx, self.lam_[idx] * u

    def _weights_at_time(self, u):
        """Return stabilized weights proportional to the mathematical IPC weights."""
        idx, logw = self._logweights_at_time(u)
        return idx, relative_weights(logw, self.weight_cap)

    def _weighted_km(self, Ttil, event, lam):
        """Tie-safe weighted product limit with stable risk-set normalization."""
        fails = np.unique(Ttil[event == 1])
        if fails.size == 0:
            return np.array([float(np.max(Ttil))]), np.array([1.0])
        survival = 1.0
        grid, values = [], []
        for u in fails:
            idx = np.flatnonzero(Ttil >= u)
            logw = lam[idx] * float(u)
            w = relative_weights(logw, self.weight_cap)
            denom = float(w.sum())
            if denom <= 0.0:
                continue
            dead = (Ttil[idx] == u) & (event[idx] == 1)
            numer = float(w[dead].sum())
            survival *= max(0.0, 1.0 - numer / denom)
            grid.append(float(u))
            values.append(float(survival))
        return np.asarray(grid), np.asarray(values)

    def diagnostics_at_times(self, times):
        out = []
        for u in sorted({float(t) for t in times}):
            idx, raw_logw = self._logweights_at_time(u)
            if len(raw_logw) == 0:
                out.append({"time": u, "n_at_risk": 0, "ess": 0.0,
                            "ess_over_n_at_risk": np.nan, "weight_median": np.nan,
                            "weight_p95": np.nan, "weight_p99": np.nan,
                            "max_weight": np.nan, "max_log_weight": np.nan,
                            "n_logweight_above_threshold": 0,
                            "fraction_logweight_above_threshold": np.nan,
                            "n_exp_clipped": 0})
                continue
            effective = effective_logweights(raw_logw, self.weight_cap)
            rel = relative_weights(raw_logw, self.weight_cap)
            ess = ess_from_relative_weights(rel)
            q = safe_exp_quantiles(effective, [0.50, 0.95, 0.99])
            above = raw_logw > self.diagnostic_log_threshold
            out.append({
                "time": u, "n_at_risk": int(len(idx)), "ess": ess,
                "ess_over_n_at_risk": ess / len(idx),
                "weight_median": q[0], "weight_p95": q[1], "weight_p99": q[2],
                "max_weight": safe_exp_scalar(float(np.max(effective))),
                "max_log_weight": float(np.max(effective)),
                "n_logweight_above_threshold": int(above.sum()),
                "fraction_logweight_above_threshold": float(np.mean(above)),
                "diagnostic_log_threshold": self.diagnostic_log_threshold,
                "n_exp_clipped": 0, "fraction_exp_clipped": 0.0,
            })
        return out

    def fit(self, ds: Dataset) -> "IPCWCorrectionArm":
        is_cens = 1.0 - ds.event
        fit = fit_exp_ph(ds.Ttil, is_cens, self._hx(ds.x_obs), return_fit=True)
        if not fit.success:
            raise RuntimeError(
                "static exponential censoring model failed to converge: "
                f"status={fit.status}, message={fit.message}, objective={fit.objective}"
            )
        a, g = fit.intercept, fit.slope
        lam = np.exp(np.clip(a + g * self._hx(ds.x_obs), -30, 30))
        self.Ttil_ = np.asarray(ds.Ttil, float)
        self.lam_ = np.asarray(lam, float)
        self.grid_, self.surv_ = self._weighted_km(ds.Ttil, ds.event, lam)
        tmid = float(np.median(ds.Ttil))
        med = self.diagnostics_at_times([tmid])[0]
        if med["n_at_risk"] == 0:
            raise RuntimeError("no units at risk at the median diagnostic time")
        self.weight_time_ = tmid
        self.n_at_risk_ = int(med["n_at_risk"])
        self.ess_ = float(med["ess"])
        self.ess_over_n_at_risk_ = float(med["ess_over_n_at_risk"])
        self.ess_over_n_ = self.ess_over_n_at_risk_
        self.weight_median_ = float(med["weight_median"])
        self.weight_p95_ = float(med["weight_p95"])
        self.weight_p99_ = float(med["weight_p99"])
        self.max_weight_ = float(med["max_weight"])
        self.max_log_weight_ = float(med["max_log_weight"])
        self.weight_cap_rule_ = (
            "none" if self.weight_cap is None else f"absolute cap at {self.weight_cap:g}"
        )
        self.numerical_exp_clip_ = None
        self.diagnostic_log_threshold_ = self.diagnostic_log_threshold
        self.coef_ = (a, g)
        self.fit_success_ = fit.success
        self.fit_status_ = fit.status
        self.fit_message_ = fit.message
        self.fit_method_ = fit.method
        self.fit_n_iter_ = fit.n_iter
        self.fit_objective_ = fit.objective
        return self

    def predict_rmrl(self, ds: Dataset, t_L: float, H: float) -> np.ndarray:
        return np.full(len(ds.unit_id), rmrl_from_survival(self.grid_, self.surv_, t_L, H))


@dataclass(frozen=True)
class CloglogFit:
    intercept: float
    slope: float
    success: bool
    status: int
    message: str
    method: str
    n_iter: int
    objective: float


def _cloglog_nll(beta, X, y):
    eta = np.clip(X @ beta, -25.0, 25.0)
    mu = np.exp(eta)
    # For y=0: -log(1-p)=mu. For y=1: -log(p) with p=1-exp(-mu).
    log_p = np.log(np.clip(-np.expm1(-mu), 1e-300, 1.0))
    return float(np.sum((1.0 - y) * mu - y * log_p))


def _fit_cloglog(x, y):
    """Fit ``p=1-exp{-exp(a+g*x)}`` and return coefficients plus status.

    BFGS is attempted first and Nelder--Mead is used as a deterministic fallback.
    A failed fit is not silently accepted.
    """
    from scipy.optimize import minimize

    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y) or len(x) == 0:
        raise ValueError("x and y must be non-empty one-dimensional arrays of equal length")
    if not np.all(np.isin(y, [0.0, 1.0])):
        raise ValueError("y must contain only 0/1 values")

    # Boundary cases are valid censoring fits and should not be sent to an optimiser.
    if float(y.sum()) == 0.0:
        return CloglogFit(-25.0, 0.0, True, 0, "no censoring events", "boundary", 0, 0.0)
    if float(y.sum()) == float(len(y)):
        return CloglogFit(10.0, 0.0, True, 0, "all records censored", "boundary", 0, 0.0)

    X = np.column_stack([np.ones_like(x), x])
    p0 = np.clip(y.mean(), 1e-5, 1 - 1e-5)
    a0 = np.log(-np.log1p(-p0))
    start = np.array([a0, 0.0])

    candidates = []
    for method, options in (
        ("BFGS", {"gtol": 1e-7, "maxiter": 1200}),
        ("Nelder-Mead", {"xatol": 1e-7, "fatol": 1e-9, "maxiter": 4000}),
    ):
        res = minimize(_cloglog_nll, start, args=(X, y), method=method, options=options)
        candidates.append((res, method))
        if bool(res.success) and np.all(np.isfinite(res.x)) and np.isfinite(res.fun):
            return CloglogFit(
                float(res.x[0]), float(res.x[1]), True, int(res.status), str(res.message),
                method, int(getattr(res, "nit", -1)), float(res.fun)
            )
        if np.all(np.isfinite(res.x)):
            start = np.asarray(res.x, float)

    best, method = min(candidates, key=lambda z: np.inf if not np.isfinite(z[0].fun) else z[0].fun)
    raise RuntimeError(
        "cloglog censoring model failed to converge: "
        f"method={method}, status={best.status}, message={best.message}, objective={best.fun}"
    )


def _person_period(hi_obs_list, event):
    """Build censoring person-period data under event-before-censoring timing.

    A censored unit observed for ``L`` records contributes ``L`` rows and the last
    outcome equals one.  A failing unit contributes only the first ``L-1`` rows;
    the terminal failure record is excluded from the censoring likelihood.
    """
    xs, ys = [], []
    for hi, e in zip(hi_obs_list, event):
        hi = np.asarray(hi, float)
        L = len(hi)
        if int(e) == 0:
            if L == 0:
                continue
            xs.append(hi)
            yy = np.zeros(L, float)
            yy[-1] = 1.0
            ys.append(yy)
        else:
            if L <= 1:
                continue
            xs.append(hi[:-1])
            ys.append(np.zeros(L - 1, float))
    if not xs:
        raise ValueError("no censoring risk intervals available")
    return np.concatenate(xs), np.concatenate(ys)


def _cumhaz_before_times(hi, a, g):
    """Return cumulative censoring hazard before integer times 0..L.

    The returned array has length ``L+1`` and element ``u`` equals the sum of
    record hazards strictly before time ``u``.  Thus element 1 is zero and
    element ``L`` excludes the terminal record, matching ``K(L-)``.
    """
    hi = np.asarray(hi, float)
    L = len(hi)
    mu = np.exp(np.clip(a + g * hi, -25.0, 25.0))
    out = np.zeros(L + 1, float)
    if L > 1:
        out[2:] = np.cumsum(mu[:-1])
    return out


class TimeVaryingIPCWArm(Arm):
    """Fitted time-varying IPCW using observed health trajectories."""

    def __init__(self, weight_cap=None, diagnostic_log_threshold=30.0):
        self.weight_cap = validate_weight_cap(weight_cap)
        self.diagnostic_log_threshold = float(diagnostic_log_threshold)
        self.name = "ipcw_tv"

    def _logweights_at_time(self, u):
        u = int(round(float(u)))
        idx = np.flatnonzero(self.Ttil_ >= u)
        if len(idx) == 0:
            return idx, np.array([], float)
        logw = np.array([
            self.cumhaz_before_[i][min(max(u, 0), len(self.cumhaz_before_[i]) - 1)]
            for i in idx
        ], float)
        return idx, logw

    def _weights_at_time(self, u):
        idx, logw = self._logweights_at_time(u)
        return idx, relative_weights(logw, self.weight_cap)

    def _diagnostics_at(self, times):
        out = []
        for u in sorted({int(max(1, round(float(t)))) for t in times}):
            idx, raw_logw = self._logweights_at_time(u)
            if len(raw_logw) == 0:
                out.append({"time": u, "n_at_risk": 0, "ess": 0.0,
                            "ess_over_n_at_risk": np.nan, "weight_median": np.nan,
                            "weight_p95": np.nan, "weight_p99": np.nan,
                            "max_weight": np.nan, "max_log_weight": np.nan,
                            "n_logweight_above_threshold": 0,
                            "fraction_logweight_above_threshold": np.nan,
                            "n_exp_clipped": 0})
                continue
            effective = effective_logweights(raw_logw, self.weight_cap)
            rel = relative_weights(raw_logw, self.weight_cap)
            ess = ess_from_relative_weights(rel)
            q = safe_exp_quantiles(effective, [0.50, 0.95, 0.99])
            above = raw_logw > self.diagnostic_log_threshold
            out.append({
                "time": u, "n_at_risk": int(len(idx)), "ess": ess,
                "ess_over_n_at_risk": ess / len(idx),
                "weight_median": q[0], "weight_p95": q[1], "weight_p99": q[2],
                "max_weight": safe_exp_scalar(float(np.max(effective))),
                "max_log_weight": float(np.max(effective)),
                "n_logweight_above_threshold": int(above.sum()),
                "fraction_logweight_above_threshold": float(np.mean(above)),
                "diagnostic_log_threshold": self.diagnostic_log_threshold,
                "n_exp_clipped": 0, "fraction_exp_clipped": 0.0,
            })
        return out

    def fit(self, ds: Dataset) -> "TimeVaryingIPCWArm":
        if ds.hi_obs is None:
            raise ValueError("TimeVaryingIPCWArm requires ds.hi_obs")
        x, y = _person_period(ds.hi_obs, ds.event)
        fit = _fit_cloglog(x, y)
        a, g = fit.intercept, fit.slope
        self.coef_ = (a, g)
        self.fit_success_ = fit.success
        self.fit_status_ = fit.status
        self.fit_message_ = fit.message
        self.fit_method_ = fit.method
        self.fit_n_iter_ = fit.n_iter
        self.fit_objective_ = fit.objective
        self.n_person_period_rows_ = int(len(x))
        self.n_censoring_events_ = int(y.sum())
        self.cumhaz_before_ = [_cumhaz_before_times(hi, a, g) for hi in ds.hi_obs]
        self.Ttil_ = np.asarray(ds.Ttil, float)
        self.event_ = np.asarray(ds.event, int)
        self.grid_, self.surv_ = self._weighted_km()
        q = np.percentile(self.Ttil_, [25, 50, 75, 90, 100])
        self.weight_diagnostics_ = self._diagnostics_at(q)
        med = min(self.weight_diagnostics_, key=lambda r: abs(r["time"] - np.median(self.Ttil_)))
        self.weight_time_ = float(med["time"])
        self.n_at_risk_ = int(med["n_at_risk"])
        self.ess_ = float(med["ess"])
        self.ess_over_n_at_risk_ = float(med["ess_over_n_at_risk"])
        self.ess_over_n_ = self.ess_over_n_at_risk_
        self.weight_median_ = float(med["weight_median"])
        self.weight_p95_ = float(med["weight_p95"])
        self.weight_p99_ = float(med["weight_p99"])
        self.max_weight_ = float(med["max_weight"])
        self.max_log_weight_ = float(med["max_log_weight"])
        self.weight_cap_rule_ = (
            "none" if self.weight_cap is None else f"absolute cap at {self.weight_cap:g}"
        )
        self.numerical_exp_clip_ = None
        self.diagnostic_log_threshold_ = self.diagnostic_log_threshold
        return self

    def _weighted_km(self):
        fails = np.unique(self.Ttil_[self.event_ == 1])
        if fails.size == 0:
            return np.array([float(np.max(self.Ttil_))]), np.array([1.0])
        survival = 1.0
        times, values = [], []
        for u in fails:
            idx, w = self._weights_at_time(u)
            Yw = float(w.sum())
            if Yw <= 0:
                continue
            dead_mask = (self.Ttil_[idx] == u) & (self.event_[idx] == 1)
            dNw = float(w[dead_mask].sum())
            survival *= max(0.0, 1.0 - dNw / Yw)
            times.append(float(u))
            values.append(float(survival))
        return np.asarray(times, float), np.asarray(values, float)

    def diagnostics_at_times(self, times):
        """Public weight/risk-set diagnostics at requested integer times."""
        return self._diagnostics_at(times)

    def predict_rmrl(self, ds: Dataset, t_L: float, H: float) -> np.ndarray:
        return np.full(len(ds.unit_id), rmrl_from_survival(self.grid_, self.surv_, t_L, H))

