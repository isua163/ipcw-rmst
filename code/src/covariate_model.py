"""Cloglog censoring model with one or more covariates (covariate-omission analyses)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class BinaryFit:
    coef: np.ndarray
    success: bool
    objective: float
    grad_norm: float
    n_iter: int
    message: str
    link: str


def _binary_terms(coef: np.ndarray, X: np.ndarray, y: np.ndarray, link: str,
                  ridge: float, penalty_mask: np.ndarray) -> tuple[float, np.ndarray]:
    eta = X @ coef
    if link == "logit":
        p = 1.0 / (1.0 + np.exp(-np.clip(eta, -35.0, 35.0)))
        nll = -float(np.sum(y * np.log(np.clip(p, 1e-12, 1.0)) +
                            (1.0-y) * np.log(np.clip(1.0-p, 1e-12, 1.0))))
        grad = X.T @ (p-y)
    elif link == "cloglog":
        e = np.exp(np.clip(eta, -30.0, 20.0))
        p = -np.expm1(-e)
        is1 = y > 0.5
        nll = float(np.sum(e[~is1]))
        if np.any(is1):
            nll -= float(np.log(np.clip(p[is1], 1e-12, 1.0)).sum())
        d = e.copy()
        if np.any(is1):
            ee = e[is1]
            denom = np.expm1(np.clip(ee, None, 50.0))
            d[is1] = -ee / np.maximum(denom, 1e-12)
        grad = X.T @ d
    else:
        raise ValueError(link)
    if ridge > 0.0:
        nll += 0.5 * ridge * float(np.sum((coef * penalty_mask) ** 2))
        grad = grad + ridge * coef * penalty_mask
    return nll, np.asarray(grad, float)


def fit_binary(X: np.ndarray, y: np.ndarray, *, link: str = "cloglog",
               ridge: float = 1.0, penalty_mask: np.ndarray | None = None) -> BinaryFit:
    X = np.asarray(X, float)
    y = np.asarray(y, float).ravel()
    if X.ndim != 2 or len(X) != len(y) or len(y) == 0:
        raise ValueError("invalid X/y")
    if not np.all(np.isin(y, [0.0, 1.0])):
        raise ValueError("binary y required")
    pm = np.ones(X.shape[1], float) if penalty_mask is None else np.asarray(penalty_mask, float)
    if len(pm) != X.shape[1]:
        raise ValueError("penalty mask mismatch")
    # Intercept is conventionally unpenalized.
    start = np.zeros(X.shape[1], float)
    rate = float(np.clip(y.mean(), 1e-6, 1-1e-6))
    start[0] = np.log(rate/(1-rate)) if link == "logit" else np.log(-np.log1p(-rate))

    def fun(b):
        return _binary_terms(np.asarray(b, float), X, y, link, ridge, pm)[0]

    def jac(b):
        return _binary_terms(np.asarray(b, float), X, y, link, ridge, pm)[1]

    def run_lbfgsb(x0: np.ndarray, *, maxiter: int, ftol: float,
                    gtol: float, maxls: int):
        return minimize(
            fun, np.asarray(x0, float), jac=jac, method="L-BFGS-B",
            options={"maxiter": maxiter, "ftol": ftol, "gtol": gtol,
                     "maxls": maxls},
        )

    # L-BFGS-B can stop on the relative objective reduction with a gradient norm
    # slightly above 1e-4. A second pass with tighter settings is then tried, and a
    # successful fit with gradient norm <= 5e-4 is accepted.
    res = run_lbfgsb(start, maxiter=1000, ftol=1e-12, gtol=1e-7, maxls=20)

    def evaluate(result):
        cc = np.asarray(result.x, float)
        oo, gg = _binary_terms(cc, X, y, link, ridge, pm)
        nn = float(np.linalg.norm(gg, ord=np.inf))
        return cc, float(oo), nn

    coef, obj, gnorm = evaluate(res)
    finite = bool(np.all(np.isfinite(coef)) and np.isfinite(obj) and np.isfinite(gnorm))
    strict_ok = bool(finite and gnorm <= 1e-4)
    near_ok = bool(finite and bool(getattr(res, "success", False)) and gnorm <= 5e-4)

    if not (strict_ok or near_ok) and finite:
        retry = run_lbfgsb(coef, maxiter=4000, ftol=1e-14, gtol=1e-8, maxls=50)
        coef2, obj2, gnorm2 = evaluate(retry)
        # Prefer the retry when it improves stationarity, or ties on gradient
        # while improving the penalized objective.
        if (gnorm2 < gnorm) or (np.isclose(gnorm2, gnorm) and obj2 <= obj):
            res, coef, obj, gnorm = retry, coef2, obj2, gnorm2
        finite = bool(np.all(np.isfinite(coef)) and np.isfinite(obj) and np.isfinite(gnorm))
        strict_ok = bool(finite and gnorm <= 1e-4)
        near_ok = bool(finite and bool(getattr(res, "success", False)) and gnorm <= 5e-4)

    ok = bool(strict_ok or near_ok)
    message = str(getattr(res, "message", ""))
    if ok and not strict_ok:
        message += "; accepted_near_stationary_raw_grad<=5e-4"
    return BinaryFit(coef=coef, success=ok, objective=float(obj), grad_norm=gnorm,
                     n_iter=int(getattr(res, "nit", 0)),
                     message=message, link=link)


def predict_binary(fit: BinaryFit, X: np.ndarray) -> np.ndarray:
    eta = np.asarray(X, float) @ fit.coef
    if fit.link == "logit":
        return 1.0 / (1.0 + np.exp(-np.clip(eta, -35.0, 35.0)))
    e = np.exp(np.clip(eta, -30.0, 20.0))
    return -np.expm1(-e)


def censor_features(path: np.ndarray, record_index: int) -> np.ndarray:
    arr = np.asarray(path, float)
    idx = max(0, min(record_index, len(arr)-1))
    return np.concatenate([[1.0], arr[idx]])


def censor_cumhaz_before(path: np.ndarray, fit: BinaryFit, policy_start: int) -> np.ndarray:
    p=np.asarray(path,float)
    L=len(p)
    out=np.zeros(L+1,float)
    if L<=policy_start+1:
        return out
    X=np.vstack([censor_features(p,j) for j in range(policy_start,L-1)])
    prob=np.clip(predict_binary(fit,X),1e-12,1-1e-12)
    haz=-np.log1p(-prob)
    out[policy_start+2:]=np.cumsum(haz)
    return out


def censor_rows(paths: Sequence[np.ndarray], times: Sequence[float], events: Sequence[int],
                indices: Sequence[int], policy_start: int) -> tuple[np.ndarray, np.ndarray]:
    """Person-period rows; the record that triggers a replacement is included."""
    X, y = [], []
    for i in indices:
        L = int(round(float(times[i])))
        if len(paths[i]) != L:
            raise ValueError("observed path length and time differ")
        last = L - 1 if events[i] == 0 else L - 2
        for j in range(policy_start, last + 1):
            X.append(censor_features(paths[i], j))
            y.append(1.0 if (events[i] == 0 and j == L - 1) else 0.0)
    return np.asarray(X, float), np.asarray(y, float)


def crossfit_censor_cumhaz(paths: Sequence[np.ndarray], times: Sequence[float], events: Sequence[int],
                           folds: Sequence[int], policy_start: int, ridge: float):
    """Cumulative censoring hazards from models fitted without the unit's fold."""
    paths = [np.asarray(p, float) for p in paths]
    ev, fold = np.asarray(events, int), np.asarray(folds, int)
    cum: list[np.ndarray] = [np.empty(0)] * len(paths)
    fits = []
    for f in sorted(np.unique(fold)):
        X, y = censor_rows(paths, times, ev, np.flatnonzero(fold != f), policy_start)
        mask = np.ones(X.shape[1])
        mask[0] = 0.0
        fit = fit_binary(X, y, link="cloglog", ridge=ridge, penalty_mask=mask)
        if not fit.success:
            raise RuntimeError(f"censoring model failed: {fit.message}; grad={fit.grad_norm}")
        fits.append((int(f), fit))
        for i in np.flatnonzero(fold == f):
            cum[i] = censor_cumhaz_before(paths[i], fit, policy_start)
    return cum, fits
