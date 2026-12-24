"""Numerically stable utilities for inverse-probability weights.

The product-limit estimator only depends on weight ratios within a risk set.
Those ratios are therefore computed after subtracting the largest effective
log-weight.  This avoids overflow without imposing a statistical weight cap.
An absolute ``weight_cap`` is optional and is applied in log space before the
risk-set normalization; it is reserved for explicitly labeled sensitivity
analyses.
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np

LOG_FLOAT_MAX = float(np.log(np.finfo(float).max))
LOG_FLOAT_TINY = float(np.log(np.finfo(float).tiny))


def validate_weight_cap(weight_cap: float | None) -> float | None:
    if weight_cap is None:
        return None
    cap = float(weight_cap)
    if not np.isfinite(cap) or cap <= 0.0:
        raise ValueError("weight_cap must be finite and positive")
    return cap


def effective_logweights(logw: Iterable[float], weight_cap: float | None = None) -> np.ndarray:
    values = np.asarray(list(logw) if not isinstance(logw, np.ndarray) else logw, dtype=float)
    if values.ndim != 1:
        raise ValueError("logw must be one-dimensional")
    if np.any(np.isnan(values)):
        raise ValueError("logw contains NaN")
    cap = validate_weight_cap(weight_cap)
    if cap is not None:
        values = np.minimum(values, math.log(cap))
    return values


def relative_weights(logw: Iterable[float], weight_cap: float | None = None) -> np.ndarray:
    """Return risk-set weights proportional to ``exp(logw)`` without overflow."""
    values = effective_logweights(logw, weight_cap)
    if values.size == 0:
        return np.asarray([], dtype=float)
    if np.isposinf(values).any():
        # In the mathematical limit, finite log-weights have zero relative mass
        # compared with positive-infinite log-weights. Split mass equally among
        # the infinite entries so downstream ratios remain well defined.
        mask = np.isposinf(values)
        return mask.astype(float)
    shift = float(np.max(values))
    return np.exp(np.maximum(values - shift, LOG_FLOAT_TINY))


def safe_exp_scalar(log_value: float) -> float:
    value = float(log_value)
    if value > LOG_FLOAT_MAX:
        return float("inf")
    if value < LOG_FLOAT_TINY:
        return 0.0
    return float(math.exp(value))


def safe_exp_quantiles(logw: np.ndarray, probs: Iterable[float]) -> list[float]:
    values = np.asarray(logw, dtype=float)
    return [safe_exp_scalar(float(np.quantile(values, p))) for p in probs]


def ess_from_relative_weights(weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=float)
    if w.size == 0:
        return 0.0
    denom = float(np.dot(w, w))
    return float(w.sum() ** 2 / denom) if denom > 0.0 else 0.0


def logsumexp(log_values: Iterable[float]) -> float:
    values = np.asarray(list(log_values), dtype=float)
    if values.size == 0:
        return float("-inf")
    if np.isposinf(values).any():
        return float("inf")
    m = float(np.max(values))
    if np.isneginf(m):
        return float("-inf")
    return float(m + math.log(float(np.exp(values - m).sum())))
