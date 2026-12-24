"""Observed data of one replication and the interface of the estimators in this folder.

``Dataset`` holds what an analyst sees: observed time, event indicator, a baseline covariate, and
the observed signal histories.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
import numpy as np


@dataclass
class Dataset:
    unit_id: np.ndarray      # unit key; time-window rows of one unit share a unit_id
    Ttil: np.ndarray         # observed time = min(T, C)
    event: np.ndarray        # 1 = failure observed, 0 = preventive replacement / censored (delta)
    x_obs: np.ndarray        # baseline covariate
    hi_obs: object = None     # optional: list of observed signal histories, one per unit,
    #                           truncated at Ttil_i -- for time-varying censoring models


class Arm(ABC):
    """fit() sees observed data only; predict_rmrl() returns
    a per-unit restricted mean residual life at landmark t_L over horizon H."""
    name: str = "arm"

    @abstractmethod
    def fit(self, ds: Dataset) -> "Arm":
        ...

    @abstractmethod
    def predict_rmrl(self, ds: Dataset, t_L: float, H: float) -> np.ndarray:
        """Return array of length len(ds.unit_id) (marginal arms broadcast a scalar)."""
        ...
