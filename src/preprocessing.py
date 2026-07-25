"""Time-series diagnostics and the chronological train/test split.

Covers the Week-2 material: stationarity testing (ADF), choosing the order of
differencing ``d``, and splitting a series *without shuffling* so that no future
information leaks into the training set.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

from .config import Config


@dataclass
class ADFResult:
    statistic: float
    pvalue: float
    used_lag: int
    n_obs: int
    stationary: bool

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        verdict = "stationary" if self.stationary else "non-stationary"
        return f"ADF stat={self.statistic:.4f}, p={self.pvalue:.4g} -> {verdict}"


def adf_test(series: pd.Series, significance: float = 0.05) -> ADFResult:
    """Augmented Dickey-Fuller test for a unit root.

    Null hypothesis: the series has a unit root (is non-stationary). A p-value
    below ``significance`` lets us reject the null and treat it as stationary.
    """
    clean = series.dropna()
    stat, pvalue, used_lag, n_obs, *_ = adfuller(clean, autolag="AIC")
    return ADFResult(
        statistic=float(stat),
        pvalue=float(pvalue),
        used_lag=int(used_lag),
        n_obs=int(n_obs),
        stationary=bool(pvalue < significance),
    )


def choose_d(series: pd.Series, cfg: Config) -> int:
    """Smallest differencing order that renders the series stationary.

    Repeatedly differences the series and re-runs the ADF test until it passes
    or ``cfg.max_d`` is reached. For raw equity prices this almost always
    returns ``d = 1`` (prices are ~random walks; first differences are returns).
    """
    current = series.copy()
    for d in range(cfg.max_d + 1):
        if adf_test(current, cfg.adf_significance).stationary:
            return d
        current = current.diff().dropna()
    return cfg.max_d


def train_test_split(series: pd.Series, test_fraction: float):
    """Chronological split: the last ``test_fraction`` of points are the test set."""
    n = len(series)
    split = int(round(n * (1.0 - test_fraction)))
    split = max(1, min(split, n - 1))
    return series.iloc[:split], series.iloc[split:]


def directional_labels(series: pd.Series) -> np.ndarray:
    """+1/-1/0 for the sign of each step-over-step change (for diagnostics)."""
    return np.sign(series.diff().fillna(0.0).to_numpy())
