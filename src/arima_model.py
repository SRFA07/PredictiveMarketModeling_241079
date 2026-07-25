"""ARIMA component: automatic order selection + walk-forward forecasting.

ARIMA captures the *linear* structure of the series. We:
  1. pick ``d`` from ADF tests (see :mod:`preprocessing`);
  2. grid-search ``(p, q)`` minimising AIC (the automated cousin of reading
     ACF/PACF plots by hand);
  3. produce honest one-step-ahead forecasts over the test set using a
     walk-forward scheme that appends each true observation as it arrives
     (no peeking at the future, no expensive full refit each step).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from .config import Config
from .preprocessing import choose_d


@dataclass
class ArimaFit:
    order: tuple[int, int, int]
    aic: float
    train_fitted: pd.Series      # in-sample fitted values on the train series
    train_resid: pd.Series       # train - train_fitted (linear residuals)
    test_pred: pd.Series         # walk-forward one-step forecasts on test
    test_resid: pd.Series        # test  - test_pred


def select_order(train: pd.Series, cfg: Config) -> tuple[tuple[int, int, int], float]:
    """Grid-search ``(p, q)`` for a fixed, ADF-chosen ``d`` by minimum AIC."""
    d = choose_d(train, cfg)
    best_order: tuple[int, int, int] | None = None
    best_aic = np.inf

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for p in cfg.arima_p_range:
            for q in cfg.arima_q_range:
                if p == 0 and q == 0 and d == 0:
                    continue  # degenerate white-noise model
                try:
                    res = ARIMA(train, order=(p, d, q)).fit()
                except Exception:
                    continue
                if np.isfinite(res.aic) and res.aic < best_aic:
                    best_aic = float(res.aic)
                    best_order = (p, d, q)

    if best_order is None:  # pragma: no cover - defensive fallback
        best_order = (1, d, 0)
        best_aic = float("nan")
    return best_order, best_aic


def fit_and_forecast(train: pd.Series, test: pd.Series, cfg: Config) -> ArimaFit:
    """Fit the best ARIMA on train and walk-forward forecast across test.

    The walk-forward loop calls ``append(..., refit=False)`` so the Kalman
    filter state is updated with each realised value while the fitted
    coefficients stay frozen — the standard fast one-step-ahead evaluation.
    """
    order, aic = select_order(train, cfg)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = ARIMA(train, order=order).fit()

        fitted = res.fittedvalues
        train_resid = (train - fitted).dropna()

        preds = []
        for actual in test:
            yhat = float(res.forecast(steps=1).iloc[0])
            preds.append(yhat)
            res = res.append([actual], refit=False)

    test_pred = pd.Series(preds, index=test.index, name="arima_pred")
    test_resid = (test - test_pred).rename("arima_resid")

    return ArimaFit(
        order=order,
        aic=aic,
        train_fitted=fitted.rename("arima_fitted"),
        train_resid=train_resid.rename("arima_resid"),
        test_pred=test_pred,
        test_resid=test_resid,
    )
