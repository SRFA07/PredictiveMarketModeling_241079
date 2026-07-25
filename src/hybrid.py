"""End-to-end hybrid ARIMA-LSTM orchestration for a single ticker.

Pipeline (Zhang 2003 additive hybrid):

    y_t  =  L_t        +   N_t
            └ ARIMA ┘      └ LSTM ┘
       linear / trend    nonlinear residual

1. Split the price series chronologically.
2. Fit ARIMA, walk-forward forecast the test set  ->  L̂_t and residuals e_t.
3. Train an LSTM on the *training* residuals; predict test residuals  ->  N̂_t.
4. Hybrid forecast  ŷ_t = L̂_t + N̂_t.
5. Score Naive vs ARIMA-only vs Hybrid on the same test window.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import arima_model, lstm_model, metrics
from .config import Config
from .preprocessing import adf_test, choose_d, train_test_split


@dataclass
class HybridResult:
    cfg: Config
    series: pd.Series
    train: pd.Series
    test: pd.Series
    arima: arima_model.ArimaFit
    lstm: lstm_model.LSTMResult
    resid_series: pd.Series               # full ARIMA residuals (train+test)
    lstm_test_resid_pred: pd.Series
    predictions: dict[str, pd.Series]     # name -> aligned test forecast
    prev_true: pd.Series
    scores: dict[str, dict[str, float]]   # name -> metric dict
    d_order: int
    adf_pvalue: float


def run(cfg: Config, series: pd.Series) -> HybridResult:
    train, test = train_test_split(series, cfg.test_fraction)

    # --- Diagnostics ----------------------------------------------------
    adf = adf_test(train, cfg.adf_significance)
    d_order = choose_d(train, cfg)

    # --- 1) ARIMA linear component -------------------------------------
    arima = arima_model.fit_and_forecast(train, test, cfg)

    # --- 2) LSTM on residuals ------------------------------------------
    resid_series = pd.concat([arima.train_resid, arima.test_resid])
    full_resid = resid_series.to_numpy()
    test_start = len(arima.train_resid)

    lstm_res = lstm_model.train_residual_lstm(
        arima.train_resid.to_numpy(), cfg
    )
    resid_pred = lstm_model.predict_residuals(
        lstm_res, full_resid, test_start, cfg
    )
    lstm_test_resid_pred = pd.Series(
        resid_pred, index=test.index, name="lstm_resid_pred"
    )

    # --- 3) Combine -----------------------------------------------------
    hybrid_pred = (arima.test_pred + lstm_test_resid_pred).rename("hybrid")
    prev_true = series.shift(1).loc[test.index].rename("prev_true")
    naive_pred = prev_true.rename("naive")

    predictions = {
        "Naive": naive_pred,
        "ARIMA": arima.test_pred.rename("ARIMA"),
        "Hybrid": hybrid_pred,
    }

    # --- 4) Score everything on the identical test window ---------------
    y_true = test.to_numpy()
    prev = prev_true.to_numpy()
    scores = {
        name: metrics.all_metrics(y_true, pred.to_numpy(), prev)
        for name, pred in predictions.items()
    }

    return HybridResult(
        cfg=cfg,
        series=series,
        train=train,
        test=test,
        arima=arima,
        lstm=lstm_res,
        resid_series=resid_series,
        lstm_test_resid_pred=lstm_test_resid_pred,
        predictions=predictions,
        prev_true=prev_true,
        scores=scores,
        d_order=d_order,
        adf_pvalue=adf.pvalue,
    )


def scores_frame(result: HybridResult) -> pd.DataFrame:
    """Tidy metric table (models as rows, metrics as columns)."""
    df = pd.DataFrame(result.scores).T
    return df[["MAE", "RMSE", "MAPE", "DirAcc", "R2"]]
