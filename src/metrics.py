"""Forecast-evaluation metrics (Week-6 material).

All functions take plain NumPy arrays of equal length and return floats, so they
compose cleanly into the summary table in :mod:`hybrid`.
"""
from __future__ import annotations

import numpy as np


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute percentage error (%). Ignores any zero-valued targets."""
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def directional_accuracy(
    y_true: np.ndarray, y_pred: np.ndarray, prev_true: np.ndarray
) -> float:
    """Fraction of days where the predicted move direction matches reality (%).

    ``prev_true`` is the previous day's actual price, i.e. the anchor each
    forecast moves away from. A useful trading model must clear the ~50% coin-flip
    baseline, which naive random-walk forecasts cannot.
    """
    true_dir = np.sign(y_true - prev_true)
    pred_dir = np.sign(y_pred - prev_true)
    return float(np.mean(true_dir == pred_dir) * 100.0)


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def all_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, prev_true: np.ndarray
) -> dict[str, float]:
    return {
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MAPE": mape(y_true, y_pred),
        "DirAcc": directional_accuracy(y_true, y_pred, prev_true),
        "R2": r2(y_true, y_pred),
    }
