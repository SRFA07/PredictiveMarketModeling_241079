"""Lightweight sanity tests that run without any network access.

They exercise the numeric core (metrics, sequence building, ARIMA + LSTM on a
synthetic series) so CI can verify the pipeline wiring without hitting Yahoo
Finance. Run with:  python -m pytest -q
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.arima_model import fit_and_forecast
from src.config import Config
from src.lstm_model import make_sequences
from src.metrics import directional_accuracy, mae, mape, rmse
from src.preprocessing import adf_test, train_test_split


def _synthetic_series(n: int = 400) -> pd.Series:
    rng = np.random.default_rng(0)
    # random walk with mild drift — mimics a price series
    steps = rng.normal(0.2, 1.0, size=n)
    prices = 100 + np.cumsum(steps)
    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    return pd.Series(prices, index=idx, name="synthetic")


def test_metrics_basic():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    p = np.array([1.0, 2.0, 3.0, 4.0])
    assert mae(y, p) == 0.0
    assert rmse(y, p) == 0.0
    assert mape(y, p) == 0.0


def test_directional_accuracy_perfect():
    prev = np.array([10.0, 11.0, 10.0])
    y = np.array([11.0, 10.0, 12.0])       # up, down, up
    p = np.array([10.5, 10.0, 11.0])       # up, down, up
    assert directional_accuracy(y, p, prev) == 100.0


def test_make_sequences_shapes():
    vals = np.arange(10, dtype=float)
    X, y = make_sequences(vals, window=3)
    assert X.shape == (7, 3, 1)
    assert y.shape == (7, 1)
    assert X[0, 0, 0] == 0.0 and y[0, 0] == 3.0


def test_split_is_chronological():
    s = _synthetic_series(100)
    tr, te = train_test_split(s, 0.2)
    assert len(tr) == 80 and len(te) == 20
    assert tr.index.max() < te.index.min()


def test_arima_runs_on_synthetic():
    cfg = Config()
    s = _synthetic_series(300)
    tr, te = train_test_split(s, 0.2)
    fit = fit_and_forecast(tr, te, cfg)
    assert len(fit.test_pred) == len(te)
    assert fit.order[1] >= 1                # differencing applied to a random walk
    assert np.isfinite(fit.test_pred.to_numpy()).all()


def test_adf_flags_nonstationary_walk():
    s = _synthetic_series(300)
    assert not adf_test(s).stationary      # a random walk is non-stationary
