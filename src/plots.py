"""Matplotlib visualisations for the report.

Every function writes a PNG into the per-ticker figure directory and returns its
path, so the driver can collect them for the README / results folder.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: safe on servers / CI
import matplotlib.pyplot as plt
import numpy as np
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from .hybrid import HybridResult, scores_frame

plt.rcParams.update({"figure.dpi": 120, "font.size": 10, "axes.grid": True})


def plot_price_history(result: HybridResult) -> Path:
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(result.train.index, result.train, label="Train", color="#1f4e8c")
    ax.plot(result.test.index, result.test, label="Test", color="#e07a00")
    ax.axvline(result.test.index[0], color="grey", ls="--", lw=1)
    ax.set_title(f"{result.cfg.ticker} — adjusted close (train/test split)")
    ax.set_ylabel("Price")
    ax.legend()
    fig.tight_layout()
    path = result.cfg.figure_dir() / "01_price_history.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_acf_pacf(result: HybridResult) -> Path:
    """ACF/PACF of the differenced training series (ARIMA order intuition)."""
    diffed = result.train.diff(result.d_order).dropna() if result.d_order else result.train
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    plot_acf(diffed, ax=axes[0], lags=30)
    plot_pacf(diffed, ax=axes[1], lags=30, method="ywm")
    axes[0].set_title(f"ACF (d={result.d_order} differencing)")
    axes[1].set_title(f"PACF (d={result.d_order} differencing)")
    fig.tight_layout()
    path = result.cfg.figure_dir() / "02_acf_pacf.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_forecasts(result: HybridResult) -> Path:
    """True vs predicted prices over the test window."""
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(result.test.index, result.test, label="Actual", color="black", lw=1.6)
    styles = {"Naive": ("#9aa0a6", 0.7, "-"),
              "ARIMA": ("#1f77b4", 0.9, "--"),
              "Hybrid": ("#d62728", 0.95, "-")}
    for name, pred in result.predictions.items():
        color, alpha, ls = styles.get(name, ("green", 0.8, "-"))
        ax.plot(pred.index, pred, label=name, color=color, alpha=alpha, ls=ls, lw=1.2)
    ax.set_title(f"{result.cfg.ticker} — actual vs predicted (test set)")
    ax.set_ylabel("Price")
    ax.legend()
    fig.tight_layout()
    path = result.cfg.figure_dir() / "03_forecasts.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_residuals(result: HybridResult) -> Path:
    """Hybrid residual diagnostics: time series + histogram."""
    hybrid_resid = (result.test - result.predictions["Hybrid"]).to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(result.test.index, hybrid_resid, color="#d62728", lw=0.9)
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_title("Hybrid residuals over time")
    axes[1].hist(hybrid_resid, bins=40, color="#d62728", alpha=0.8)
    axes[1].set_title("Hybrid residual distribution")
    fig.tight_layout()
    path = result.cfg.figure_dir() / "04_residuals.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_metric_comparison(result: HybridResult) -> Path:
    """Grouped bars comparing error metrics across models."""
    df = scores_frame(result)
    metrics_to_plot = ["MAE", "RMSE", "MAPE"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(metrics_to_plot))
    width = 0.25
    colors = {"Naive": "#9aa0a6", "ARIMA": "#1f77b4", "Hybrid": "#d62728"}
    for i, model in enumerate(df.index):
        vals = df.loc[model, metrics_to_plot].to_numpy()
        ax.bar(x + i * width, vals, width, label=model,
               color=colors.get(model, None))
    ax.set_xticks(x + width)
    ax.set_xticklabels(metrics_to_plot)
    ax.set_ylabel("Error (lower is better)")
    ax.set_title(f"{result.cfg.ticker} — model comparison")
    ax.legend()
    fig.tight_layout()
    path = result.cfg.figure_dir() / "05_metric_comparison.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_training_curve(result: HybridResult) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(result.lstm.train_losses, label="train loss")
    ax.plot(result.lstm.val_losses, label="val loss")
    ax.axvline(result.lstm.best_epoch, color="grey", ls="--", lw=1,
               label=f"best epoch ({result.lstm.best_epoch})")
    ax.set_title("LSTM residual-model training")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MSE (scaled residuals)")
    ax.legend()
    fig.tight_layout()
    path = result.cfg.figure_dir() / "06_lstm_training.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def generate_all(result: HybridResult) -> list[Path]:
    return [
        plot_price_history(result),
        plot_acf_pacf(result),
        plot_forecasts(result),
        plot_residuals(result),
        plot_metric_comparison(result),
        plot_training_curve(result),
    ]
