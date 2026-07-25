"""Central configuration for the hybrid ARIMA-LSTM pipeline.

Every tunable knob lives here so experiments are reproducible and the driver
script stays declarative. Edit a field (or pass a modified ``Config`` in code)
rather than hunting for magic numbers scattered across modules.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Project directory layout ---------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURE_DIR = RESULTS_DIR / "figures"


@dataclass
class Config:
    """Bundle of all hyper-parameters for one end-to-end run."""

    # --- Data ---------------------------------------------------------------
    ticker: str = "TCS.NS"          # yfinance symbol (TCS.NS, ^NSEI, AAPL, ...)
    start: str = "2015-01-01"
    end: str = "2024-12-31"
    price_column: str = "Close"
    test_fraction: float = 0.20      # chronological hold-out for evaluation

    # --- ARIMA --------------------------------------------------------------
    # (p, q) are grid-searched over these ranges; d is chosen automatically by
    # repeated ADF tests up to ``max_d``.
    arima_p_range: tuple[int, ...] = (0, 1, 2, 3)
    arima_q_range: tuple[int, ...] = (0, 1, 2, 3)
    max_d: int = 2
    adf_significance: float = 0.05

    # --- LSTM (residual model) ---------------------------------------------
    window: int = 20                 # look-back length fed to the LSTM
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.2
    epochs: int = 80
    batch_size: int = 32
    learning_rate: float = 1e-3
    val_fraction: float = 0.15       # slice of TRAIN used for early stopping
    patience: int = 12               # early-stopping patience (epochs)

    # --- Misc ---------------------------------------------------------------
    seed: int = 42

    def figure_dir(self) -> Path:
        """Per-ticker figure directory, created on demand."""
        safe = self.ticker.replace("^", "").replace(".", "_")
        d = FIGURE_DIR / safe
        d.mkdir(parents=True, exist_ok=True)
        return d
