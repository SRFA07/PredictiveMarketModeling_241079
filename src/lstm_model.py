"""LSTM component (PyTorch): learns the *nonlinear* structure in ARIMA residuals.

Design note on the framework choice
-----------------------------------
The project brief lists Keras/TensorFlow. TensorFlow has no stable wheels for
the Python 3.13+ interpreters on this machine, whereas PyTorch does, so the
LSTM is implemented in PyTorch. The architecture (stacked LSTM -> dropout ->
linear head, MSE loss, Adam, early stopping) is a faithful one-to-one
translation of the Keras model described in the brief.

The model never sees prices directly. It is trained on the ARIMA residuals
``e_t = y_t - L_t`` and predicts the next residual from a sliding window of past
residuals. This is Zhang's (2003) hybrid decomposition: linear part -> ARIMA,
nonlinear remainder -> neural net.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from .config import Config


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_sequences(values: np.ndarray, window: int):
    """Turn a 1-D array into (X, y) sliding windows.

    ``X[i]`` holds ``values[i : i+window]`` and ``y[i]`` is ``values[i+window]``.
    Returned ``X`` has shape (n, window, 1); ``y`` has shape (n, 1).
    """
    X, y = [], []
    for i in range(len(values) - window):
        X.append(values[i : i + window])
        y.append(values[i + window])
    X = np.asarray(X, dtype=np.float32).reshape(-1, window, 1)
    y = np.asarray(y, dtype=np.float32).reshape(-1, 1)
    return X, y


class ResidualLSTM(nn.Module):
    """Stacked LSTM with a linear head predicting one residual value."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=cfg.hidden_size,
            num_layers=cfg.num_layers,
            batch_first=True,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)          # (batch, window, hidden)
        last = out[:, -1, :]           # final time-step representation
        return self.head(last)         # (batch, 1)


@dataclass
class LSTMResult:
    model: ResidualLSTM
    scaler: StandardScaler
    train_losses: list[float]
    val_losses: list[float]
    best_epoch: int


def train_residual_lstm(train_resid: np.ndarray, cfg: Config) -> LSTMResult:
    """Fit the LSTM on scaled training residuals with early stopping.

    The scaler is fit on the training residuals only, then reused at inference,
    so no test-set statistics leak into preprocessing.
    """
    set_seed(cfg.seed)

    scaler = StandardScaler()
    scaled = scaler.fit_transform(train_resid.reshape(-1, 1)).ravel()

    X, y = make_sequences(scaled, cfg.window)
    if len(X) < 10:
        raise ValueError("Not enough residuals to build LSTM sequences.")

    # Chronological validation slice for early stopping.
    val_size = max(1, int(len(X) * cfg.val_fraction))
    X_tr, y_tr = X[:-val_size], y[:-val_size]
    X_val, y_val = X[-val_size:], y[-val_size:]

    Xt = torch.from_numpy(X_tr)
    yt = torch.from_numpy(y_tr)
    Xv = torch.from_numpy(X_val)
    yv = torch.from_numpy(y_val)

    model = ResidualLSTM(cfg)
    optim = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    loss_fn = nn.MSELoss()

    n = len(Xt)
    train_losses: list[float] = []
    val_losses: list[float] = []
    best_val = np.inf
    best_state = None
    best_epoch = 0
    since_improved = 0

    for epoch in range(cfg.epochs):
        model.train()
        perm = torch.randperm(n)
        epoch_loss = 0.0
        for start in range(0, n, cfg.batch_size):
            idx = perm[start : start + cfg.batch_size]
            optim.zero_grad()
            pred = model(Xt[idx])
            loss = loss_fn(pred, yt[idx])
            loss.backward()
            optim.step()
            epoch_loss += loss.item() * len(idx)
        train_losses.append(epoch_loss / n)

        model.eval()
        with torch.no_grad():
            vloss = loss_fn(model(Xv), yv).item()
        val_losses.append(vloss)

        if vloss < best_val - 1e-9:
            best_val = vloss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            since_improved = 0
        else:
            since_improved += 1
            if since_improved >= cfg.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return LSTMResult(model, scaler, train_losses, val_losses, best_epoch)


def predict_residuals(
    result: LSTMResult,
    full_resid: np.ndarray,
    test_start: int,
    cfg: Config,
) -> np.ndarray:
    """One-step-ahead residual predictions for every test index.

    To predict the residual at test position ``t`` the model consumes the
    ``window`` *actual* residuals ending at ``t-1``. Those are known at forecast
    time in a walk-forward setting (they are ``actual - arima_forecast`` for
    already-observed days), so this stays leakage-free.

    Parameters
    ----------
    full_resid : np.ndarray
        Concatenated train+test residual series (raw, unscaled).
    test_start : int
        Index in ``full_resid`` where the test region begins.
    """
    model, scaler = result.model, result.scaler
    scaled = scaler.transform(full_resid.reshape(-1, 1)).ravel()

    windows = []
    for t in range(test_start, len(full_resid)):
        windows.append(scaled[t - cfg.window : t])
    X = np.asarray(windows, dtype=np.float32).reshape(-1, cfg.window, 1)

    model.eval()
    with torch.no_grad():
        pred_scaled = model(torch.from_numpy(X)).numpy().ravel()

    return scaler.inverse_transform(pred_scaled.reshape(-1, 1)).ravel()
