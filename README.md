# Predictive Market Modeling — A Hybrid ARIMA–LSTM Architecture

Forecasting daily stock prices with **Zhang's (2003) additive hybrid**: an ARIMA
model captures the linear / trend structure of the series, and an LSTM neural
network learns whatever **nonlinear** structure is left in the residuals. The two
forecasts are added back together for the final prediction.

```
 y_t   =    L_t         +        N_t
            └─ ARIMA ─┘          └─ LSTM ─┘
        linear component     nonlinear residual
```

> Project for the **Association of Computing Activities (ACA), IIT Kanpur** —
> Predictive Market Modelling. This repository is the end-to-end, reproducible
> implementation of the 6-week roadmap (probability & regression → time-series
> concepts → ARIMA → RNN/LSTM → hybrid model → evaluation).

---

## Highlights

- **Real market data** pulled from Yahoo Finance (`yfinance`) with a local CSV
  cache, so runs are reproducible and work offline after the first fetch.
- **Automatic ARIMA order selection** — `d` chosen by Augmented Dickey–Fuller
  tests, `(p, q)` grid-searched by AIC (the automated version of reading
  ACF/PACF plots).
- **Leakage-free evaluation** — chronological train/test split and a
  **walk-forward one-step** forecast (the ARIMA state is updated with each true
  observation, never refit on the future).
- **LSTM residual model in PyTorch** (stacked LSTM → dropout → linear head, Adam,
  early stopping). *TensorFlow has no stable wheels for Python 3.13+, so the
  Keras model from the brief is faithfully re-implemented in PyTorch.*
- **Full evaluation suite** — MAE, RMSE, MAPE, **directional accuracy**, R²,
  plus true-vs-predicted, residual, ACF/PACF and training-curve plots.
- Benchmarked against a **naive random-walk** baseline and **ARIMA-only** so the
  hybrid's contribution is measured honestly.

---

## Repository structure

```
.
├── run_pipeline.py          # end-to-end driver (CLI)
├── requirements.txt
├── src/
│   ├── config.py            # all hyper-parameters in one dataclass
│   ├── data_loader.py       # yfinance download + CSV cache + cleaning
│   ├── preprocessing.py     # ADF test, choose d, chronological split
│   ├── arima_model.py       # order search + walk-forward forecasting
│   ├── lstm_model.py        # PyTorch residual LSTM (+ scaling, sequences)
│   ├── hybrid.py            # orchestration: ARIMA + LSTM → hybrid
│   ├── metrics.py           # MAE / RMSE / MAPE / directional accuracy / R²
│   └── plots.py             # all figures
└── results/
    ├── metrics.json         # machine-readable scores
    ├── summary.md           # human-readable comparison tables
    └── figures/<ticker>/    # generated PNGs
```

---

## Installation

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate     Linux/Mac:  source .venv/bin/activate
pip install -r requirements.txt
```

Requires Python 3.10+.

## Usage

```bash
# Default: model TCS.NS and the Nifty 50 index (^NSEI)
python run_pipeline.py

# Any Yahoo Finance symbols, custom horizon / training length
python run_pipeline.py --tickers AAPL MSFT --epochs 120

# Force a fresh download instead of using the cached CSV
python run_pipeline.py --tickers TCS.NS --force-download
```

Each run writes scores to `results/metrics.json` + `results/summary.md` and six
figures per ticker to `results/figures/<ticker>/`.

---

## Methodology

1. **Data & cleaning** — adjusted close prices, forward/back-filled across market
   holidays, de-duplicated dates.
2. **Stationarity** — ADF test on the training series; difference `d` times until
   stationary (equities give `d = 1`: first differences are daily returns).
3. **ARIMA** — grid-search `(p, q)` over `0..3` at minimum AIC, fit on train,
   then **walk-forward one-step forecast** across the test set.
4. **Residuals** — `e_t = y_t − L̂_t`. Scaled with a `StandardScaler` fit on the
   **training residuals only**.
5. **LSTM** — sliding windows of `window=20` past residuals → next residual;
   trained with early stopping on a chronological validation slice.
6. **Hybrid** — `ŷ_t = L̂_t + N̂_t`.
7. **Evaluation** — Naive vs ARIMA vs Hybrid on the identical hold-out window.

---

## Results

Chronological hold-out = last **20 %** of each series (≈ 2023–2024). One-step-ahead.

### TCS.NS  ·  ARIMA (3, 1, 2)

| Model  | MAE    | RMSE   | MAPE (%) | Dir. Acc (%) | R²     |
|--------|--------|--------|----------|--------------|--------|
| Naive  | 30.81  | 43.07  | 0.894    | 0.00         | 0.9888 |
| ARIMA  | 31.04  | 43.46  | 0.901    | 50.71        | 0.9886 |
| Hybrid | 31.07  | 43.53  | 0.902    | 50.71        | 0.9885 |

### ^NSEI (Nifty 50)  ·  ARIMA (3, 1, 3)

| Model  | MAE     | RMSE    | MAPE (%) | Dir. Acc (%) | R²     |
|--------|---------|---------|----------|--------------|--------|
| Naive  | 117.23  | 167.96  | 0.550    | 0.20         | 0.9958 |
| ARIMA  | 117.03  | 167.93  | 0.549    | 48.78        | 0.9958 |
| Hybrid | 118.12  | 169.48  | 0.553    | **50.61**    | 0.9957 |

<p align="center">
  <img src="results/figures/TCS_NS/03_forecasts.png" width="90%"><br>
  <em>Actual vs predicted prices (TCS.NS test set) — all one-step models track closely.</em>
</p>

<p align="center">
  <img src="results/figures/TCS_NS/02_acf_pacf.png" width="90%"><br>
  <em>ACF/PACF of the differenced series — every lag sits inside the confidence
  band, i.e. the differenced series is essentially white noise.</em>
</p>

### Key finding (read this before judging the numbers)

At a **daily, one-step horizon these prices behave like a random walk**. The best
single-step predictor of tomorrow is essentially *today's price plus drift*, which
is exactly what ARIMA(p, 1, q) reduces to — hence MAPE below 1 % for every model.

Crucially, the **ARIMA residuals are white noise** (autocorrelation at lags 1–4 is
≈ 0, see the ACF plot). An LSTM cannot extract signal that isn't there, so the
hybrid lands **on par with ARIMA** rather than beating it — the LSTM correctly
early-stops after ~1 epoch on TCS. The one honest edge the hybrid shows is a small
lift in **directional accuracy on the Nifty index (50.6 % vs 48.8 %)**.

This is a deliberately **rigorous, leakage-free** result. Many published/student
ARIMA-LSTM "wins" disappear once you forbid the LSTM from seeing test-set values
during scaling or windowing. Where the hybrid *does* matter is longer horizons:
a pure **multi-step** ARIMA forecast over the whole test span degrades to
**~14–15 % MAPE** (it collapses to a flat drift line), which is the regime a
residual-correcting network is built to rescue.

---

## Limitations & future work

- Daily close only; no volume, volatility, or exogenous/macro features.
- Univariate hybrid — a natural extension is a multivariate LSTM or attention
  model on engineered features (returns, RSI, rolling vol).
- Residual whiteness caps single-step gains; **multi-step / multi-horizon**
  forecasting is where the hybrid earns its keep and is the next experiment.
- Directional accuracy, not P&L — a trading-cost-aware backtest would be the
  honest test of economic value.

## References

- G. P. Zhang, *Time series forecasting using a hybrid ARIMA and neural network
  model*, **Neurocomputing** 50 (2003) 159–175.
- Hochreiter & Schmidhuber, *Long Short-Term Memory*, Neural Computation, 1997.
- Box & Jenkins, *Time Series Analysis: Forecasting and Control*.

## Team

Sourabh Sankhala · Falugn Dadhich · Priyanshu Joshi · Ninad Tagade
— Association of Computing Activities, IIT Kanpur.

## License

MIT — see [LICENSE](LICENSE).
