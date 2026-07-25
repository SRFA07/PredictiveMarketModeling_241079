"""End-to-end driver for the hybrid ARIMA-LSTM forecaster.

Examples
--------
    python run_pipeline.py                       # default tickers (TCS.NS, ^NSEI)
    python run_pipeline.py --tickers AAPL MSFT   # any yfinance symbols
    python run_pipeline.py --epochs 120 --force-download

Outputs
-------
    results/metrics.json          machine-readable scores for every ticker
    results/summary.md            human-readable comparison table
    results/figures/<ticker>/*.png
"""
from __future__ import annotations

import argparse
import json
import sys

from src import data_loader, plots
from src.config import Config, RESULTS_DIR
from src.hybrid import run, scores_frame


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Hybrid ARIMA-LSTM stock forecaster")
    p.add_argument("--tickers", nargs="+", default=["TCS.NS", "^NSEI"],
                   help="yfinance symbols to model")
    p.add_argument("--start", default=Config.start)
    p.add_argument("--end", default=Config.end)
    p.add_argument("--test-fraction", type=float, default=Config.test_fraction)
    p.add_argument("--window", type=int, default=Config.window)
    p.add_argument("--epochs", type=int, default=Config.epochs)
    p.add_argument("--force-download", action="store_true",
                   help="ignore the CSV cache and re-fetch from Yahoo Finance")
    p.add_argument("--no-plots", action="store_true")
    return p.parse_args(argv)


def run_one(ticker: str, args) -> dict:
    cfg = Config(
        ticker=ticker,
        start=args.start,
        end=args.end,
        test_fraction=args.test_fraction,
        window=args.window,
        epochs=args.epochs,
    )
    print(f"\n{'=' * 66}\n  {ticker}\n{'=' * 66}")
    series = data_loader.get_price_series(cfg, force=args.force_download)
    print(f"  loaded {len(series)} observations "
          f"({series.index[0].date()} -> {series.index[-1].date()})")

    result = run(cfg, series)
    print(f"  ADF p-value (train)  : {result.adf_pvalue:.4g}")
    print(f"  chosen ARIMA order   : {result.arima.order}  (AIC={result.arima.aic:.1f})")
    print(f"  LSTM best epoch      : {result.lstm.best_epoch}")

    table = scores_frame(result)
    print("\n" + table.round(4).to_string())

    hybrid = table.loc["Hybrid"]
    arima = table.loc["ARIMA"]
    rmse_gain = (arima["RMSE"] - hybrid["RMSE"]) / arima["RMSE"] * 100
    print(f"\n  Hybrid vs ARIMA RMSE improvement: {rmse_gain:+.2f}%")

    if not args.no_plots:
        paths = plots.generate_all(result)
        print(f"  wrote {len(paths)} figures to {cfg.figure_dir()}")

    return {
        "ticker": ticker,
        "n_obs": int(len(series)),
        "date_range": [str(series.index[0].date()), str(series.index[-1].date())],
        "arima_order": list(result.arima.order),
        "arima_aic": result.arima.aic,
        "adf_pvalue": result.adf_pvalue,
        "lstm_best_epoch": result.lstm.best_epoch,
        "scores": {m: {k: round(v, 6) for k, v in s.items()}
                   for m, s in result.scores.items()},
        "hybrid_vs_arima_rmse_pct": round(rmse_gain, 4),
    }


def write_summary(all_results: list[dict]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "metrics.json").write_text(
        json.dumps(all_results, indent=2), encoding="utf-8"
    )

    lines = ["# Results summary\n",
             "Metrics are computed on the chronological hold-out test set "
             f"(last {Config.test_fraction:.0%} of each series).\n"]
    for r in all_results:
        lines.append(f"\n## {r['ticker']}\n")
        lines.append(f"- Observations: {r['n_obs']} "
                     f"({r['date_range'][0]} → {r['date_range'][1]})")
        lines.append(f"- ARIMA order: {tuple(r['arima_order'])} "
                     f"(AIC {r['arima_aic']:.1f})")
        lines.append(f"- Hybrid vs ARIMA RMSE: {r['hybrid_vs_arima_rmse_pct']:+.2f}%\n")
        lines.append("| Model | MAE | RMSE | MAPE (%) | Dir. Acc (%) | R² |")
        lines.append("|---|---|---|---|---|---|")
        for model, s in r["scores"].items():
            lines.append(
                f"| {model} | {s['MAE']:.3f} | {s['RMSE']:.3f} | "
                f"{s['MAPE']:.3f} | {s['DirAcc']:.2f} | {s['R2']:.4f} |"
            )
    (RESULTS_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    args = parse_args(argv)
    all_results = []
    for ticker in args.tickers:
        try:
            all_results.append(run_one(ticker, args))
        except Exception as exc:  # keep going across tickers
            print(f"  !! {ticker} failed: {exc}", file=sys.stderr)
    if all_results:
        write_summary(all_results)
        print(f"\nWrote results/metrics.json and results/summary.md")
    return 0 if all_results else 1


if __name__ == "__main__":
    raise SystemExit(main())
