"""Data acquisition with a local CSV cache.

The first run downloads adjusted OHLCV data from Yahoo Finance via ``yfinance``
and caches it under ``data/``. Subsequent runs (and machines without internet)
read the cache, so the whole pipeline is fully reproducible offline once the
data has been fetched at least once.
"""
from __future__ import annotations

import warnings

import pandas as pd

from .config import Config, DATA_DIR


def _cache_path(cfg: Config):
    safe = cfg.ticker.replace("^", "").replace(".", "_")
    return DATA_DIR / f"{safe}_{cfg.start}_{cfg.end}.csv"


def download(cfg: Config, force: bool = False) -> pd.DataFrame:
    """Return a clean OHLCV DataFrame indexed by date.

    Parameters
    ----------
    cfg : Config
        Run configuration (ticker + date range).
    force : bool
        Re-download even if a cache file already exists.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = _cache_path(cfg)

    if path.exists() and not force:
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        if len(df) > 0:
            return df

    import yfinance as yf  # imported lazily so offline runs never need it

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = yf.download(
            cfg.ticker,
            start=cfg.start,
            end=cfg.end,
            progress=False,
            auto_adjust=True,
        )

    if raw is None or len(raw) == 0:
        raise RuntimeError(
            f"No data returned for {cfg.ticker}. Check the symbol / internet "
            f"connection, or supply a cached CSV at {path}."
        )

    # yfinance returns a MultiIndex (field, ticker) for single symbols too;
    # flatten it to plain field names.
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    raw.index.name = "Date"
    raw.to_csv(path)
    return raw


def get_price_series(cfg: Config, force: bool = False) -> pd.Series:
    """Return the cleaned univariate price series used for modelling.

    Cleaning steps (Week-2 "tricks for cleaning stock data"):
      * keep the configured price column (default adjusted Close);
      * forward-fill then back-fill occasional gaps from market holidays;
      * drop any exact-duplicate index dates.
    """
    df = download(cfg, force=force)
    if cfg.price_column not in df.columns:
        raise KeyError(
            f"'{cfg.price_column}' not in columns {list(df.columns)}"
        )

    s = df[cfg.price_column].astype(float)
    s = s[~s.index.duplicated(keep="last")]
    s = s.ffill().bfill()
    s.name = f"{cfg.ticker}_{cfg.price_column}"
    return s
