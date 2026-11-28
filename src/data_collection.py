"""Phase 1 - Data collection (yfinance).

Limitations to mention in interviews:
* Yahoo data is unofficial and can have gaps or silent revisions.
* auto_adjust=True back-adjusts for splits and dividends, so historical
  prices will differ slightly from what was quoted on the day.
* Free data has no bid/ask, no intraday detail, no survivorship-bias fix.
"""
import numpy as np
import pandas as pd

import config

OHLCV = ["Open", "High", "Low", "Close", "Volume"]


def download_ticker(ticker: str, start=config.START_DATE, end=config.END_DATE) -> pd.DataFrame:
    import yfinance as yf  # imported here so offline/demo mode works without it

    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(f"No data returned for {ticker}")
    if isinstance(df.columns, pd.MultiIndex):  # newer yfinance returns (field, ticker)
        df.columns = df.columns.get_level_values(0)
    return df[OHLCV]


def download_all(tickers=config.TICKERS) -> None:
    config.DATA_RAW.mkdir(parents=True, exist_ok=True)
    for t in tickers:
        df = download_ticker(t)
        df.to_csv(config.DATA_RAW / f"{t}.csv")
        print(f"[download] {t}: {len(df)} rows ({df.index.min().date()} -> {df.index.max().date()})")


def load_raw(ticker: str) -> pd.DataFrame:
    path = config.DATA_RAW / f"{ticker}.csv"
    return pd.read_csv(path, index_col=0, parse_dates=True)


def make_synthetic(n_days: int = 1500, seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Random-walk OHLCV for offline demos and unit tests. NOT real market data."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2019-01-01", periods=n_days)
    close = 1000 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, n_days)))
    open_ = close * (1 + rng.normal(0, 0.004, n_days))
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.01, n_days))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.01, n_days))
    volume = rng.integers(1_000_000, 5_000_000, n_days)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume}, index=idx)


def get_raw(ticker: str, refresh: bool = False) -> pd.DataFrame:
    """Load cached CSV, or download (and cache) if missing / refresh requested."""
    path = config.DATA_RAW / f"{ticker}.csv"
    if refresh or not path.exists():
        config.DATA_RAW.mkdir(parents=True, exist_ok=True)
        download_ticker(ticker).to_csv(path)
        print(f"[download] {ticker} saved")
    return load_raw(ticker)
