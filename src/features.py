"""Phase 4 - Feature engineering.

LEAKAGE RULE: every feature at row t uses only data up to and including day t.
Only rolling/ewm/shift(+k) operations are used - never shift(-k).
Features are scale-free (ratios/returns) so they transfer across stocks and
stay stationary-ish, which matters for non-stationary prices.
"""
import numpy as np
import pandas as pd


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def macd(close: pd.Series, fast=12, slow=26, signal=9):
    line = close.ewm(span=fast, adjust=False).mean() - close.ewm(span=slow, adjust=False).mean()
    sig = line.ewm(span=signal, adjust=False).mean()
    return line, sig, line - sig


def bollinger(close: pd.Series, window=20, n_std=2):
    mid = close.rolling(window).mean()
    std = close.rolling(window).std()
    upper, lower = mid + n_std * std, mid - n_std * std
    pct_b = (close - lower) / (upper - lower)
    width = (upper - lower) / mid
    return pct_b, width


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    close, volume = df["Close"], df["Volume"]
    f = pd.DataFrame(index=df.index)

    # Price-based
    f["ret_1d"] = close.pct_change()
    f["ret_5d"] = close.pct_change(5)                      # "weekly" return
    for k in range(1, 6):
        f[f"ret_lag_{k}"] = f["ret_1d"].shift(k)           # previous-day returns

    # Trend (distance of price from its moving averages)
    f["sma_10_ratio"] = close / close.rolling(10).mean() - 1
    f["sma_20_ratio"] = close / close.rolling(20).mean() - 1
    f["sma_50_ratio"] = close / close.rolling(50).mean() - 1
    f["ema_12_ratio"] = close / close.ewm(span=12, adjust=False).mean() - 1
    f["ema_26_ratio"] = close / close.ewm(span=26, adjust=False).mean() - 1

    # Momentum
    f["rsi_14"] = rsi(close)
    line, sig, hist = macd(close)
    f["macd"], f["macd_signal"], f["macd_hist"] = line / close, sig / close, hist / close

    # Volatility
    f["bb_pct_b"], f["bb_width"] = bollinger(close)
    f["vol_10d"] = f["ret_1d"].rolling(10).std()
    f["vol_20d"] = f["ret_1d"].rolling(20).std()
    f["hl_range"] = (df["High"] - df["Low"]) / close

    # Volume
    f["volume_change"] = volume.pct_change()
    f["volume_ratio_20d"] = volume / volume.rolling(20).mean()

    return f.replace([np.inf, -np.inf], np.nan)


FEATURE_COLUMNS = list(build_features(
    pd.DataFrame({"Open": [1.0] * 60, "High": [1.0] * 60, "Low": [1.0] * 60,
                  "Close": [1.0] * 60, "Volume": [1.0] * 60})).columns)
