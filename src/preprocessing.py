"""Phase 2 - Cleaning & preprocessing."""
import pandas as pd


def clean_ohlcv(df: pd.DataFrame, max_ffill: int = 3):
    """Return (clean_df, report). Only *past* values are used to fill gaps."""
    report = {"rows_in": len(df)}
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()                                   # chronological order
    report["duplicate_dates"] = int(df.index.duplicated().sum())
    df = df[~df.index.duplicated(keep="last")]
    df = df.dropna(how="all")

    report["missing_before"] = int(df.isna().sum().sum())
    # Forward-fill only (never back-fill: that would pull future values into the past).
    df = df.ffill(limit=max_ffill).dropna()

    # Consistency checks (flagged and dropped)
    bad = (
        (df[["Open", "High", "Low", "Close"]] <= 0).any(axis=1)
        | (df["High"] < df[["Open", "Close", "Low"]].max(axis=1))
        | (df["Low"] > df[["Open", "Close", "High"]].min(axis=1))
        | (df["Volume"] < 0)
    )
    report["inconsistent_rows_dropped"] = int(bad.sum())
    df = df[~bad]

    # Anomalies: flag extreme daily moves, keep them (they may be real events).
    ret = df["Close"].pct_change()
    report["extreme_moves_over_20pct"] = int((ret.abs() > 0.20).sum())
    report["zero_volume_days"] = int((df["Volume"] == 0).sum())
    report["rows_out"] = len(df)
    return df, report
