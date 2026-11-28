"""Phase 3 - EDA plotting helpers. Each function saves a PNG and returns the figure."""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

import config

sns.set_theme(style="darkgrid")


def _save(fig, name):
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(config.FIGURES / f"{name}.png", dpi=150)
    return fig


def price_and_volume(df, name="price_volume"):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    a1.plot(df.index, df["Close"], label="Close")
    a1.plot(df.index, df["Close"].rolling(50).mean(), label="SMA 50")
    a1.plot(df.index, df["Close"].rolling(200).mean(), label="SMA 200")
    a1.set_title("Price trend"); a1.legend()
    a2.bar(df.index, df["Volume"], width=1.0, color="steelblue"); a2.set_title("Volume")
    return _save(fig, name)


def returns_distribution(df, name="returns_dist"):
    ret = df["Close"].pct_change().dropna()
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(ret, bins=80, kde=True, ax=ax)
    ax.set_title(f"Daily returns (skew={ret.skew():.2f}, kurtosis={ret.kurt():.2f})")
    return _save(fig, name)


def rolling_volatility(df, window=20, name="volatility"):
    vol = df["Close"].pct_change().rolling(window).std() * (252 ** 0.5)
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.plot(vol); ax.set_title(f"{window}-day rolling volatility (annualised)")
    return _save(fig, name)


def drawdown(df, name="drawdown"):
    dd = df["Close"] / df["Close"].cummax() - 1
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.fill_between(dd.index, dd, 0, color="crimson", alpha=0.5)
    ax.set_title(f"Drawdown (max {dd.min():.1%})")
    return _save(fig, name)


def bull_bear_regimes(df, window=200, name="regimes"):
    """Simple regime rule: Close above its 200-day SMA = bullish."""
    sma = df["Close"].rolling(window).mean()
    bull = df["Close"] > sma
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(df["Close"], color="black", lw=1)
    ax.fill_between(df.index, df["Close"].min(), df["Close"].max(), where=bull & sma.notna(),
                    color="green", alpha=0.15, label="Bullish")
    ax.fill_between(df.index, df["Close"].min(), df["Close"].max(), where=~bull & sma.notna(),
                    color="red", alpha=0.15, label="Bearish")
    ax.legend(); ax.set_title("Bullish / bearish regimes (Close vs SMA 200)")
    return _save(fig, name)


def correlation_heatmap(dataset, name="correlation"):
    corr = dataset.drop(columns=["Close"]).corr()
    fig, ax = plt.subplots(figsize=(13, 10))
    sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Feature / target correlation")
    return _save(fig, name)


def class_balance(dataset) -> pd.Series:
    return dataset["target"].value_counts(normalize=True).rename("share")
