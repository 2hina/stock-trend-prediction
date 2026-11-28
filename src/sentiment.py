"""Phase 10 - News sentiment (VADER + finance lexicon boost).

Why no history in the app by default: free APIs only give *recent* headlines. To test
whether sentiment helps you need historical headlines with dates; put them in
data/news/{TICKER}.csv (columns: date, headline) - e.g. from a Kaggle financial-news set.

Leakage guard: a headline dated day d is only usable from the first trading day
STRICTLY AFTER d (lag=1), because we only know the date, not whether it came
before or after the market close.
"""
import numpy as np
import pandas as pd

import config

FINANCE_LEXICON = {
    "surge": 2.5, "surges": 2.5, "rally": 2.2, "rallies": 2.2, "beat": 1.8, "beats": 1.8,
    "upgrade": 2.0, "upgraded": 2.0, "record": 1.5, "profit": 1.8, "growth": 1.6, "bullish": 2.2,
    "plunge": -2.8, "plunges": -2.8, "slump": -2.4, "miss": -1.8, "misses": -1.8, "downgrade": -2.0,
    "downgraded": -2.0, "loss": -1.8, "losses": -1.8, "fraud": -3.0, "probe": -1.8, "bearish": -2.2,
    "lawsuit": -2.0, "layoffs": -2.0, "default": -2.5, "recall": -1.8,
}


def _analyzer():
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    a = SentimentIntensityAnalyzer()
    a.lexicon.update(FINANCE_LEXICON)
    return a


def score_headlines(headlines) -> pd.Series:
    """VADER compound score in [-1, 1] per headline."""
    a = _analyzer()
    return pd.Series([a.polarity_scores(str(h))["compound"] for h in headlines], dtype=float)


def load_news(ticker: str) -> pd.DataFrame | None:
    path = config.NEWS / f"{ticker}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=["date"])
    return df.dropna(subset=["date", "headline"])


def daily_sentiment(news: pd.DataFrame) -> pd.DataFrame:
    n = news.copy()
    n["score"] = score_headlines(n["headline"]).values
    n["day"] = pd.to_datetime(n["date"]).dt.normalize()
    return n.groupby("day")["score"].agg(sent_mean="mean", sent_count="count")


SENT_COLUMNS = ["sent_mean", "sent_3d", "sent_count"]


def add_sentiment_features(data: pd.DataFrame, news: pd.DataFrame, lag: int = 1) -> pd.DataFrame:
    """Attach sentiment features to the feature table without look-ahead."""
    daily = daily_sentiment(news)
    dates = data.index.values
    side = "right" if lag >= 1 else "left"
    assigned = np.searchsorted(dates, daily.index.values, side=side)   # first usable trading day
    ok = assigned < len(dates)
    d = daily.iloc[np.where(ok)[0]].copy()
    d["trade_day"] = dates[assigned[ok]]
    agg = d.groupby("trade_day").apply(
        lambda g: pd.Series({"sent_mean": np.average(g["sent_mean"], weights=g["sent_count"]),
                             "sent_count": g["sent_count"].sum()}), include_groups=False)
    out = data.copy()
    out["sent_mean"] = agg["sent_mean"].reindex(out.index).fillna(0.0)
    out["sent_count"] = agg["sent_count"].reindex(out.index).fillna(0.0)
    out["sent_3d"] = out["sent_mean"].rolling(3, min_periods=1).mean()
    return out


def evaluate_sentiment_lift(data, news, horizon=config.HORIZON, lag=1,
                            models=("Logistic Regression", "XGBoost")) -> pd.DataFrame:
    """Same models, same split, with vs without sentiment features (no tuning, for a fair A/B)."""
    from src.features import FEATURE_COLUMNS
    from src.modeling import train_and_compare

    data_s = add_sentiment_features(data, news, lag)
    rows = []
    for label, cols in [("price features only", FEATURE_COLUMNS), ("+ sentiment", FEATURE_COLUMNS + SENT_COLUMNS)]:
        res, _, _ = train_and_compare(data_s, horizon, feature_cols=cols, tune=False, n_jobs=1)
        res = res[res["model"].isin(models)][["model", "accuracy", "f1", "roc_auc"]].copy()
        res.insert(0, "feature_set", label)
        rows.append(res)
    return pd.concat(rows, ignore_index=True)


def fetch_live_headlines(ticker: str, limit: int = 15) -> list[str]:
    """Recent headlines from Yahoo Finance (needs internet; schema varies by yfinance version)."""
    try:
        import yfinance as yf
        items = yf.Ticker(ticker).news or []
    except Exception:
        return []
    titles = []
    for it in items[:limit]:
        t = it.get("title") or (it.get("content") or {}).get("title")
        if t:
            titles.append(t)
    return titles


def make_synthetic_headlines(index: pd.DatetimeIndex, seed=config.RANDOM_STATE) -> pd.DataFrame:
    """Random headlines UNRELATED to prices - only for demo mode / tests."""
    rng = np.random.default_rng(seed)
    pos = ["Company posts record profit and growth", "Analysts upgrade stock after earnings beat", "Shares surge on strong demand"]
    neg = ["Company hit by lawsuit and fraud probe", "Analysts downgrade stock after earnings miss", "Shares plunge on weak outlook"]
    days = rng.choice(index, size=len(index) // 2, replace=False)
    rows = [(d, rng.choice(pos if rng.random() > 0.5 else neg)) for d in days]
    return pd.DataFrame(rows, columns=["date", "headline"]).sort_values("date").reset_index(drop=True)
