import numpy as np
import pandas as pd
import pytest

from src.backtest import backtest, make_signals


def test_backtest_perfect_foresight_beats_buy_hold():
    idx = pd.bdate_range("2023-01-01", periods=60)
    rng = np.random.default_rng(0)
    close = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.01, 60)), index=idx)
    nxt_up = (close.shift(-1) > close).astype(float)
    proba = nxt_up * 0.9 + 0.05             # oracle: 0.95 if tomorrow up else 0.05
    _, m = backtest(close, proba, 1000, 0.55, 0.45, cost=0.0)
    assert m["total_return"] >= m["buy_hold_return"]
    assert m["max_drawdown"] <= 0 and m["num_trades"] >= 1


def test_hold_keeps_previous_position():
    s = make_signals(pd.Series([0.9, 0.5, 0.5, 0.1, 0.5]), 0.55, 0.45)
    assert list(s) == ["BUY", "HOLD", "HOLD", "SELL", "HOLD"]


def test_cost_reduces_return():
    idx = pd.bdate_range("2023-01-01", periods=80)
    close = pd.Series(100 + np.sin(np.arange(80) / 3) * 5, index=idx)
    proba = pd.Series(np.where(np.arange(80) % 2 == 0, 0.9, 0.1), index=idx)
    _, free = backtest(close, proba, 1000, cost=0.0)
    _, costly = backtest(close, proba, 1000, cost=0.01)
    assert costly["final_value"] < free["final_value"]


def test_sentiment_features_have_no_lookahead():
    pytest.importorskip("vaderSentiment")
    from src.sentiment import add_sentiment_features
    idx = pd.bdate_range("2023-01-02", periods=10)
    data = pd.DataFrame({"x": 1.0}, index=idx)
    news = pd.DataFrame({"date": [idx[3]], "headline": ["Shares surge on record profit"]})
    out = add_sentiment_features(data, news, lag=1)
    assert out["sent_count"].iloc[:4].sum() == 0          # not usable on or before its own date
    assert out["sent_count"].iloc[4] == 1 and out["sent_mean"].iloc[4] > 0


def test_streamlit_pages_run():
    pytest.importorskip("streamlit")
    from pathlib import Path
    import config
    if not (config.ARTIFACTS / "DEMO" / "metrics.json").exists():
        pytest.skip("run `python train.py --demo` first")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(Path(config.ROOT) / "app" / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception
    for page in ["Analytics", "ML", "Backtesting", "Sentiment", "Dashboard"]:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, f"{page}: {at.exception}"
