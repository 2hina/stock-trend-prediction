"""Stock Trend Prediction dashboard.  Run:  streamlit run app/streamlit_app.py
(First run `python train.py` so models and artifacts exist.)"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import config
from src.backtest import backtest, make_signals
from src.features import FEATURE_COLUMNS, bollinger, build_features, macd, rsi
from src.modeling import slug

st.set_page_config(page_title="Stock Trend Prediction", page_icon="📈", layout="wide")


# ---------- data access ----------
def available_tickers():
    if not config.ARTIFACTS.exists():
        return []
    return sorted(p.name for p in config.ARTIFACTS.iterdir() if (p / "metrics.json").exists())


@st.cache_data
def load_metrics(t):
    return json.loads((config.ARTIFACTS / t / "metrics.json").read_text())


@st.cache_data
def load_clean(t):
    return pd.read_csv(config.ARTIFACTS / t / "clean.csv", index_col=0, parse_dates=True)


@st.cache_data
def load_preds(t):
    return pd.read_csv(config.ARTIFACTS / t / "predictions.csv", index_col=0, parse_dates=True)


def read_optional(t, name, **kw):
    p = config.ARTIFACTS / t / name
    return pd.read_csv(p, **kw) if p.exists() else None


# ---------- sidebar ----------
tickers = available_tickers()
if not tickers:
    st.error("No trained artifacts found. Run `python train.py` (or `python train.py --demo`) first.")
    st.stop()

st.sidebar.title("📈 Stock Trend ML")
page = st.sidebar.radio("Page", ["Dashboard", "Analytics", "ML", "Backtesting", "Sentiment"])
ticker = st.sidebar.selectbox("Stock", tickers)
metrics, clean, preds = load_metrics(ticker), load_clean(ticker), load_preds(ticker)
d0, d1 = clean.index.min().date(), clean.index.max().date()
rng = st.sidebar.date_input("Date range", (max(d0, (clean.index.max() - pd.DateOffset(years=2)).date()), d1), min_value=d0, max_value=d1)
start, end = (rng if isinstance(rng, (tuple, list)) and len(rng) == 2 else (d0, d1))
view = clean.loc[str(start):str(end)]
st.sidebar.caption(f"Target: will the close be higher after **{metrics['horizon']} trading day(s)**?")
st.sidebar.warning("Educational project, not financial advice. Backtests do not guarantee future performance.")

model_names = [m["model"] for m in metrics["models"]]
best = metrics["best_model"]


def pick_model(key):
    return st.selectbox("Model", model_names, index=model_names.index(best), key=key)


# ---------- pages ----------
if page == "Dashboard":
    st.title(f"{ticker} - Dashboard")
    model = pick_model("dash_model")
    latest = metrics.get("latest")
    c = st.columns(4)
    c[0].metric("Latest close", f"{clean['Close'].iloc[-1]:,.2f}", f"{clean['Close'].pct_change().iloc[-1]:.2%}")
    if latest:
        p = latest["probas"][model]
        c[1].metric("Predicted direction", "UP ▲" if p >= 0.5 else "DOWN ▼")
        c[2].metric("P(UP)", f"{p:.1%}")
        c[3].metric("As of", latest["date"])
    else:
        c[1].info("Latest row has incomplete indicators.")
    if model == "Baseline (majority)":
        st.caption("Baseline always predicts the majority class seen in training - it is the bar other models must beat.")

    st.subheader("Technical indicators (latest)")
    f = build_features(clean).iloc[-1]
    ind = pd.DataFrame({"Indicator": ["RSI(14)", "MACD histogram (% of price)", "Price vs SMA20", "Price vs SMA50", "Bollinger %B", "20-day volatility (daily)", "Volume vs 20-day avg"],
                        "Value": [f.rsi_14, f.macd_hist * 100, f.sma_20_ratio * 100, f.sma_50_ratio * 100, f.bb_pct_b, f.vol_20d * 100, f.volume_ratio_20d]})
    st.dataframe(ind.style.format({"Value": "{:.2f}"}), hide_index=True, use_container_width=True)

    st.subheader("Prediction history (hold-out period)")
    h = preds[["Close", "target", f"proba_{slug(model)}"]].rename(columns={f"proba_{slug(model)}": "P(UP)", "target": "Actual"})
    h["Predicted"] = (h["P(UP)"] >= 0.5).astype(int)
    h["Correct"] = h["Predicted"] == h["Actual"]
    h = h.loc[str(start):str(end)] if len(h.loc[str(start):str(end)]) else h
    st.write(f"Hit rate in selected range: **{h['Correct'].mean():.1%}** over {len(h)} days (1 = UP, 0 = DOWN).")
    st.dataframe(h.sort_index(ascending=False).head(60).style.format({"Close": "{:,.2f}", "P(UP)": "{:.1%}"}), use_container_width=True)

elif page == "Analytics":
    st.title(f"{ticker} - Analytics")
    o = st.multiselect("Overlays", ["SMA 20", "SMA 50", "EMA 12", "Bollinger Bands"], default=["SMA 20", "SMA 50"])
    full = clean
    fig = make_subplots(rows=5, cols=1, shared_xaxes=True, row_heights=[0.4, 0.12, 0.16, 0.16, 0.16], vertical_spacing=0.03,
                        subplot_titles=("Price", "Volume", "RSI (14)", "MACD", "Volatility (20d, annualised)"))
    v = view
    fig.add_trace(go.Candlestick(x=v.index, open=v.Open, high=v.High, low=v.Low, close=v.Close, name="OHLC"), row=1, col=1)
    ma = {"SMA 20": full.Close.rolling(20).mean(), "SMA 50": full.Close.rolling(50).mean(), "EMA 12": full.Close.ewm(span=12, adjust=False).mean()}
    for k in o:
        if k in ma:
            fig.add_trace(go.Scatter(x=v.index, y=ma[k].loc[v.index], name=k, line=dict(width=1.2)), row=1, col=1)
    if "Bollinger Bands" in o:
        mid, sd = full.Close.rolling(20).mean(), full.Close.rolling(20).std()
        for s, nm in [(2, "BB upper"), (-2, "BB lower")]:
            fig.add_trace(go.Scatter(x=v.index, y=(mid + s * sd).loc[v.index], name=nm, line=dict(width=1, dash="dot")), row=1, col=1)
    fig.add_trace(go.Bar(x=v.index, y=v.Volume, name="Volume", marker_color="steelblue"), row=2, col=1)
    fig.add_trace(go.Scatter(x=v.index, y=rsi(full.Close).loc[v.index], name="RSI"), row=3, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="red", row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", row=3, col=1)
    line, sig, hist = macd(full.Close)
    fig.add_trace(go.Scatter(x=v.index, y=line.loc[v.index], name="MACD"), row=4, col=1)
    fig.add_trace(go.Scatter(x=v.index, y=sig.loc[v.index], name="Signal"), row=4, col=1)
    fig.add_trace(go.Bar(x=v.index, y=hist.loc[v.index], name="Histogram"), row=4, col=1)
    vol = full.Close.pct_change().rolling(20).std() * np.sqrt(252)
    fig.add_trace(go.Scatter(x=v.index, y=vol.loc[v.index], name="Volatility"), row=5, col=1)
    fig.update_layout(height=1000, xaxis_rangeslider_visible=False, showlegend=True, margin=dict(t=40))
    st.plotly_chart(fig, use_container_width=True)
    dd = view.Close / view.Close.cummax() - 1
    st.plotly_chart(px.area(dd, title=f"Drawdown (max {dd.min():.1%})").update_layout(showlegend=False), use_container_width=True)

elif page == "ML":
    st.title(f"{ticker} - Model performance")
    m = pd.DataFrame(metrics["models"])
    st.write(f"Train: {metrics['train_period'][0]} → {metrics['train_period'][1]} ({metrics['n_train']} days). "
             f"Hold-out test: {metrics['test_period'][0]} → {metrics['test_period'][1]} ({metrics['n_test']} days). "
             f"UP share in test: {metrics['test_up_share']:.1%}. Best model by cross-validation: **{best}**.")
    cols = ["model", "cv_roc_auc", "accuracy", "precision", "recall", "f1", "roc_auc"]
    st.dataframe(m[cols].style.format({c: "{:.3f}" for c in cols[1:]}, na_rep="-"), hide_index=True, use_container_width=True)
    long = m.melt(id_vars="model", value_vars=["accuracy", "f1", "roc_auc"], var_name="metric")
    st.plotly_chart(px.bar(long, x="model", y="value", color="metric", barmode="group", title="Hold-out metrics (ROC-AUC 0.5 = coin flip)"), use_container_width=True)
    st.info("On daily stock direction, scores close to the baseline / 0.5 AUC are the realistic outcome. Judge models on ROC-AUC and F1, not accuracy alone.")

    model = pick_model("ml_model")
    cm = np.array(m.set_index("model").loc[model, "confusion_matrix"])
    st.plotly_chart(px.imshow(cm, text_auto=True, x=["Pred DOWN", "Pred UP"], y=["Actual DOWN", "Actual UP"], color_continuous_scale="Blues", title=f"Confusion matrix - {model}"), use_container_width=True)

    st.subheader("Feature importance")
    perm = read_optional(ticker, "importance_permutation.csv")
    builtin = read_optional(ticker, "importance_builtin.csv", index_col=0)
    c1, c2 = st.columns(2)
    if perm is not None:
        c1.plotly_chart(px.bar(perm.head(12).iloc[::-1], x="importance", y="feature", error_x="std", orientation="h", title=f"Permutation importance - {best} (drop in AUC)"), use_container_width=True)
    if builtin is not None:
        c2.plotly_chart(px.bar(builtin.head(12).iloc[::-1].reset_index(), x="importance", y="feature", orientation="h", title=f"Built-in importance - {best}"), use_container_width=True)
    shap_png = config.ARTIFACTS / ticker / "shap_summary.png"
    if shap_png.exists():
        st.subheader("SHAP summary (tree model, test period)")
        st.image(str(shap_png))

    st.subheader("Forecasting extension (ARIMA / Prophet / LSTM)")
    fc = read_optional(ticker, "forecasting.csv")
    if fc is not None and len(fc):
        st.dataframe(fc.style.format({c: "{:.3f}" for c in fc.columns[1:]}, na_rep="-"), hide_index=True)
        st.caption("Same test dates, same UP/DOWN question as the classifiers. Deep learning is not automatically better on noisy daily data.")

elif page == "Backtesting":
    st.title(f"{ticker} - Backtesting")
    model = pick_model("bt_model")
    c = st.columns(4)
    capital = c[0].number_input("Initial capital", 1000, 10_000_000, config.INITIAL_CAPITAL, step=1000)
    buy_th = c[1].slider("BUY if P(UP) >", 0.50, 0.70, config.BUY_THRESHOLD, 0.01)
    sell_th = c[2].slider("SELL if P(UP) <", 0.30, 0.50, config.SELL_THRESHOLD, 0.01)
    cost = c[3].number_input("Cost per trade (%)", 0.0, 1.0, config.TRANSACTION_COST * 100, 0.05) / 100
    proba = preds[f"proba_{slug(model)}"]
    daily, bt = backtest(preds["Close"], proba, capital, buy_th, sell_th, cost)
    m = st.columns(5)
    m[0].metric("Final value", f"{bt['final_value']:,.0f}")
    m[1].metric("Total return", f"{bt['total_return']:.1%}", f"{bt['total_return'] - bt['buy_hold_return']:+.1%} vs buy&hold")
    m[2].metric("Max drawdown", f"{bt['max_drawdown']:.1%}")
    m[3].metric("Sharpe ratio", f"{bt['sharpe_ratio']:.2f}")
    m[4].metric("Trades", bt["num_trades"])
    eq = daily[["equity", "buy_hold"]].rename(columns={"equity": "Strategy", "buy_hold": "Buy & hold"})
    st.plotly_chart(px.line(eq, title="Portfolio value").update_layout(legend_title=None), use_container_width=True)
    dd = daily["equity"] / daily["equity"].cummax() - 1
    st.plotly_chart(px.area(dd, title="Strategy drawdown").update_layout(showlegend=False), use_container_width=True)
    sig = make_signals(proba, buy_th, sell_th)
    fig = go.Figure(go.Scatter(x=preds.index, y=preds["Close"], name="Close", line=dict(color="grey")))
    for s, col, sym in [("BUY", "green", "triangle-up"), ("SELL", "red", "triangle-down")]:
        pts = preds[sig == s]
        fig.add_trace(go.Scatter(x=pts.index, y=pts["Close"], mode="markers", name=s, marker=dict(color=col, symbol=sym, size=7)))
    fig.update_layout(title="Trading signals")
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"Long-only, signal at close of day t earns day t+1, {cost:.2%} cost per position change. Days invested: {bt['days_invested_pct']:.0%}. "
               "Ignores slippage, taxes and liquidity. Backtesting does not guarantee future performance. "
               "Changing thresholds while looking at this chart is itself a form of overfitting to the test period.")

else:
    st.title(f"{ticker} - News sentiment")
    news = read_optional(ticker, "news.csv", parse_dates=["date"])
    lift = read_optional(ticker, "sentiment_lift.csv")
    try:
        from src import sentiment
        have_vader = True
    except ImportError:
        have_vader = False
    if news is None:
        st.info(f"No historical headlines for {ticker}. Put a CSV with columns `date, headline` at `data/news/{ticker}.csv` and rerun `python train.py` "
                "to test whether sentiment improves prediction.")
    elif have_vader:
        if ticker == "DEMO":
            st.warning("DEMO headlines are random and unrelated to prices.")
        daily = sentiment.daily_sentiment(news)
        nxt = clean.Close.pct_change().shift(-1).rename("next_day_return")
        j = daily.join(nxt, how="inner").dropna()
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.line(daily["sent_mean"], title="Daily mean sentiment (VADER)"), use_container_width=True)
        if len(j) > 5:
            c2.plotly_chart(px.scatter(j, x="sent_mean", y="next_day_return", trendline="ols", title=f"Sentiment vs next-day return (corr {j['sent_mean'].corr(j['next_day_return']):.2f})"), use_container_width=True)
        sc = news.tail(25).copy()
        sc["sentiment"] = sentiment.score_headlines(sc["headline"]).values
        st.dataframe(sc.sort_values("date", ascending=False), hide_index=True, use_container_width=True)
    if lift is not None:
        st.subheader("Does sentiment improve prediction? (same split, no tuning)")
        st.dataframe(lift.style.format({"accuracy": "{:.3f}", "f1": "{:.3f}", "roc_auc": "{:.3f}"}), hide_index=True)
        st.caption("Small differences are usually noise; only trust a lift that is consistent across models and stocks.")
    if have_vader and st.button("Fetch live Yahoo Finance headlines"):
        heads = sentiment.fetch_live_headlines(ticker)
        if heads:
            live = pd.DataFrame({"headline": heads, "sentiment": sentiment.score_headlines(heads).values})
            st.dataframe(live, hide_index=True, use_container_width=True)
            st.write(f"Average sentiment: **{live['sentiment'].mean():+.2f}**")
        else:
            st.warning("No live headlines available (offline, rate-limited, or not provided for this ticker).")
