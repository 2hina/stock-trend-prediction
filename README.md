# Stock Market Trend Prediction & Analysis System

An end-to-end machine-learning project that classifies whether a stock's close will be **UP or DOWN** after a configurable horizon (next day, 3 days, next week), then explains, backtests and serves the predictions in a Streamlit dashboard.

It deliberately predicts **direction, not price**, and it is built to be honest: chronological validation, a majority-class baseline, no leakage, and no tuning on the test set. If the models barely beat chance, the project reports that.

**Live Demo: ** https://stock-trend-prediction-analysis.streamlit.app

> Educational/research project - not financial advice. Backtest results do not guarantee future performance.

![Architecture](docs/architecture.svg)

## Problem statement and objectives

Can historical OHLCV data and engineered technical indicators classify a stock's likely short-term direction better than a naive baseline?

1. Build a reproducible pipeline: collect, clean, engineer features, label.
2. Compare Logistic Regression, Random Forest, XGBoost and SVM against a baseline using time-aware validation.
3. Explain predictions (feature importance, permutation importance, SHAP).
4. Extend with time-series forecasters (ARIMA, Prophet, LSTM) and news sentiment.
5. Backtest BUY / HOLD / SELL signals with costs and report risk metrics.
6. Deliver an interactive Streamlit application.

## Dataset

- **Source:** Yahoo Finance via `yfinance` (daily OHLCV, 2018 to today, default NSE tickers RELIANCE.NS, TCS.NS, INFY.NS, HDFCBANK.NS; edit `config.py`).
- **Adjustment:** `auto_adjust=True` back-adjusts for splits and dividends.
- **Limitations:** unofficial source, occasional gaps or revisions, no intraday data, survivorship bias in ticker choice.

## Methodology

| Step | What is done | Why |
|---|---|---|
| Target | `1` if `Close[t+h] > Close[t]` else `0`; last `h` rows left unlabeled and dropped | Avoids fake DOWN labels and look-ahead |
| Cleaning | Sort, dedupe dates, forward-fill (max 3 days), OHLC consistency checks, flag >20% moves | Back-fill would leak the future |
| Features | Returns (1d, 5d, 5 lags), SMA/EMA distance, RSI, MACD, Bollinger %B/width, rolling volatility, volume change/ratio | Scale-free ratios suit non-stationary prices |
| Leakage control | Features use data up to day *t* only; unit test removes future rows and checks features are unchanged | Core ML correctness |
| Split | Last 20% of the timeline is the hold-out, with an *h*-day gap; no random split | Future never influences training |
| Scaling | `StandardScaler` inside each Pipeline (fit on training folds only) | No scaler leakage |
| Imbalance | `class_weight="balanced"`, XGBoost `scale_pos_weight`; reported via F1/AUC, not just accuracy | Accuracy misleads on skewed classes |
| Tuning | `GridSearchCV` with expanding-window `TimeSeriesSplit` on the **training** period; best model picked by CV score | Test set stays untouched |
| Reproducibility | Fixed seeds, pinned config, deterministic pipeline | Same inputs, same results |

**Models:** Majority-class baseline, Logistic Regression, Random Forest, XGBoost, SVM (RBF).
**Metrics:** accuracy, precision, recall, F1, ROC-AUC, confusion matrix.

## Backtesting

Long-only strategy using model probabilities. At the close of day *t*: `P(UP) > 0.55` BUY (go invested), `P(UP) < 0.45` SELL (go to cash), otherwise HOLD. The position earns day *t+1* return; a 0.1% cost is charged per position change. Reported: initial capital, final value, total return, max drawdown, Sharpe ratio (annualised, rf = 0), number of trades, and the buy-and-hold benchmark. Ignores slippage, taxes and liquidity.

## Explainability

Built-in importance, **permutation importance** (drop in ROC-AUC on the hold-out, works for any model) and a **SHAP** summary for tree models. Treat importances as descriptions of the model, not proof of causal market drivers.

## Extensions

- **Forecasting:** ARIMA (rolling one-step on log returns, no refit leakage), optional Prophet and LSTM (PyTorch), all converted to the same UP/DOWN task on the same test dates. Expect no automatic advantage for deep learning.
- **Sentiment:** VADER with a finance lexicon over headlines in `data/news/{TICKER}.csv` (`date,headline`). Headlines are usable only from the first trading day *after* their date (conservative, avoids look-ahead). `train.py` runs a with/without-sentiment A/B on identical splits. The Streamlit page also fetches live Yahoo headlines.

## Project structure

```
config.py                tickers, dates, horizon, thresholds
main.py                  download -> clean -> features -> EDA figures
train.py                 train, tune, evaluate, explain, forecast, backtest, save artifacts
app/streamlit_app.py     dashboard (Dashboard, Analytics, ML, Backtesting, Sentiment)
src/data_collection.py   yfinance + synthetic demo data
src/preprocessing.py     cleaning and checks
src/features.py          technical indicators (leakage-safe)
src/target.py            label + dataset builder
src/eda.py               EDA plots
src/modeling.py          split, CV, models, grids, evaluation
src/explain.py           importance + SHAP
src/forecasting.py       ARIMA / Prophet / LSTM
src/sentiment.py         VADER sentiment + leakage-safe features
src/backtest.py          signals, portfolio simulation, risk metrics
notebooks/               01 EDA + features, 02 modeling + backtest
tests/                   leakage, split, backtest, sentiment, app smoke tests
docs/                    architecture diagram, screenshots
```

## Installation and usage

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python main.py                  # download data, clean, build features, save EDA figures
python train.py                 # train all models for every ticker, write artifacts + reports/results.md
streamlit run app/streamlit_app.py

pytest                          # leakage / backtest / app tests
python train.py --demo          # offline synthetic data (pipeline check only; results are meaningless)
python train.py --tickers TCS.NS --horizon 5      # one stock, weekly horizon
python train.py --prophet --lstm                  # optional forecasters (pip install prophet torch)
```

## Results

Run `python train.py` on real data, then paste the generated tables from `reports/results.md` here, plus screenshots from `docs/screenshots/`.

| Ticker | Best model (by CV) | Test ROC-AUC | Test F1 | Beats baseline? | Backtest return vs buy & hold |
|---|---|---|---|---|---|
| _fill in_ | | | | | |

## Key findings and limitations

Fill in after your real runs. Guidance for an honest write-up:

- Daily stock direction is close to a coin flip; ROC-AUC of 0.50 to 0.56 is a realistic range. Do not tune until the number looks impressive.
- Compare every model with the majority-class baseline; accuracy near the UP share means the model learned nothing.
- Check consistency across tickers and horizons before claiming any edge.
- Markets are non-stationary: a pattern from 2019 to 2023 may not persist.
- Backtests ignore slippage, taxes and liquidity, and picking thresholds by looking at the test period overfits it.
- Sentiment lift and LSTM gains are usually within noise; report them as such.

## Future improvements

Walk-forward retraining, a cross-sectional model across many stocks, market-wide features (index, VIX, sector), probability calibration, position sizing, transaction-cost sensitivity analysis, FinBERT sentiment, and model monitoring for drift.
