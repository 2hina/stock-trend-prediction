"""Central configuration. Change values here, not inside the modules."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "reports" / "figures"

# NSE tickers (yfinance suffix .NS). Swap for any Yahoo Finance symbol.
TICKERS = ["RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS"]
START_DATE = "2018-01-01"
END_DATE = None            # None = today

HORIZON = 1                # days ahead: 1 = next-day, 3 = 3-day, 5 = next-week
TEST_SIZE = 0.2            # last 20% of the timeline is the final hold-out
N_SPLITS = 5               # TimeSeriesSplit folds for CV
RANDOM_STATE = 42

ARTIFACTS = ROOT / "artifacts"      # trained models, metrics, predictions (per ticker)
NEWS = ROOT / "data" / "news"       # optional: {TICKER}.csv with columns date, headline

# Backtesting defaults
INITIAL_CAPITAL = 100_000
BUY_THRESHOLD = 0.55       # P(UP) above this -> BUY
SELL_THRESHOLD = 0.45      # P(UP) below this -> SELL (exit to cash)
TRANSACTION_COST = 0.001   # 0.1% per position change
