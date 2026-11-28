"""Run the data pipeline: download -> clean -> features + target -> EDA figures.

    python main.py            # real data via yfinance
    python main.py --demo     # offline, synthetic random-walk data (pipeline check only)
"""
import argparse

import config
from src import data_collection as dc
from src import eda, preprocessing as pp
from src.target import build_dataset


def run(demo: bool, horizon: int, make_eda: bool):
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    if not demo:
        dc.download_all()
    for ticker in (["DEMO"] if demo else config.TICKERS):
        raw = dc.make_synthetic() if demo else dc.load_raw(ticker)
        clean, report = pp.clean_ohlcv(raw)
        data = build_dataset(clean, horizon)
        data.to_csv(config.DATA_PROCESSED / f"{ticker}_features_h{horizon}.csv")
        print(f"\n== {ticker} ==\ncleaning: {report}")
        print(f"dataset: {data.shape}, UP share: {data['target'].mean():.1%}")
        if make_eda:
            eda.price_and_volume(clean, f"{ticker}_price_volume")
            eda.returns_distribution(clean, f"{ticker}_returns")
            eda.rolling_volatility(clean, name=f"{ticker}_volatility")
            eda.drawdown(clean, f"{ticker}_drawdown")
            eda.bull_bear_regimes(clean, name=f"{ticker}_regimes")
            eda.correlation_heatmap(data, f"{ticker}_correlation")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--demo", action="store_true")
    p.add_argument("--horizon", type=int, default=config.HORIZON)
    p.add_argument("--no-eda", action="store_true")
    a = p.parse_args()
    run(a.demo, a.horizon, not a.no_eda)
