"""Phase 1/3 - Target creation and dataset assembly."""
import numpy as np
import pandas as pd

from src.features import build_features


def make_target(close: pd.Series, horizon: int = 1) -> pd.Series:
    """1 if Close[t+horizon] > Close[t] else 0.

    The last `horizon` rows have no future price. They stay NaN - NOT 0 -
    otherwise the model would be trained on fake 'DOWN' labels.
    """
    future = close.shift(-horizon)
    target = (future > close).astype(float)
    target[future.isna()] = np.nan
    return target.rename("target")


def build_dataset(df: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """ML-ready table: features + target (+ Close for later backtesting)."""
    data = build_features(df)
    data["Close"] = df["Close"]
    data["target"] = make_target(df["Close"], horizon)
    data = data.dropna()                     # drops indicator warm-up rows and unlabeled tail
    data["target"] = data["target"].astype(int)
    return data
