import numpy as np
import pandas as pd
import pytest

from src.data_collection import make_synthetic
from src.features import build_features, FEATURE_COLUMNS
from src.modeling import chronological_split, get_models, evaluate_model
from src.preprocessing import clean_ohlcv
from src.target import build_dataset, make_target


@pytest.fixture(scope="module")
def df():
    return make_synthetic(600)


def test_features_ignore_the_future(df):
    """Features on day t must be identical whether or not later data exists."""
    full = build_features(df)
    cut = 400
    partial = build_features(df.iloc[: cut + 1])
    pd.testing.assert_series_equal(full.iloc[cut], partial.iloc[cut], check_names=False)


def test_target_tail_is_unlabeled_not_zero(df):
    t = make_target(df["Close"], horizon=3)
    assert t.iloc[-3:].isna().all()
    assert t.iloc[:-3].notna().all()


def test_target_matches_definition(df):
    t = make_target(df["Close"], 1).dropna()
    expected = (df["Close"].shift(-1) > df["Close"]).loc[t.index].astype(float)
    assert (t == expected).all()


def test_cleaning_sorts_and_dedupes(df):
    messy = pd.concat([df.iloc[::-1], df.iloc[:5]])
    clean, rep = clean_ohlcv(messy)
    assert clean.index.is_monotonic_increasing and not clean.index.duplicated().any()
    assert rep["duplicate_dates"] == 5


def test_split_is_chronological_with_gap(df):
    data = build_dataset(df, 1)
    Xtr, ytr, Xte, yte = chronological_split(data, 0.2, 1)
    assert Xtr.index.max() < Xte.index.min()
    assert list(Xtr.columns) == FEATURE_COLUMNS


def test_models_fit_and_evaluate(df):
    data = build_dataset(df, 1)
    Xtr, ytr, Xte, yte = chronological_split(data)
    for name, m in get_models(ytr).items():
        m.fit(Xtr, ytr)
        assert "accuracy" in evaluate_model(m, Xte, yte)
