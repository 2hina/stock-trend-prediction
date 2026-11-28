"""Phase 5-7 - Models, time-aware validation, tuning and evaluation."""
import re

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

import config
from src.features import FEATURE_COLUMNS

BASELINE = "Baseline (majority)"


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def chronological_split(data, test_size=config.TEST_SIZE, horizon=config.HORIZON, feature_cols=None):
    """Oldest rows -> train, newest -> test. `horizon` rows are dropped between them
    because the last training labels look `horizon` days into the test period."""
    cols = feature_cols or FEATURE_COLUMNS
    n_test = int(len(data) * test_size)
    split = len(data) - n_test
    train, test = data.iloc[: split - horizon], data.iloc[split:]
    return train[cols], train["target"], test[cols], test["target"]


def get_cv(n_splits=config.N_SPLITS, horizon=config.HORIZON) -> TimeSeriesSplit:
    """Expanding-window CV; validation fold always lies after its training fold."""
    return TimeSeriesSplit(n_splits=n_splits, gap=horizon)


def get_models(y_train=None) -> dict:
    """Every model is a Pipeline so scaling is fit on training folds only."""
    rs = config.RANDOM_STATE
    spw = 1.0
    if y_train is not None and (y_train == 1).sum() > 0:
        spw = (y_train == 0).sum() / (y_train == 1).sum()   # class-imbalance weight for XGBoost
    scaler = lambda: StandardScaler()
    return {
        BASELINE: Pipeline([("scaler", "passthrough"), ("clf", DummyClassifier(strategy="most_frequent"))]),
        "Logistic Regression": Pipeline([("scaler", scaler()), ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=rs))]),
        "Random Forest": Pipeline([("scaler", "passthrough"), ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=20, class_weight="balanced", random_state=rs, n_jobs=-1))]),
        "XGBoost": Pipeline([("scaler", "passthrough"), ("clf", XGBClassifier(n_estimators=300, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="logloss", random_state=rs))]),
        "SVM": Pipeline([("scaler", scaler()), ("clf", SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=rs))]),
    }


# Small grids on purpose: a big grid on noisy financial data just overfits the CV folds.
PARAM_GRIDS = {
    "Logistic Regression": {"clf__C": [0.01, 0.1, 1, 10]},
    "Random Forest": {"clf__max_depth": [3, 5, 8], "clf__min_samples_leaf": [20, 50]},
    "XGBoost": {"clf__max_depth": [2, 3, 4], "clf__learning_rate": [0.02, 0.05], "clf__n_estimators": [200, 400]},
    "SVM": {"clf__C": [0.5, 1, 5]},
}


def evaluate_model(model, X_test, y_test) -> dict:
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, proba) if y_test.nunique() > 1 else np.nan,
        "confusion_matrix": confusion_matrix(y_test, pred, labels=[0, 1]).tolist(),
    }


def train_and_compare(data, horizon=config.HORIZON, test_size=config.TEST_SIZE,
                      feature_cols=None, tune=True, n_jobs=-1):
    """Tune on TRAIN only (time-series CV), then score once on the untouched hold-out.

    Returns (results_df, fitted_models, (X_train, y_train, X_test, y_test)).
    """
    X_tr, y_tr, X_te, y_te = chronological_split(data, test_size, horizon, feature_cols)
    rows, fitted = [], {}
    for name, pipe in get_models(y_tr).items():
        cv_score, best_params = np.nan, {}
        if tune and name in PARAM_GRIDS:
            gs = GridSearchCV(pipe, PARAM_GRIDS[name], cv=get_cv(horizon=horizon),
                              scoring="roc_auc", n_jobs=n_jobs, refit=True)
            gs.fit(X_tr, y_tr)
            model, cv_score, best_params = gs.best_estimator_, gs.best_score_, gs.best_params_
        else:
            model = pipe.fit(X_tr, y_tr)
        rows.append({"model": name, "cv_roc_auc": cv_score, "best_params": best_params,
                     **evaluate_model(model, X_te, y_te)})
        fitted[name] = model
    return pd.DataFrame(rows), fitted, (X_tr, y_tr, X_te, y_te)


def pick_best_model(results: pd.DataFrame) -> str:
    """Choose by CROSS-VALIDATION score (train period), never by test score."""
    cand = results[results["model"] != BASELINE].dropna(subset=["cv_roc_auc"])
    if cand.empty:
        cand = results[results["model"] != BASELINE]
        return cand.sort_values("roc_auc", ascending=False).iloc[0]["model"]
    return cand.sort_values("cv_roc_auc", ascending=False).iloc[0]["model"]
