"""Phase 9 - Optional time-series forecasting extension (ARIMA, Prophet, LSTM).

Every forecaster is converted to the same task as the classifiers: "will the close
after `horizon` days be higher than today's close?", scored on the SAME test dates.
Lesson to report honestly: these models forecast levels/returns, so on noisy daily
data they usually match the classifiers or the baseline - not beat them.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

import config
from src.features import FEATURE_COLUMNS


def _score(name, y_true, scores) -> dict:
    pred = (np.asarray(scores) > 0).astype(int)
    auc = roc_auc_score(y_true, scores) if len(set(y_true)) > 1 else np.nan
    return {"model": name, "accuracy": accuracy_score(y_true, pred),
            "f1": f1_score(y_true, pred, zero_division=0), "roc_auc": auc}


def arima_scores(close: pd.Series, test_index, horizon=1, order=(1, 0, 1)) -> pd.Series:
    """Rolling one-step ARIMA on log returns. State is updated with each newly
    observed return (no refit), so a forecast never sees tomorrow."""
    from statsmodels.tsa.arima.model import ARIMA

    r = np.log(close).diff().dropna()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = ARIMA(r.loc[: test_index[0]].values, order=order).fit()
        out = []
        for t in test_index:
            out.append(float(np.sum(res.forecast(horizon))))
            pos = r.index.get_loc(t)
            if pos + 1 < len(r):
                res = res.append([r.iloc[pos + 1]], refit=False)
    return pd.Series(out, index=test_index)


def prophet_scores(close: pd.Series, test_index, horizon=1) -> pd.Series:
    """Prophet fit on the training period only; forecast level h days after t minus close at t."""
    from prophet import Prophet  # optional dependency

    train = close.loc[: test_index[0]].iloc[:-1]
    m = Prophet(daily_seasonality=False)
    m.fit(pd.DataFrame({"ds": train.index, "y": train.values}))
    future = close.index[close.index >= test_index[0]]
    yhat = m.predict(pd.DataFrame({"ds": future})).set_index("ds")["yhat"]
    pos = {d: i for i, d in enumerate(close.index)}
    out = []
    for t in test_index:
        t_h = close.index[min(pos[t] + horizon, len(close) - 1)]
        out.append(float(yhat.loc[t_h] - close.loc[t]))
    return pd.Series(out, index=test_index)


def lstm_scores(data: pd.DataFrame, test_index, seq_len=20, epochs=40, seed=config.RANDOM_STATE) -> pd.Series:
    """Small LSTM on windows of the engineered features (PyTorch, optional dependency).
    Scaler and weights are fit on rows before the test period only. Output = logit of P(UP)."""
    import torch
    from torch import nn
    from sklearn.preprocessing import StandardScaler

    torch.manual_seed(seed); np.random.seed(seed)
    n_train = data.index.get_loc(test_index[0])
    scaler = StandardScaler().fit(data[FEATURE_COLUMNS].iloc[:n_train])
    A = scaler.transform(data[FEATURE_COLUMNS]).astype("float32")
    y = data["target"].values.astype("float32")

    def windows(pos):
        return np.stack([A[p - seq_len + 1: p + 1] for p in pos])

    tr_pos = np.arange(seq_len - 1, n_train)
    te_pos = np.array([data.index.get_loc(t) for t in test_index])
    Xtr, ytr = torch.tensor(windows(tr_pos)), torch.tensor(y[tr_pos])
    Xte = torch.tensor(windows(te_pos))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(A.shape[1], 32, batch_first=True)
            self.drop, self.fc = nn.Dropout(0.3), nn.Linear(32, 1)
        def forward(self, x):
            return self.fc(self.drop(self.lstm(x)[0][:, -1])).squeeze(-1)

    net, loss_fn = Net(), nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(epochs):
        net.train()
        for i in torch.randperm(len(Xtr)).split(64):
            opt.zero_grad(); loss_fn(net(Xtr[i]), ytr[i]).backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return pd.Series(net(Xte).numpy(), index=test_index)


def compare_forecasters(close, data, test_index, horizon=1, prophet=False, lstm=False) -> pd.DataFrame:
    y = data.loc[test_index, "target"].values
    rows = [_score("ARIMA(1,0,1)", y, arima_scores(close, test_index, horizon).values)]
    for flag, name, fn in [(prophet, "Prophet", lambda: prophet_scores(close, test_index, horizon)),
                           (lstm, "LSTM", lambda: lstm_scores(data, test_index))]:
        if flag:
            try:
                rows.append(_score(name, y, fn().values))
            except ImportError as e:
                print(f"[forecasting] {name} skipped (missing dependency): {e}")
    return pd.DataFrame(rows)
