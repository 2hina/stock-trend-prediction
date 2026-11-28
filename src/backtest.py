"""Phase 11 - Simple long-only backtest driven by model probabilities.

Rules (decided at the close of day t, earned over day t+1):
  P(UP) > buy_th   -> BUY  (go/stay fully invested)
  P(UP) < sell_th  -> SELL (go to cash)
  otherwise        -> HOLD (keep previous position)
A cost is charged on every position change. Past performance does not guarantee
future results; this ignores slippage, taxes, liquidity and position sizing.
"""
import numpy as np
import pandas as pd

import config


def make_signals(proba: pd.Series, buy_th=config.BUY_THRESHOLD, sell_th=config.SELL_THRESHOLD) -> pd.Series:
    sig = pd.Series("HOLD", index=proba.index)
    sig[proba > buy_th] = "BUY"
    sig[proba < sell_th] = "SELL"
    return sig


def backtest(close: pd.Series, proba: pd.Series, initial_capital=config.INITIAL_CAPITAL,
             buy_th=config.BUY_THRESHOLD, sell_th=config.SELL_THRESHOLD, cost=config.TRANSACTION_COST):
    """Returns (daily_df, metrics_dict). daily_df has signal, position, equity, buy_hold."""
    idx = proba.index
    px = close.loc[idx]
    signal = make_signals(proba, buy_th, sell_th)

    pos, cur = [], 0
    for s in signal:
        cur = 1 if s == "BUY" else 0 if s == "SELL" else cur
        pos.append(cur)
    pos = pd.Series(pos, index=idx)

    next_ret = px.pct_change().shift(-1)
    valid = next_ret.notna()                         # last day has no next-day return
    pos, signal, next_ret, px = pos[valid], signal[valid], next_ret[valid], px[valid]

    turnover = pos.diff().abs().fillna(pos.abs())    # entering from cash on day 1 counts as a trade
    strat_ret = pos * next_ret - cost * turnover
    equity = initial_capital * (1 + strat_ret).cumprod()
    buy_hold = initial_capital * (1 + next_ret).cumprod()

    def max_dd(e):
        return float((e / e.cummax() - 1).min())

    std = strat_ret.std()
    sharpe = float(strat_ret.mean() / std * np.sqrt(252)) if std > 0 else 0.0
    bh_std = next_ret.std()
    metrics = {
        "initial_capital": float(initial_capital),
        "final_value": float(equity.iloc[-1]),
        "total_return": float(equity.iloc[-1] / initial_capital - 1),
        "max_drawdown": max_dd(equity),
        "sharpe_ratio": sharpe,
        "num_trades": int(turnover.sum()),
        "buy_hold_final_value": float(buy_hold.iloc[-1]),
        "buy_hold_return": float(buy_hold.iloc[-1] / initial_capital - 1),
        "buy_hold_max_drawdown": max_dd(buy_hold),
        "buy_hold_sharpe": float(next_ret.mean() / bh_std * np.sqrt(252)) if bh_std > 0 else 0.0,
        "days_invested_pct": float(pos.mean()),
    }
    daily = pd.DataFrame({"close": px, "signal": signal, "position": pos, "equity": equity, "buy_hold": buy_hold})
    return daily, metrics
