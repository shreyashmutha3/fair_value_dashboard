import numpy as np
import pandas as pd

CAPITAL = 100000
VOL_TARGET = 0.12
TX_COST = 0.0003


def ensemble_regime(lstm_prob, xgb_prob, index):
    combined = 0.6 * lstm_prob + 0.4 * xgb_prob
    s = pd.Series(combined, index=index)

    high = s.quantile(0.7)
    low = s.quantile(0.3)

    regime = pd.Series(0.5, index=index)
    regime[s > high] = 1.0
    regime[s < low] = 0.0

    return regime


def backtest(returns, regime):
    vol = returns.rolling(20).std() * np.sqrt(252)
    position = (VOL_TARGET / vol).clip(0, 1.0) * regime
    position = position.shift(1).fillna(0)

    strat_ret = position * returns - TX_COST * position.diff().abs()
    equity = CAPITAL * (1 + strat_ret).cumprod()

    peak = equity.cummax()
    drawdown = (equity - peak) / peak

    years = (equity.index[-1] - equity.index[0]).days / 365
    cagr = (equity.iloc[-1] / equity.iloc[0])**(1/years) - 1

    return equity, drawdown, cagr
