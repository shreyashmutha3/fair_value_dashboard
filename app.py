# ============================================================
# MACRO-AWARE MARKET INTELLIGENCE DASHBOARD
# GBM + CIR + DL + Regression + Cross-Market + Commodities
# ============================================================

import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

from xgboost import XGBRegressor
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input
from tensorflow.keras.callbacks import EarlyStopping

from statsmodels.tsa.stattools import grangercausalitytests

# ============================================================
# SAFE SCALAR HELPER (VERY IMPORTANT)
# ============================================================

def to_scalar(x):
    return x.item() if isinstance(x, (pd.Series, np.ndarray)) else float(x)

# ============================================================
# STREAMLIT CONFIG
# ============================================================

st.set_page_config(page_title="Macro Market Intelligence", layout="wide")
st.title("🌍 Macro-Aware Market Intelligence System")

# ============================================================
# SYMBOL MAP
# ============================================================

INDEX_MAP = {
    "NIFTY 50": "^NSEI",
    "SENSEX": "^BSESN",
    "S&P 500": "^GSPC",
    "NASDAQ": "^IXIC"
}

COMMODITIES = {
    "Crude Oil": "CL=F",
    "Gold": "GC=F",
    "USD Index": "DX-Y.NYB"
}

# ============================================================
# USER INPUT
# ============================================================

index_name = st.sidebar.selectbox("Select Market", list(INDEX_MAP.keys()))
symbol = INDEX_MAP[index_name]

# ============================================================
# LOAD DATA
# ============================================================

price = yf.download(symbol, start="2010-01-01", auto_adjust=True)["Close"]
returns = price.pct_change().dropna().squeeze()

st.subheader("Market Price")
st.line_chart(price)

# ============================================================
# 1️⃣ GBM MODEL
# ============================================================

mu = to_scalar(returns.mean()) * 252
sigma = to_scalar(returns.std()) * np.sqrt(252)

st.metric("GBM Expected Return (μ)", f"{mu:.2%}")
st.metric("GBM Volatility (σ)", f"{sigma:.2%}")

# ============================================================
# 2️⃣ CIR VOLATILITY REGIME
# ============================================================

vol = returns.rolling(20).std().dropna()
theta = to_scalar(vol.mean())
kappa = 1.5
cir_regime = kappa * (theta - vol)

st.subheader("CIR Volatility Stress Indicator")
st.line_chart(cir_regime)

stress_score = to_scalar((cir_regime < 0).mean())
st.metric("Volatility Stress %", f"{stress_score*100:.1f}%")

# ============================================================
# 3️⃣ REGRESSION BASELINE
# ============================================================

X = np.column_stack([
    returns.shift(1),
    returns.rolling(5).mean(),
    returns.rolling(10).std()
])
y = returns.values

mask = ~np.isnan(X).any(axis=1)
X, y = X[mask], y[mask]

scaler = StandardScaler()
X = scaler.fit_transform(X)

reg = Ridge(alpha=1.0)
reg.fit(X[:-30], y[:-30])
y_pred = reg.predict(X[-30:])

r2 = r2_score(y[-30:], y_pred)
st.metric("Regression R² (recent)", f"{r2:.2f}")

# ============================================================
# 4️⃣ XGBOOST REGRESSOR
# ============================================================

xgb = XGBRegressor(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8
)
xgb.fit(X[:-30], y[:-30])
xgb_pred = xgb.predict(X[-30:])

# ============================================================
# 5️⃣ LSTM REGIME MODEL
# ============================================================

LOOKBACK = 30

def make_seq(data):
    return np.array([data[i-LOOKBACK:i] for i in range(LOOKBACK, len(data))])

seq_X = make_seq(returns.values)
seq_y = (returns.shift(-5) > 0).astype(int).iloc[LOOKBACK:-5].values
seq_X = seq_X[:len(seq_y)]

model = Sequential([
    Input(shape=(LOOKBACK, 1)),
    LSTM(32),
    Dense(1, activation="sigmoid")
])

model.compile(optimizer="adam", loss="binary_crossentropy")
model.fit(
    seq_X[..., None],
    seq_y,
    epochs=10,
    batch_size=32,
    verbose=0,
    callbacks=[EarlyStopping(patience=3)]
)

dl_prob = to_scalar(model.predict(seq_X[..., None], verbose=0)[-1])
st.metric("DL Bullish Probability", f"{dl_prob:.2%}")

# ============================================================
# 6️⃣ CROSS-MARKET CORRELATION
# ============================================================

st.subheader("Cross-Market Correlation")

base_returns = returns
corr_data = {}

for name, sym in INDEX_MAP.items():
    p = yf.download(sym, start="2015-01-01", auto_adjust=True)["Close"]
    r = p.pct_change().dropna().squeeze()

    aligned = pd.concat([base_returns, r], axis=1).dropna()
    if aligned.shape[1] == 2:
        corr_data[name] = aligned.iloc[:, 0].corr(aligned.iloc[:, 1])

corr_series = pd.Series(corr_data)
st.bar_chart(corr_series)

# ============================================================
# 7️⃣ COMMODITY SPILLOVER IMPACT
# ============================================================

st.subheader("Commodity Spillover Impact")

comm_corr = {}

for name, sym in COMMODITIES.items():
    p = yf.download(sym, start="2015-01-01", auto_adjust=True)["Close"]
    cr = p.pct_change().dropna().squeeze()

    aligned = pd.concat([base_returns, cr], axis=1).dropna()
    if aligned.shape[1] == 2:
        comm_corr[name] = aligned.iloc[:, 0].corr(aligned.iloc[:, 1])

comm_series = pd.Series(comm_corr)
st.bar_chart(comm_series)

# ============================================================
# 8️⃣ GLOBAL MARKET IMPACT SCORE
# ============================================================

impact_components = (
    list(np.abs(corr_series.dropna().values)) +
    list(np.abs(comm_series.dropna().values))
)

market_impact_score = to_scalar(np.mean(impact_components)) if impact_components else 0.0
st.metric("🌐 Global Market Impact Score", f"{market_impact_score:.2f}")

# ============================================================
# 9️⃣ MARKET LEADERSHIP (GRANGER CAUSALITY)
# ============================================================

st.subheader("🧠 Market Leadership (Granger Causality)")

leadership = {}

for name, sym in INDEX_MAP.items():
    if sym == symbol:
        continue

    p = yf.download(sym, start="2015-01-01", auto_adjust=True)["Close"]
    r = p.pct_change().dropna().squeeze()

    aligned = pd.concat([base_returns, r], axis=1).dropna()
    aligned.columns = ["base", "other"]

    try:
        test = grangercausalitytests(
            aligned[["other", "base"]],
            maxlag=5,
            verbose=False
        )
        leadership[name] = test[1][0]["ssr_ftest"][1]
    except:
        continue

st.dataframe(pd.Series(leadership).sort_values().rename("p-value"))

# ============================================================
# 🔁 ROLLING CROSS-MARKET SPILLOVER
# ============================================================

st.subheader("📊 Rolling Cross-Market Spillover (90-Day)")

ROLL = 90
rolling_corr = {}

for name, sym in INDEX_MAP.items():
    if sym == symbol:
        continue

    p = yf.download(sym, start="2015-01-01", auto_adjust=True)["Close"]
    r = p.pct_change().dropna().squeeze()

    aligned = pd.concat([base_returns, r], axis=1).dropna()
    rolling_corr[name] = aligned.iloc[:, 0].rolling(ROLL).corr(aligned.iloc[:, 1])

st.line_chart(pd.DataFrame(rolling_corr))

# ============================================================
# 🚨 REAL-TIME MARKET PRESSURE
# ============================================================

recent_vol = to_scalar(returns.rolling(20).std().iloc[-1])
recent_return = to_scalar(returns.iloc[-5:].mean())

pressure = (
    0.4 * abs(recent_vol / to_scalar(returns.std())) +
    0.3 * market_impact_score +
    0.3 * abs(recent_return)
)

st.subheader("🚨 Real-Time Market Pressure")

if pressure > 1.2:
    st.error("High Stress / Risk-Off")
elif pressure > 0.7:
    st.warning("Moderate Risk")
else:
    st.success("Low Stress / Stable")

st.metric("Pressure Score", f"{pressure:.2f}")

# ============================================================
# 🔚 FINAL MARKET REGIME SCORE
# ============================================================

regime_score = (
    0.3 * np.tanh(mu) +
    0.2 * (1 - stress_score) +
    0.2 * dl_prob +
    0.2 * r2 +
    0.1 * np.sign(xgb_pred.mean())
)

st.subheader("📊 Final Market Regime")

if regime_score > 0.5:
    st.success("🟢 Bullish Regime")
elif regime_score < -0.3:
    st.error("🔴 Bearish Regime")
else:
    st.warning("🟡 Neutral / Range-Bound")

st.metric("Regime Strength Score", f"{regime_score:.2f}")
