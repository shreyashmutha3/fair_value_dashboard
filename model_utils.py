import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from xgboost import XGBClassifier

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping

LOOKBACK = 40
HORIZON = 30


def prepare_features(returns):
    df = pd.DataFrame({
        "ret": returns,
        "vol": returns.rolling(10).std(),
        "mom": returns.rolling(20).mean()
    }).dropna()
    return df


def prepare_lstm_data(feature_df):
    X, y = [], []
    for i in range(LOOKBACK, len(feature_df) - HORIZON):
        X.append(feature_df.iloc[i-LOOKBACK:i].values)
        future_ret = feature_df["ret"].iloc[i:i+HORIZON].mean()
        y.append(1 if future_ret > 0 else 0)
    return np.array(X), np.array(y)


def train_lstm(X, y):
    split = int(len(X) * 0.7)
    X_train, y_train = X[:split], y[:split]
    X_test = X[split:]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train.reshape(len(X_train), -1)) \
                    .reshape(len(X_train), LOOKBACK, X.shape[2])
    X_test = scaler.transform(X_test.reshape(len(X_test), -1)) \
                   .reshape(len(X_test), LOOKBACK, X.shape[2])

    cw = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    cw = dict(enumerate(cw))

    model = Sequential([
        Input(shape=(LOOKBACK, X.shape[2])),
        LSTM(48, return_sequences=True),
        Dropout(0.3),
        LSTM(24),
        Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy")

    model.fit(
        X_train, y_train,
        epochs=25,
        batch_size=32,
        validation_split=0.2,
        class_weight=cw,
        callbacks=[EarlyStopping(patience=5, restore_best_weights=True)],
        verbose=0
    )

    prob = model.predict(X_test, verbose=0).flatten()
    return prob, split


def train_xgboost(feature_df, y, split):
    X = feature_df.values
    X_train, X_test = X[:split], X[split:]
    y_train = y[:split]

    model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss"
    )
    model.fit(X_train, y_train)
    prob = model.predict_proba(X_test)[:, 1]
    return prob
