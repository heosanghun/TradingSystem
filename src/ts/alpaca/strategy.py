"""One decision per session, based only on prior completed sessions."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ts.study1.regime_classifier import XGBoostRegimeClassifier
from ts.study1.regime_labeling import REGIME_BULL, REGIME_BEAR, REGIME_SIDEWAYS

STOCKS = ("AAPL", "GOOGL", "MSFT", "NVDA", "TSLA")
ETFS = ("SPY", "QQQ", "IWM")
WINDOW = 250
HORIZON = 5
MAX_PRICE = 1000
CAPITAL = 100_000
LOSS_GATE = 0.01


def validate(frames):
    if not frames:
        raise ValueError("No data")
    dates = next(iter(frames.values())).index
    if not isinstance(dates, pd.DatetimeIndex) or dates.hasnans or not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("Unsorted or duplicate dates")
    for symbol, frame in frames.items():
        if not frame.index.equals(dates):
            raise ValueError(f"Session mismatch: {symbol}")
        prices = frame[["open", "close"]].to_numpy(float)
        if not np.isfinite(prices).all() or np.any(prices <= 0):
            raise ValueError(f"Invalid prices: {symbol}")
    return dates


def features(frames):
    """Return (session, symbol, feature), and open prices. No fitted transforms."""
    validate(frames)
    close = pd.DataFrame({s: f.close for s, f in frames.items()})
    opens = pd.DataFrame({s: f.open for s, f in frames.items()})
    changes = close.pct_change(fill_method=None)
    columns = [close.pct_change(k, fill_method=None) for k in (1, 3, 5, 10, 20, 50)]
    columns += [close / opens - 1, changes.rolling(5).std(), changes.rolling(20).std(),
                close / close.rolling(20).max() - 1, close / close.rolling(50).mean() - 1]
    return np.stack(columns, axis=2), opens.to_numpy(float)


def predict(x, opens):
    """Input ends at t. Label i compares opens i+1 and i+6, both observed by t."""
    if len(x) < WINDOW or len(x) != len(opens):
        raise ValueError("Need 250 completed sessions")
    x, opens = x[-WINDOW:], opens[-WINDOW:]
    train = x[50:-(HORIZON + 1)]
    forward = opens[51 + HORIZON:] / opens[51:-HORIZON] - 1
    band = 0.5 * np.sqrt(HORIZON) * train[:, :, 8]
    labels = np.where(forward > band, REGIME_BULL,
                      np.where(forward < -band, REGIME_BEAR, REGIME_SIDEWAYS))
    if not np.isfinite(x[50:]).all() or len(np.unique(labels)) != 3:
        raise ValueError("Invalid or degenerate training window")
    model = XGBoostRegimeClassifier(n_estimators=40, max_depth=3, learning_rate=0.06)
    model.fit(train.reshape(-1, x.shape[-1]), labels.ravel())
    return model.predict_proba(x[-1])


def target(probabilities, held):
    """Long one share or flat. Hold through ambiguous signals."""
    bull, bear, sideways = probabilities
    if not np.all(np.isfinite(probabilities)) or not np.isclose(sum(probabilities), 1):
        raise ValueError("Invalid model output")
    if bull >= 0.45 and bull - bear >= 0.10:
        return 1
    if max(bear, sideways) >= 0.45 or bear - bull >= 0.10:
        return 0
    return held
