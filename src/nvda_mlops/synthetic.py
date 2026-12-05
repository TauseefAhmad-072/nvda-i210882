"""Synthetic OHLCV generator for tests and demos. FIXTURE ONLY: not real NVDA data,
and a pure random walk, so it contains no predictive signal."""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_sample_bars(n: int = 1800, seed: int = 0, start: str = "2015-01-02") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n)
    vol_regime = np.where(np.sin(np.arange(n) / 120) > 0, 0.028, 0.016)
    ret = rng.normal(0.0008, vol_regime)
    close = np.round(5.0 * np.exp(np.cumsum(ret)), 2).clip(min=0.5)
    prev = np.r_[close[0], close[:-1]]
    open_ = np.round(prev * (1 + rng.normal(0, 0.006, n)), 2).clip(min=0.5)
    hi = np.round(np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.008, n))) + 0.01, 2)
    lo = np.round(np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.008, n))) - 0.01, 2).clip(min=0.01)
    volume = (rng.lognormal(17.5, 0.3, n) * (1 + 20 * np.abs(ret))).astype("int64")
    return pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "open": open_, "high": hi,
                         "low": lo, "close": close, "volume": volume})
