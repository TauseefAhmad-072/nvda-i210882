"""Stage 2 (featurize): leakage-safe features and next-session labels.

Every feature at row t uses only rows <= t (rolling/ewm/diff/shift(+k) only).
The label at row t looks forward exactly one trading row and is kept in a
separate column, so it can never leak into a feature.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from .config import ensure_parent, load_params
from .data import CLEAN_PATH, read_clean

FEATURES_PATH = "data/processed/features.csv"


def build_features(clean: pd.DataFrame, p: dict) -> pd.DataFrame:
    c = clean.sort_values("date").reset_index(drop=True)
    o, h, l, close, vol = c["open"], c["high"], c["low"], c["close"], c["volume"]
    logc = np.log(close)
    r1 = logc.diff()
    f = pd.DataFrame({"date": c["date"]})

    for w in p["return_windows"]:
        f[f"ret_{w}"] = logc.diff(w)
    vw = sorted(p["vol_windows"])
    for w in vw:
        f[f"vol_{w}"] = r1.rolling(w, min_periods=w).std()
    if len(vw) >= 2:
        f["vol_ratio"] = f[f"vol_{vw[0]}"] / f[f"vol_{vw[-1]}"]

    f["hl_range"] = (h - l) / close
    f["co_ret"] = (close - o) / o
    f["gap"] = o / close.shift(1) - 1
    rng = (h - l).where((h - l) > 0)
    f["close_loc"] = ((close - l) / rng).fillna(0.5)
    for w in p["sma_windows"]:
        f[f"sma_{w}_dist"] = close / close.rolling(w, min_periods=w).mean() - 1

    w = p["rsi_window"]
    d = close.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / w, adjust=False, min_periods=w).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1 / w, adjust=False, min_periods=w).mean()
    f["rsi"] = (gain / (gain + loss)).fillna(0.5)
    f.loc[gain.isna(), "rsi"] = np.nan

    lv = np.log1p(vol)
    vwin = p["volume_window"]
    mu = lv.rolling(vwin, min_periods=vwin).mean()
    sd = lv.rolling(vwin, min_periods=vwin).std().replace(0, np.nan)
    f["vol_z"] = (lv - mu) / sd
    f["vol_chg"] = lv.diff()

    return f.replace([np.inf, -np.inf], np.nan)


def make_labels(clean: pd.DataFrame, max_gap_days: int = 10) -> pd.DataFrame:
    """label=1 if next row's close > this close, else 0 (ties -> 0).
    NaN for the last row, and where the next row is more than max_gap_days away."""
    c = clean.sort_values("date").reset_index(drop=True)
    nxt = c["close"].shift(-1)
    y = (nxt > c["close"]).astype("float64")
    y[nxt.isna()] = np.nan
    gap = (c["date"].shift(-1) - c["date"]).dt.days
    y[gap > max_gap_days] = np.nan
    return pd.DataFrame({"date": c["date"], "label": y})


def main() -> int:
    cfg = load_params()
    clean = read_clean(CLEAN_PATH)
    feats = build_features(clean, cfg["features"])
    labels = make_labels(clean, cfg["data"]["max_gap_days"])
    out = feats.merge(labels, on="date", how="left", validate="one_to_one")
    out.to_csv(ensure_parent(FEATURES_PATH), index=False, date_format="%Y-%m-%d")
    n_lab = int(out["label"].notna().sum())
    print(f"featurize: {len(out)} rows, {out.shape[1] - 2} features, {n_lab} labeled "
          f"(up-rate {out['label'].mean():.3f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
