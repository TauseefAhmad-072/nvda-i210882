"""Load the trained bundle and score the most recent complete row."""
from __future__ import annotations

import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd

from .data import CLEAN_PATH, read_clean
from .features import build_features
from .train import MODEL_PATH


class InsufficientHistory(ValueError):
    pass


def load_model(path: str = MODEL_PATH) -> dict:
    return joblib.load(path)


def predict_latest(bundle: dict, clean: pd.DataFrame) -> dict:
    """Features use only rows <= the last row, so this is safe at prediction time."""
    feats = build_features(clean, bundle["feature_params"])
    last = feats.iloc[[-1]]
    X = last[bundle["feature_names"]]
    if X.isna().any(axis=None):
        raise InsufficientHistory("not enough history to compute all features")
    lo, hi = bundle["prob_clip"]
    p = float(np.clip(bundle["pipeline"].predict_proba(X)[:, 1][0], lo, hi))
    return {"as_of": last["date"].iloc[0].strftime("%Y-%m-%d"), "probability_up": p,
            "direction": "UP" if p > 0.5 else "DOWN", "model_version": bundle["model_version"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=CLEAN_PATH)
    ap.add_argument("--model", default=MODEL_PATH)
    a = ap.parse_args()
    print(json.dumps(predict_latest(load_model(a.model), read_clean(a.data)), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
