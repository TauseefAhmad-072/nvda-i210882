"""Metrics and the causal baseline."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, roc_auc_score


def clip_probs(p, clip) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), clip[0], clip[1])


def causal_baseline(label: pd.Series, window: int, clip, min_obs: int) -> pd.Series:
    """Baseline P(up) at row t = mean of labels already *known* at t.
    The label of row j (close_{j+1} vs close_j) is known only at row j+1, so row t
    may use labels of rows <= t-1: hence the shift(1)."""
    p = label.shift(1).rolling(window, min_periods=min_obs).mean().fillna(0.5)
    return p.clip(clip[0], clip[1])


def score(y, p) -> dict:
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    both = len(np.unique(y)) == 2
    pred = (p > 0.5).astype(int)
    ll = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)) if both else None,
        "brier": float(brier_score_loss(y, p)),
        "log_loss": ll,
        "roc_auc": float(roc_auc_score(y, p)) if both else None,
    }


def brier_skill(model_brier: float, baseline_brier: float) -> float:
    """1 - model/baseline. Positive = better than baseline."""
    if baseline_brier == 0:
        return 0.0 if model_brier == 0 else float("-inf")
    return 1.0 - model_brier / baseline_brier


def gate_decision(test_brier: float, baseline_brier: float, tolerance: float,
                  n_test: int, min_test_rows: int) -> dict:
    reasons = []
    if n_test < min_test_rows:
        reasons.append(f"only {n_test} test rows (< {min_test_rows})")
    if not test_brier <= baseline_brier * tolerance:
        reasons.append(f"test Brier {test_brier:.5f} > baseline {baseline_brier:.5f} x {tolerance}")
    return {"passed": not reasons, "reasons": reasons,
            "criteria": {"max_brier_vs_baseline_ratio": tolerance, "min_test_rows": min_test_rows}}
