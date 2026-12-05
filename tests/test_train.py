import numpy as np
import pandas as pd

from nvda_mlops.evaluate import brier_skill, causal_baseline, gate_decision, score
from nvda_mlops.train import expand_grid, make_pipeline, split_bounds


def test_split_is_chronological_with_embargo():
    tr_end, te_start = split_bounds(1000, 0.2, 1)
    assert te_start == 800 and tr_end == 799 and tr_end < te_start


def test_baseline_uses_only_labels_known_at_prediction_time():
    y = pd.Series([1.0, 0.0, 1.0, 1.0, 0.0, 1.0, np.nan])
    b = causal_baseline(y, window=3, clip=(0.05, 0.95), min_obs=1)
    assert b.iloc[0] == 0.5                       # nothing known yet
    assert abs(b.iloc[3] - (1 + 0 + 1) / 3) < 1e-12   # labels of rows 0..2 only
    # changing today's label must not change today's baseline
    y2 = y.copy(); y2.iloc[3] = 0.0
    assert causal_baseline(y2, 3, (0.05, 0.95), 1).iloc[3] == b.iloc[3]


def test_baseline_is_clipped():
    y = pd.Series([1.0] * 30)
    assert causal_baseline(y, 20, (0.05, 0.95), 5).iloc[-1] == 0.95


def test_scores_are_valid_probability_metrics():
    s = score([1, 0, 1, 0], [0.9, 0.1, 0.8, 0.3])
    assert s["accuracy"] == 1.0 and 0 <= s["brier"] <= 1 and s["roc_auc"] == 1.0


def test_gate_promotes_better_model_and_rejects_worse_or_tiny_test():
    assert gate_decision(0.24, 0.25, 1.0, 300, 100)["passed"]
    assert not gate_decision(0.26, 0.25, 1.0, 300, 100)["passed"]
    assert not gate_decision(0.20, 0.25, 1.0, 50, 100)["passed"]
    assert brier_skill(0.2, 0.25) > 0 > brier_skill(0.3, 0.25)


def test_grid_expansion_and_pipeline_outputs_probabilities():
    grid = {"logreg": {"C": [0.1, 1.0]}, "hgb": {"max_depth": [2], "learning_rate": [0.05],
                                                  "max_iter": [20], "min_samples_leaf": [10]}}
    combos = list(expand_grid(grid))
    assert len(combos) == 3
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 3)), columns=list("abc")); y = (X["a"] > 0).astype(int)
    for name, hp in combos:
        p = make_pipeline(name, hp, 0).fit(X, y).predict_proba(X)[:, 1]
        assert ((p >= 0) & (p <= 1)).all()
