import numpy as np
import pandas as pd

from nvda_mlops.config import load_params
from nvda_mlops.features import build_features, make_labels
from nvda_mlops.synthetic import make_sample_bars

FP = load_params("params.yaml")["features"]


def _clean(n=300, seed=0):
    d = make_sample_bars(n, seed)
    d["date"] = pd.to_datetime(d["date"])
    return d


def test_spec_example_labels_and_tie_rule():
    df = pd.DataFrame({"date": pd.to_datetime(["2025-03-06", "2025-03-07", "2025-03-10", "2025-03-11"]),
                       "close": [123.0, 125.0, 121.0, 121.0]})
    y = make_labels(df)["label"].tolist()
    assert y[0] == 1.0 and y[1] == 0.0       # UP then DOWN, as in the spec
    assert y[2] == 0.0                        # tie encoded as DOWN
    assert np.isnan(y[3])                     # last row has no known label


def test_label_is_nan_across_a_long_gap():
    df = pd.DataFrame({"date": pd.to_datetime(["2020-01-02", "2020-03-02"]), "close": [10.0, 11.0]})
    assert np.isnan(make_labels(df, max_gap_days=10)["label"].iloc[0])


def test_features_never_use_future_rows():
    """Features computed on a truncated history must equal the same rows of the full history."""
    full = _clean()
    k = 200
    f_full = build_features(full, FP).iloc[:k].drop(columns="date")
    f_trunc = build_features(full.iloc[:k], FP).drop(columns="date")
    pd.testing.assert_frame_equal(f_full, f_trunc, check_exact=False, rtol=1e-9, atol=1e-12)


def test_changing_future_prices_does_not_change_past_features():
    full = _clean()
    tampered = full.copy()
    tampered.loc[250:, ["open", "high", "low", "close"]] *= 3
    a = build_features(full, FP).iloc[:250].drop(columns="date")
    b = build_features(tampered, FP).iloc[:250].drop(columns="date")
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-9, atol=1e-12)


def test_features_do_not_contain_the_label():
    full = _clean()
    feats = build_features(full, FP)
    labels = make_labels(full)["label"]
    ok = labels.notna()
    for col in feats.columns.drop("date"):
        s = feats.loc[ok, col]
        if s.notna().sum() > 30:
            assert abs(np.corrcoef(s.fillna(s.mean()), labels[ok])[0, 1]) < 0.5, col


def test_warmup_rows_are_nan_not_filled():
    f = build_features(_clean(), FP)
    assert f.iloc[:5].drop(columns="date").isna().any(axis=None)
