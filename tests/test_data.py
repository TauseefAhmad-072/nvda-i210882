import io

import pandas as pd

from nvda_mlops.data import read_raw, validate_bars
from nvda_mlops.synthetic import make_sample_bars


def test_clean_data_passes_untouched():
    raw = make_sample_bars(200, seed=1)
    clean, rep = validate_bars(raw)
    assert len(clean) == 200 and rep["n_invalid_rows"] == 0
    assert clean["date"].is_monotonic_increasing and clean["date"].is_unique
    assert str(clean["volume"].dtype) == "int64"


def test_each_bad_row_type_is_rejected_not_repaired():
    raw = make_sample_bars(100, seed=2).astype(str)
    raw.loc[1, "low"] = str(float(raw.loc[1, "high"]) + 1)     # low > high
    raw.loc[2, "volume"] = "-5"                                  # negative volume
    raw.loc[3, "volume"] = "10.5"                                # fractional volume
    raw.loc[4, "close"] = "0"                                    # non-positive price
    raw.loc[5, "open"] = "abc"                                   # not a number
    raw.loc[6, "date"] = "2015-13-45"                            # impossible date
    raw.loc[7, "close"] = "inf"                                  # non-finite
    clean, rep = validate_bars(raw)
    assert rep["n_invalid_rows"] == 7 and len(clean) == 93
    assert rep["rule_violations"]["bad_volume"] == 2
    assert rep["rule_violations"]["bad_date"] == 1


def test_zero_volume_is_allowed():
    raw = make_sample_bars(50, seed=3).astype(str)
    raw.loc[5, "volume"] = "0"
    clean, rep = validate_bars(raw)
    assert rep["n_invalid_rows"] == 0 and (clean["volume"] == 0).sum() == 1


def test_duplicate_dates_keep_last_and_output_sorted():
    raw = make_sample_bars(50, seed=4)
    dup = raw.iloc[[10]].copy()
    dup["close"] = dup["close"] + 0.0  # same row re-sent
    shuffled = pd.concat([raw.iloc[25:], raw.iloc[:25], dup], ignore_index=True)
    clean, rep = validate_bars(shuffled)
    assert rep["n_duplicate_dates_removed"] == 1 and len(clean) == 50
    assert clean["date"].is_monotonic_increasing and rep["out_of_order_rows"] >= 1


def test_multi_ticker_tab_separated_file_is_filtered(tmp_path):
    txt = ("date\topen\thigh\tlow\tclose\tvolume\tName\n"
           "2013-02-08\t15.07\t15.12\t14.63\t14.75\t8407500\tAAL\n"
           "2013-02-11\t14.89\t15.01\t14.26\t14.46\t8882000\tAAL\n"
           "2013-02-08\t10\t11\t9\t10.5\t100\tZZZ\n")
    p = tmp_path / "multi.csv"
    p.write_text(txt)
    df = read_raw(str(p), "AAL")
    assert list(df.columns) == ["date", "open", "high", "low", "close", "volume"]
    assert len(df) == 2


def test_missing_symbol_or_columns_raise(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("date,open,high,low,close\n2020-01-01,1,2,1,2\n")
    try:
        read_raw(str(p), "NVDA")
        raise AssertionError("expected ValueError")
    except ValueError as e:
        assert "volume" in str(e)
