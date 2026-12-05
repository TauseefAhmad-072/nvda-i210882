"""Stage 1 (prepare): load the raw CSV, normalise it, validate it, write a clean CSV.

Unsafe rows are rejected, never repaired or invented. Duplicate dates keep the
last occurrence (the latest snapshot is authoritative).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

from .config import ensure_parent, load_params

REQUIRED = ["date", "open", "high", "low", "close", "volume"]
SYMBOL_COLUMNS = ["name", "ticker", "symbol"]
RAW_PATH = os.environ.get("DATASET_PATH", "data/raw/nvda.csv")
CLEAN_PATH = "data/interim/clean.csv"
REPORT_PATH = "reports/validation.json"


def file_hash(path: str, algo: str = "md5") -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_raw(path: str, symbol: str | None = None) -> pd.DataFrame:
    """Read comma- or tab-separated OHLCV. If the file holds several tickers
    (a Name/Ticker/Symbol column), keep only `symbol` and drop that column."""
    df = pd.read_csv(path, sep=None, engine="python", dtype=str, encoding="utf-8-sig")
    df.columns = [str(c).lstrip("\ufeff").strip().lower() for c in df.columns]
    sym_col = next((c for c in SYMBOL_COLUMNS if c in df.columns), None)
    if sym_col is not None:
        if not symbol:
            raise ValueError(f"'{sym_col}' column found; set data.symbol in params.yaml")
        keep = df[sym_col].astype(str).str.strip().str.upper() == symbol.upper()
        if not keep.any():
            avail = sorted(df[sym_col].dropna().astype(str).unique())[:10]
            raise ValueError(f"symbol {symbol!r} not in file; examples: {avail}")
        df = df[keep]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    return df[REQUIRED].reset_index(drop=True)


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.strip(), errors="coerce").astype("float64")


def validate_bars(raw: pd.DataFrame, max_gap_days: int = 10, max_abs_log_move: float = 0.40):
    """Return (clean_df, report). clean_df has datetime `date`, float OHLC, int64 volume."""
    df = raw[REQUIRED].copy()
    n_raw = len(df)
    raw_dates = df["date"].astype(str).str.strip()
    date = pd.to_datetime(raw_dates, format="%Y-%m-%d", errors="coerce")
    if date.isna().any():
        # Support US M/D/YYYY dates (e.g. 2/8/2013 from Kaggle CSVs) as a fallback.
        date = date.fillna(pd.to_datetime(raw_dates[date.isna()], format="%m/%d/%Y", errors="coerce"))
    o, h, l, c, v = (_num(df[k]) for k in ["open", "high", "low", "close", "volume"])

    rules = {
        "bad_date": date.isna(),
        "non_finite_price": ~(np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c)),
        "non_positive_price": (o <= 0) | (h <= 0) | (l <= 0) | (c <= 0),
        "bad_volume": ~np.isfinite(v) | (v < 0) | (v != np.floor(v)),
        "high_below_ohlc": h < pd.concat([o, c, l], axis=1).max(axis=1),
        "low_above_ohlc": l > pd.concat([o, h, c], axis=1).min(axis=1),
    }
    invalid = pd.Series(False, index=df.index)
    for m in rules.values():
        invalid |= m.fillna(True).astype(bool)
    ok = ~invalid

    clean = pd.DataFrame({
        "date": date[ok], "open": o[ok], "high": h[ok], "low": l[ok],
        "close": c[ok], "volume": v[ok].astype("int64"),
    })
    out_of_order = int((clean["date"].diff().dt.days < 0).sum())
    clean = clean.sort_values("date", kind="stable")
    dup = clean.duplicated("date", keep="last")
    n_dups = int(dup.sum())
    clean = clean[~dup].reset_index(drop=True)

    gaps = clean["date"].diff().dt.days
    large = clean.loc[gaps > max_gap_days, "date"]
    moves = np.log(clean["close"]).diff().abs()
    extreme = clean.loc[moves > max_abs_log_move, "date"]

    n_dropped = int(invalid.sum())
    report = {
        "n_raw": n_raw,
        "n_invalid_rows": n_dropped,
        "n_duplicate_dates_removed": n_dups,
        "n_clean": int(len(clean)),
        "invalid_fraction": round(n_dropped / n_raw, 6) if n_raw else 1.0,
        "rule_violations": {k: int(m.fillna(True).sum()) for k, m in rules.items()},
        "out_of_order_rows": out_of_order,
        "first_date": clean["date"].iloc[0].strftime("%Y-%m-%d") if len(clean) else None,
        "last_date": clean["date"].iloc[-1].strftime("%Y-%m-%d") if len(clean) else None,
        "n_gaps_over_limit": int(large.shape[0]),
        "gap_dates": [d.strftime("%Y-%m-%d") for d in large.head(10)],
        "n_extreme_moves": int(extreme.shape[0]),
        "extreme_move_dates": [d.strftime("%Y-%m-%d") for d in extreme.head(10)],
    }
    return clean, report


def read_clean(path: str = CLEAN_PATH) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"])


def main() -> int:
    cfg = load_params()["data"]
    raw = read_raw(RAW_PATH, cfg.get("symbol"))
    clean, report = validate_bars(raw, cfg["max_gap_days"], cfg["max_abs_log_move"])
    report["raw_path"] = RAW_PATH
    report["raw_md5"] = file_hash(RAW_PATH)
    report["raw_sha256"] = file_hash(RAW_PATH, "sha256")

    ensure_parent(REPORT_PATH).write_text(json.dumps(report, indent=2))
    if report["invalid_fraction"] > cfg["max_invalid_fraction"]:
        print(f"FAIL: {report['invalid_fraction']:.2%} of rows invalid "
              f"(limit {cfg['max_invalid_fraction']:.2%}). See {REPORT_PATH}", file=sys.stderr)
        return 1
    if report["n_clean"] < cfg["min_rows"]:
        print(f"FAIL: only {report['n_clean']} clean rows (< {cfg['min_rows']})", file=sys.stderr)
        return 1

    clean.to_csv(ensure_parent(CLEAN_PATH), index=False, date_format="%Y-%m-%d")
    print(f"prepare: {report['n_raw']} raw -> {report['n_clean']} clean rows "
          f"({report['first_date']} .. {report['last_date']}), "
          f"{report['n_invalid_rows']} invalid, {report['n_duplicate_dates_removed']} duplicate dates")
    return 0


if __name__ == "__main__":
    sys.exit(main())
