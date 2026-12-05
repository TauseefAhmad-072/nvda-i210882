"""Write a synthetic fixture CSV (NOT real NVDA data) so the pipeline can be smoke-tested.
Real runs use the instructor-supplied NVDA CSV at data/raw/nvda.csv."""
import argparse
import pandas as pd
from pathlib import Path

from nvda_mlops.synthetic import make_sample_bars

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data/raw/nvda.csv")
ap.add_argument("--n", type=int, default=1800)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--with-bad-rows", action="store_true", help="inject invalid + duplicate rows")
a = ap.parse_args()

df = make_sample_bars(a.n, a.seed)
if a.with_bad_rows:
    df.loc[10, "low"] = df.loc[10, "high"] + 1      # low above high
    df.loc[20, "volume"] = -5                        # negative volume
    df.loc[30, "close"] = 0                          # non-positive price
    df = pd.concat([df, df.iloc[[40]]], ignore_index=True)  # duplicate date
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
df.to_csv(a.out, index=False)
print(f"wrote {len(df)} rows -> {a.out}")
