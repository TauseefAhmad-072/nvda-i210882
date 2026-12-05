"""Create two data versions from one full CSV: v1 (all but the last N rows) is written to
data/raw/nvda.csv; v2 (full) is kept in data/snapshots/nvda_v2.csv for the 'changed snapshot'."""
import argparse
import shutil
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True, help="full NVDA CSV")
ap.add_argument("--holdback", type=int, default=60)
a = ap.parse_args()

df = pd.read_csv(a.src, sep=None, engine="python", dtype=str)
Path("data/raw").mkdir(parents=True, exist_ok=True)
Path("data/snapshots").mkdir(parents=True, exist_ok=True)
df.iloc[:-a.holdback].to_csv("data/raw/nvda.csv", index=False)
shutil.copy(a.src, "data/snapshots/nvda_v2.csv")
print(f"v1: {len(df) - a.holdback} rows -> data/raw/nvda.csv | v2: {len(df)} rows -> data/snapshots/nvda_v2.csv")
