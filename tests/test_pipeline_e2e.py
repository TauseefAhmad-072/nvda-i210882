"""Run prepare -> featurize -> train -> predict in a temp dir on synthetic data (no MLflow)."""
import json
import os
import shutil
from pathlib import Path

from nvda_mlops import data, features, predict, train
from nvda_mlops.synthetic import make_sample_bars

ROOT = Path(__file__).resolve().parents[1]


def test_end_to_end(tmp_path, monkeypatch=None):
    cwd = os.getcwd()
    os.chdir(tmp_path)
    os.environ["MLFLOW_DISABLED"] = "1"
    try:
        shutil.copy(ROOT / "params.yaml", "params.yaml")
        Path("data/raw").mkdir(parents=True)
        make_sample_bars(900, seed=5).to_csv("data/raw/nvda.csv", index=False)
        data.RAW_PATH = "data/raw/nvda.csv"
        assert data.main() == 0 and features.main() == 0 and train.main() == 0
        m = json.load(open("models/manifest.json"))
        assert m["training_cutoff"] and m["dataset_md5"] and len(m["model_sha256"]) == 64
        assert m["mlflow_run_id"] is None  # disabled in this test
        out = predict.predict_latest(predict.load_model(), data.read_clean())
        assert 0.0 <= out["probability_up"] <= 1.0 and out["direction"] in ("UP", "DOWN")
        clean = data.read_clean()
        assert out["as_of"] == clean["date"].iloc[-1].strftime("%Y-%m-%d")
        # training cutoff is strictly before the last visible row (its label is unknown)
        assert m["training_cutoff"] < out["as_of"]
    finally:
        os.chdir(cwd)
