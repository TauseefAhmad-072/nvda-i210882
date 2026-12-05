"""Tests for the FastAPI service (Phases 2-3: system & prediction endpoints)."""
import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier

from nvda_mlops import api as api_mod
from nvda_mlops.config import load_params
from nvda_mlops.features import build_features
from nvda_mlops.synthetic import make_sample_bars


def _make_test_bundle(feature_params: dict, version: str = "test-v1") -> dict:
    bars = make_sample_bars(80, seed=7)
    bars["date"] = pd.to_datetime(bars["date"])
    feats = build_features(bars, feature_params)
    feat_cols = [c for c in feats.columns if c != "date"]
    X = feats[feat_cols].dropna()
    y = np.resize([0, 1], len(X))
    clf = DummyClassifier(strategy="constant", constant=1).fit(X, y)
    return {
        "pipeline": clf,
        "feature_names": feat_cols,
        "feature_params": feature_params,
        "prob_clip": [0.02, 0.98],
        "model_version": version,
        "training_cutoff": "2020-04-01",
        "model_name": "dummy",
        "hyperparameters": {},
    }


def _setup_artifacts(tmp_path, n_bars: int = 80):
    params_file = tmp_path / "params.yaml"
    params_file.write_text(
        "data:\n  symbol: AAL\n  max_gap_days: 10\n  max_abs_log_move: 0.40\n"
        "features:\n  return_windows: [1, 2, 5, 10, 20]\n  vol_windows: [5, 20]\n"
        "  sma_windows: [10, 50]\n  rsi_window: 14\n  volume_window: 20\n",
        encoding="utf-8",
    )
    fcfg = load_params(params_file)["features"]
    model_file = tmp_path / "model.joblib"
    joblib.dump(_make_test_bundle(fcfg), model_file)

    clean_file = tmp_path / "clean.csv"
    bars = make_sample_bars(n_bars, seed=11)
    bars.to_csv(clean_file, index=False)
    return params_file, model_file, clean_file, bars


def test_health_returns_200_without_model(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing_model.joblib"))
    monkeypatch.setenv("PARAMS_PATH", str(tmp_path / "missing_params.yaml"))
    with TestClient(api_mod.create_app()) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["service"] == "nvda-mlops-api"
    assert body["status"] == "ok"


def test_ready_returns_200_when_artifacts_present(monkeypatch, tmp_path):
    params_file, model_file, _, _ = _setup_artifacts(tmp_path)
    monkeypatch.setenv("PARAMS_PATH", str(params_file))
    monkeypatch.setenv("MODEL_PATH", str(model_file))

    with TestClient(api_mod.create_app()) as client:
        resp = client.get("/ready")
    assert resp.status_code == 200
    body = resp.json()
    assert body["ready"] is True
    assert body["status"] == "ready"
    assert body["model_version"] == "test-v1"


def test_ready_returns_503_when_model_missing(monkeypatch, tmp_path):
    params_file, _, _, _ = _setup_artifacts(tmp_path)
    monkeypatch.setenv("PARAMS_PATH", str(params_file))
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "nonexistent.joblib"))

    with TestClient(api_mod.create_app()) as client:
        resp = client.get("/ready")
    assert resp.status_code == 503
    body = resp.json()
    assert body["ready"] is False
    assert "model artifact not found" in body["reason"]


def test_ready_returns_503_when_model_corrupt(monkeypatch, tmp_path):
    params_file, _, _, _ = _setup_artifacts(tmp_path)
    bad_model = tmp_path / "corrupt.joblib"
    bad_model.write_bytes(b"not-a-valid-joblib")
    monkeypatch.setenv("PARAMS_PATH", str(params_file))
    monkeypatch.setenv("MODEL_PATH", str(bad_model))

    with TestClient(api_mod.create_app()) as client:
        resp = client.get("/ready")
    assert resp.status_code == 503
    assert "invalid model artifact" in resp.json()["reason"]


def test_ready_returns_503_when_params_missing(monkeypatch, tmp_path):
    _, model_file, _, _ = _setup_artifacts(tmp_path)
    monkeypatch.setenv("PARAMS_PATH", str(tmp_path / "missing_params.yaml"))
    monkeypatch.setenv("MODEL_PATH", str(model_file))

    with TestClient(api_mod.create_app()) as client:
        resp = client.get("/ready")
    assert resp.status_code == 503
    assert "params file not found" in resp.json()["reason"]


def test_prediction_latest_and_model_caching(monkeypatch, tmp_path):
    params_file, model_file, clean_file, bars = _setup_artifacts(tmp_path)
    monkeypatch.setenv("PARAMS_PATH", str(params_file))
    monkeypatch.setenv("MODEL_PATH", str(model_file))
    monkeypatch.setenv("CLEAN_PATH", str(clean_file))

    load_calls = {"count": 0}
    real_load_model = api_mod.load_model

    def counting_load(path):
        load_calls["count"] += 1
        return real_load_model(path)

    monkeypatch.setattr(api_mod, "load_model", counting_load)

    with TestClient(api_mod.create_app()) as client:
        r1 = client.get("/prediction/latest")
        r2 = client.get("/prediction/latest")

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert load_calls["count"] == 1  # cached on lifespan; not reloaded per request
    body = r1.json()
    assert body["as_of"] == bars["date"].iloc[-1]
    assert body["direction"] in ("UP", "DOWN")
    assert 0.0 <= body["probability_up"] <= 1.0
    assert 0.5 <= body["confidence"] <= 1.0
    assert body["model_version"] == "test-v1"
    assert body["predicted_at"].endswith("Z")


def test_prediction_latest_missing_data_returns_503(monkeypatch, tmp_path):
    params_file, model_file, _, _ = _setup_artifacts(tmp_path)
    monkeypatch.setenv("PARAMS_PATH", str(params_file))
    monkeypatch.setenv("MODEL_PATH", str(model_file))
    monkeypatch.setenv("CLEAN_PATH", str(tmp_path / "missing_clean.csv"))

    with TestClient(api_mod.create_app()) as client:
        resp = client.get("/prediction/latest")
    assert resp.status_code == 503
    assert "clean data file not found" in resp.json()["detail"]


def test_prediction_latest_missing_model_returns_503(monkeypatch, tmp_path):
    params_file, _, clean_file, _ = _setup_artifacts(tmp_path)
    monkeypatch.setenv("PARAMS_PATH", str(params_file))
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing_model.joblib"))
    monkeypatch.setenv("CLEAN_PATH", str(clean_file))

    with TestClient(api_mod.create_app()) as client:
        resp = client.get("/prediction/latest")
    assert resp.status_code == 503
    assert "model artifact not found" in resp.json()["detail"]


def test_post_prediction_valid_history_succeeds(monkeypatch, tmp_path):
    params_file, model_file, _, bars = _setup_artifacts(tmp_path, n_bars=80)
    monkeypatch.setenv("PARAMS_PATH", str(params_file))
    monkeypatch.setenv("MODEL_PATH", str(model_file))

    payload = {"bars": bars.to_dict(orient="records")}
    with TestClient(api_mod.create_app()) as client:
        resp = client.post("/prediction", json=payload)

    assert resp.status_code == 200
    body = resp.json()
    assert body["as_of"] == bars["date"].iloc[-1]
    assert body["direction"] in ("UP", "DOWN")
    assert body["model_version"] == "test-v1"


def test_post_prediction_insufficient_history_returns_422(monkeypatch, tmp_path):
    params_file, model_file, _, bars = _setup_artifacts(tmp_path, n_bars=80)
    monkeypatch.setenv("PARAMS_PATH", str(params_file))
    monkeypatch.setenv("MODEL_PATH", str(model_file))

    payload = {"bars": bars.iloc[:10].to_dict(orient="records")}
    with TestClient(api_mod.create_app()) as client:
        resp = client.post("/prediction", json=payload)

    assert resp.status_code == 422
    assert "not enough history" in resp.json()["detail"]


def test_post_prediction_rejects_invalid_ohlc(monkeypatch, tmp_path):
    params_file, model_file, _, bars = _setup_artifacts(tmp_path, n_bars=80)
    monkeypatch.setenv("PARAMS_PATH", str(params_file))
    monkeypatch.setenv("MODEL_PATH", str(model_file))

    bad_bars = bars.copy()
    bad_bars.loc[0, "low"] = float(bad_bars.loc[0, "high"]) + 5.0
    payload = {"bars": bad_bars.to_dict(orient="records")}
    with TestClient(api_mod.create_app()) as client:
        resp = client.post("/prediction", json=payload)

    assert resp.status_code == 422
    assert resp.json()["detail"]["rule_violations"]["low_above_ohlc"] == 1


def test_metrics_tracks_requests_errors_and_latency(monkeypatch, tmp_path):
    params_file, _, _, _ = _setup_artifacts(tmp_path)
    monkeypatch.setenv("PARAMS_PATH", str(params_file))
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))

    with TestClient(api_mod.create_app()) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        metrics_resp = client.get("/metrics")

    assert metrics_resp.status_code == 200
    assert metrics_resp.headers["content-type"].startswith("text/plain")
    text = metrics_resp.text
    assert "nvda_api_requests_total 2" in text
    assert "nvda_api_errors_total 1" in text
    assert "nvda_api_request_duration_seconds_sum " in text
    assert 'nvda_api_route_requests_total{method="GET",path="/health",status="200"} 1' in text
    assert 'nvda_api_route_requests_total{method="GET",path="/ready",status="503"} 1' in text


def test_agent_status_returns_not_configured():
    with TestClient(api_mod.create_app()) as client:
        resp = client.get("/agent/status")

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "NOT_CONFIGURED"
    assert body["configured"] is False

