# NVDA direction pipeline (data -> features -> train), DVC + MLflow

Predicts P(next-session close > today's close). This repo covers the **offline ML pipeline**:
load/validate data, build leakage-safe features, select and train a model with past-only evaluation,
log to MLflow, and write a model manifest. The API, agent, monitoring and Compose pieces from the
spec build on top of `models/model.joblib` and `nvda_mlops.predict`.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
make setup                                  # pip install -r requirements.txt && pip install -e .

git init && dvc init
cp /path/to/nvda.csv data/raw/nvda.csv      # the instructor-supplied NVDA CSV
dvc add data/raw/nvda.csv                   # writes data/raw/nvda.csv.dvc + .gitignore entry
dvc remote add -d storage ./dvc-storage     # or an S3/GDrive/DagsHub URL; must be accessible to graders
git add -A && git commit -m "Pipeline + data snapshot v1" && git tag data-v1

dvc repro                                   # prepare -> featurize -> train
dvc push
dvc metrics show                            # test Brier, skill vs baseline, gate result
mlflow ui --backend-store-uri ./mlruns      # inspect runs at http://127.0.0.1:5000
```

If your CSV is the multi-stock Kaggle file (tab/comma separated, with a `Name` column), set
`data.symbol: NVDA` in `params.yaml`; the loader filters that ticker and drops the column.
No NVDA CSV yet? `make sample` writes a **synthetic random-walk fixture** (no signal, not real data).

## Second (changed) data snapshot

```bash
python scripts/make_snapshots.py --src /path/to/full_nvda.csv --holdback 60
dvc add data/raw/nvda.csv && git add -A && git commit -m "data v1" && git tag data-v1 && dvc repro && dvc push
cp data/snapshots/nvda_v2.csv data/raw/nvda.csv
dvc add data/raw/nvda.csv && git add -A && git commit -m "data v2 (+60 sessions)" && git tag data-v2 && dvc repro && dvc push
```
Each run records `dataset_md5`, training cutoff, model hash and MLflow run id in `models/manifest.json`.
Retrieve an old version with `git checkout data-v1 && dvc checkout`.

## Stages (`dvc.yaml`, settings in `params.yaml`)

| Stage | Code | Output |
|---|---|---|
| prepare | `data.py` | `data/interim/clean.csv`, `reports/validation.json` |
| featurize | `features.py` | `data/processed/features.csv` |
| train | `train.py` | `models/model.joblib`, `models/manifest.json`, `metrics/metrics.json`, `reports/cv_results.csv` |

- **Validation** rejects (never repairs): bad dates, non-finite/non-positive prices, high/low inconsistent with open/close, negative or fractional volume. Duplicate dates keep the last row. The stage fails if >2% of rows are rejected.
- **Features** (17): multi-horizon log returns, 5/20-day volatility and ratio, intraday range, open-close return, overnight gap, close location in range, distance to 10/50-day SMA, RSI(14), volume z-score and change. Only rolling/ewm/diff over past rows.
- **Label**: 1 if the next row's close is strictly higher, else 0 (ties = 0). The last row, and rows followed by a gap over 10 calendar days, are unlabeled.
- **Evaluation**: labeled rows split by time into `train | 1-row embargo | test (latest 20%)`. Candidates (logistic regression, shallow gradient boosting) are chosen by 5-fold expanding-window CV inside `train` on Brier score. The test block is scored once; the deployed model is then refit on all labeled rows. Compared with the spec's causal baseline (UP rate of last 60 known labels, clipped to [0.05, 0.95]).
- **Gate**: `gate.passed` in the manifest is true only if test Brier <= baseline Brier (x `gate_tolerance`) on at least `min_test_rows` rows. Promotion/rollback between models is the agent's job later; the manifest gives it the evidence.

## Predict and test

```bash
python -m nvda_mlops.predict          # scores the latest row of data/interim/clean.csv
make test                             # 19 pipeline tests + API tests
```

## REST API (FastAPI)

### Installation & startup

```bash
pip install -r requirements.txt && pip install -e .
uvicorn nvda_mlops.api:app --host 127.0.0.1 --port 8000
```

Configurable environment variables (optional, relative repo defaults shown):
- `MODEL_PATH=models/model.joblib`
- `CLEAN_PATH=data/interim/clean.csv`
- `PARAMS_PATH=params.yaml`

Interactive Swagger UI is available at `http://127.0.0.1:8000/docs`.

### Endpoints

| Method & Path | Description |
|---|---|
| `GET /health` | Liveness check (`200`), does not load the ML model |
| `GET /ready` | Readiness check (`200` if `params.yaml` and `model.joblib` load, else `503`) |
| `GET /prediction/latest` | Scores the latest row of `data/interim/clean.csv` via `predict_latest` |
| `POST /prediction` | Validates chronological OHLCV `bars` and scores the latest bar |
| `GET /metrics` | Prometheus-compatible request, error, and latency counters |
| `GET /agent/status` | Placeholder returning `NOT_CONFIGURED` |

### Example requests & responses

```bash
curl http://127.0.0.1:8000/health
# {"service":"nvda-mlops-api","status":"ok","version":"0.1.0"}

curl http://127.0.0.1:8000/ready
# {"ready":true,"status":"ready","reason":null,"model_path":"models\\model.joblib","params_path":"params.yaml","model_version":"nvda-..."}

curl http://127.0.0.1:8000/prediction/latest
# {"as_of":"2014-11-18","direction":"UP","probability_up":0.5187982862762381,"confidence":0.518798,"model_version":"nvda-...","predicted_at":"..."}

curl -X POST http://127.0.0.1:8000/prediction \
  -H "Content-Type: application/json" \
  -d '{"bars":[{"date":"2024-01-02","open":49.2,"high":49.5,"low":48.0,"close":48.1,"volume":41125400}, "... (50+ bars)"]}'
```

### API testing

```bash
pytest tests/test_api.py -v           # API tests only
pytest -q                             # full suite (pipeline + API)
```

### API known limitations

- `POST /prediction` cannot score a single isolated bar because rolling features (`sma_50_dist`, `vol_20`, `rsi`, etc.) require historical rows; requests with insufficient history return HTTP `422`.
- `GET /metrics` keeps counters in memory per Uvicorn worker process.
- `GET /agent/status` returns `NOT_CONFIGURED` until an autonomous agent is implemented.

## Limitations

Daily direction is close to a coin flip; expect small or zero skill, and treat the gate result honestly.
No guarantee of returns. Probabilities are not separately calibrated.
