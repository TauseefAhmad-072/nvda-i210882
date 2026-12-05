"""Stage 3 (train): walk-forward model selection, untouched hold-out test, final refit,
MLflow run, model manifest.

Chronology rules
- Labeled rows are split by time: [ train | embargo(gap) | test ]; test = most recent rows.
- Model selection uses expanding-window walk-forward CV inside `train` only.
- The hold-out test is scored once, for the selected candidate trained on `train` only.
- The deployed model is then refit on all labeled rows (cutoff = last labeled date).
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import subprocess
import sys
from contextlib import nullcontext
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import ensure_parent, load_params
from .evaluate import brier_skill, causal_baseline, clip_probs, gate_decision, score
from .features import FEATURES_PATH

MODEL_PATH = "models/model.joblib"
MANIFEST_PATH = "models/manifest.json"
METRICS_PATH = "metrics/metrics.json"
CV_PATH = "reports/cv_results.csv"
VALIDATION_PATH = "reports/validation.json"


def make_pipeline(name: str, hp: dict, seed: int) -> Pipeline:
    if name == "logreg":
        return Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(C=hp["C"], max_iter=2000, random_state=seed)),
        ])
    if name == "hgb":
        return Pipeline([("clf", HistGradientBoostingClassifier(
            max_depth=hp["max_depth"], learning_rate=hp["learning_rate"],
            max_iter=hp["max_iter"], min_samples_leaf=hp["min_samples_leaf"],
            l2_regularization=1.0, early_stopping=False, random_state=seed))])
    raise ValueError(f"unknown candidate {name}")


def expand_grid(candidates: dict):
    for name, grid in candidates.items():
        keys = sorted(grid)
        for combo in itertools.product(*[grid[k] for k in keys]):
            yield name, dict(zip(keys, combo))


def split_bounds(n: int, test_fraction: float, gap: int):
    """Return (train_end, test_start): train = [0, train_end), test = [test_start, n)."""
    n_test = max(1, int(round(n * test_fraction)))
    test_start = n - n_test
    return test_start - gap, test_start


def walk_forward(name, hp, X, y, base, cfg) -> dict:
    tscv = TimeSeriesSplit(n_splits=cfg["n_splits"], gap=cfg["gap"])
    ys, ps, bs = [], [], []
    for tr, va in tscv.split(X):
        if y.iloc[tr].nunique() < 2:
            continue
        m = make_pipeline(name, hp, cfg["seed"]).fit(X.iloc[tr], y.iloc[tr])
        ps.append(clip_probs(m.predict_proba(X.iloc[va])[:, 1], cfg["prob_clip"]))
        ys.append(y.iloc[va].to_numpy())
        bs.append(base.iloc[va].to_numpy())
    y_, p_, b_ = np.concatenate(ys), np.concatenate(ps), np.concatenate(bs)
    s, sb = score(y_, p_), score(y_, b_)
    return {"model": name, "params": json.dumps(hp, sort_keys=True), "cv_n": s["n"],
            "cv_brier": s["brier"], "cv_log_loss": s["log_loss"], "cv_accuracy": s["accuracy"],
            "cv_baseline_brier": sb["brier"]}


def _git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
                                       text=True).strip()
    except Exception:
        return None


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flat(v, key + "."))
        else:
            out[key] = json.dumps(v) if isinstance(v, (list, tuple)) else v
    return out


def main() -> int:
    params = load_params()
    cfg, fcfg = params["train"], params["features"]
    validation = json.load(open(VALIDATION_PATH))
    data_md5 = validation["raw_md5"]
    param_hash = hashlib.sha256(json.dumps(
        {k: params[k] for k in ("data", "features", "train")}, sort_keys=True).encode()).hexdigest()
    version = f"nvda-{data_md5[:8]}-{param_hash[:6]}"

    df = pd.read_csv(FEATURES_PATH, parse_dates=["date"])
    feat_cols = [c for c in df.columns if c not in ("date", "label")]
    df["baseline"] = causal_baseline(df["label"], cfg["baseline_window"],
                                     cfg["baseline_clip"], cfg["baseline_min_obs"])
    lab = df.dropna(subset=feat_cols + ["label"]).reset_index(drop=True)
    X, y, base = lab[feat_cols], lab["label"].astype(int), lab["baseline"]

    tr_end, te_start = split_bounds(len(lab), cfg["test_fraction"], cfg["gap"])
    X_tr, y_tr, b_tr = X.iloc[:tr_end], y.iloc[:tr_end], base.iloc[:tr_end]
    X_te, y_te, b_te = X.iloc[te_start:], y.iloc[te_start:], base.iloc[te_start:]

    use_mlflow = os.environ.get("MLFLOW_DISABLED", "0") != "1"
    if use_mlflow:
        tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "file:./mlruns")
        if tracking_uri.startswith("file:") or "://" not in tracking_uri:
            os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        import mlflow
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(cfg["experiment_name"])
        ctx = mlflow.start_run(run_name=version)
    else:
        ctx = nullcontext()

    with ctx as run:
        run_id = run.info.run_id if run else None

        # 1) model selection: walk-forward CV on the training block only
        results = [walk_forward(n, hp, X_tr, y_tr, b_tr, cfg) for n, hp in expand_grid(cfg["candidates"])]
        cv = pd.DataFrame(results).sort_values(["cv_brier", "cv_log_loss"]).reset_index(drop=True)
        best = cv.iloc[0]
        best_name, best_hp = best["model"], json.loads(best["params"])

        # 2) hold-out test, scored once
        m_te = make_pipeline(best_name, best_hp, cfg["seed"]).fit(X_tr, y_tr)
        p_te = clip_probs(m_te.predict_proba(X_te)[:, 1], cfg["prob_clip"])
        test, test_base = score(y_te, p_te), score(y_te, b_te)
        skill = brier_skill(test["brier"], test_base["brier"])
        gate = gate_decision(test["brier"], test_base["brier"], cfg["gate_tolerance"],
                             test["n"], cfg["min_test_rows"])

        # 3) final refit on all labeled rows -> deployable model
        final = make_pipeline(best_name, best_hp, cfg["seed"]).fit(X, y)
        cutoff = lab["date"].iloc[-1].strftime("%Y-%m-%d")
        bundle = {"pipeline": final, "feature_names": feat_cols, "feature_params": fcfg,
                  "prob_clip": cfg["prob_clip"], "model_version": version,
                  "training_cutoff": cutoff, "model_name": best_name, "hyperparameters": best_hp}
        joblib.dump(bundle, ensure_parent(MODEL_PATH))

        metrics = {
            "cv_brier": float(best["cv_brier"]), "cv_baseline_brier": float(best["cv_baseline_brier"]),
            "test_brier": test["brier"], "test_baseline_brier": test_base["brier"],
            "brier_skill_vs_baseline": skill,
            "test_accuracy": test["accuracy"], "test_baseline_accuracy": test_base["accuracy"],
            "test_balanced_accuracy": test["balanced_accuracy"],
            "test_log_loss": test["log_loss"], "test_roc_auc": test["roc_auc"],
            "n_train": int(len(X_tr)), "n_test": int(len(X_te)), "n_final_fit": int(len(X)),
            "gate_passed": gate["passed"],
        }
        manifest = {
            "model_version": version, "model_path": MODEL_PATH, "model_sha256": _sha256(MODEL_PATH),
            "model_family": best_name, "hyperparameters": best_hp,
            "training_cutoff": cutoff, "n_final_fit_rows": int(len(X)),
            "dataset_md5": data_md5, "dataset_sha256": validation["raw_sha256"],
            "dataset_path": validation["raw_path"], "param_hash": param_hash,
            "git_sha": _git_sha(), "mlflow_run_id": run_id,
            "feature_names": feat_cols, "validation_metrics": metrics, "gate": gate,
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        ensure_parent(MANIFEST_PATH).write_text(json.dumps(manifest, indent=2))
        ensure_parent(METRICS_PATH).write_text(json.dumps(metrics, indent=2))
        ensure_parent(CV_PATH)
        cv.to_csv(CV_PATH, index=False)

        if run:
            import mlflow
            flat = _flat({"data_version": data_md5[:12], "model_family": best_name,
                          "hp": best_hp, "features": fcfg,
                          "train": {k: v for k, v in cfg.items() if k != "candidates"}})
            items = list(flat.items())
            for i in range(0, len(items), 50):
                mlflow.log_params(dict(items[i:i + 50]))
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()
                                if isinstance(v, (int, float)) and v is not None and np.isfinite(v)})
            mlflow.set_tags({"model_version": version, "dataset_md5": data_md5,
                             "training_cutoff": cutoff, "gate_passed": str(gate["passed"]),
                             "git_sha": manifest["git_sha"] or "none"})
            for art in (MODEL_PATH, MANIFEST_PATH, CV_PATH, VALIDATION_PATH, "params.yaml"):
                mlflow.log_artifact(art)

    print(f"train: {version} | {best_name} {best_hp}")
    print(f"  CV Brier {best['cv_brier']:.5f} (baseline {best['cv_baseline_brier']:.5f})")
    print(f"  TEST n={test['n']} Brier {test['brier']:.5f} vs baseline {test_base['brier']:.5f} "
          f"-> skill {skill:+.4f} | acc {test['accuracy']:.3f} "
          f"bal_acc {test['balanced_accuracy']} auc {test['roc_auc']}")
    print(f"  gate: {'PASS' if gate['passed'] else 'FAIL'} {gate['reasons']}")
    print(f"  cutoff {cutoff} | mlflow run {run_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
