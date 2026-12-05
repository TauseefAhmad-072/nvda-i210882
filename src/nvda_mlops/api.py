"""Lightweight FastAPI service for the NVDA MLOps direction pipeline."""
from __future__ import annotations

import os
import threading
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from . import __version__
from .config import PARAMS_PATH, load_params
from .data import CLEAN_PATH, read_clean, validate_bars
from .predict import InsufficientHistory, load_model, predict_latest
from .train import MODEL_PATH

REQUIRED_BUNDLE_KEYS = {
    "pipeline",
    "feature_names",
    "feature_params",
    "prob_clip",
    "model_version",
}


class HealthResponse(BaseModel):
    service: str
    status: str
    version: str


class ReadyResponse(BaseModel):
    ready: bool
    status: str
    reason: str | None = None
    model_path: str
    params_path: str
    model_version: str | None = None


class OHLCVBar(BaseModel):
    date: str = Field(..., description="Session date in YYYY-MM-DD (or M/D/YYYY) format.")
    open: float = Field(..., gt=0)
    high: float = Field(..., gt=0)
    low: float = Field(..., gt=0)
    close: float = Field(..., gt=0)
    volume: int = Field(..., ge=0)


class PredictionRequest(BaseModel):
    bars: list[OHLCVBar] = Field(
        ...,
        min_length=1,
        description="Chronological OHLCV bars with enough history for rolling features.",
    )


class PredictionResponse(BaseModel):
    as_of: str
    direction: Literal["UP", "DOWN"]
    probability_up: float
    confidence: float
    model_version: str
    predicted_at: str


class AgentStatusResponse(BaseModel):
    status: Literal["NOT_CONFIGURED"]
    configured: bool
    detail: str


class _MetricsStore:
    """Thread-safe in-memory request counters and latency accumulator."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests_total = 0
        self.errors_total = 0
        self.duration_seconds_sum = 0.0
        self.by_route: dict[tuple[str, str, int], int] = defaultdict(int)

    def record(self, method: str, path: str, status: int, elapsed: float) -> None:
        with self._lock:
            self.requests_total += 1
            if status >= 400:
                self.errors_total += 1
            self.duration_seconds_sum += elapsed
            self.by_route[(method, path, status)] += 1

    def to_prometheus(self) -> str:
        with self._lock:
            lines = [
                "# HELP nvda_api_requests_total Total HTTP requests handled.",
                "# TYPE nvda_api_requests_total counter",
                f"nvda_api_requests_total {self.requests_total}",
                "# HELP nvda_api_errors_total Total HTTP requests returning status >= 400 or raising.",
                "# TYPE nvda_api_errors_total counter",
                f"nvda_api_errors_total {self.errors_total}",
                "# HELP nvda_api_request_duration_seconds_sum Cumulative request latency in seconds.",
                "# TYPE nvda_api_request_duration_seconds_sum counter",
                f"nvda_api_request_duration_seconds_sum {self.duration_seconds_sum:.6f}",
                "# HELP nvda_api_request_duration_seconds_count Count of timed HTTP requests.",
                "# TYPE nvda_api_request_duration_seconds_count counter",
                f"nvda_api_request_duration_seconds_count {self.requests_total}",
                "# HELP nvda_api_route_requests_total HTTP requests by method, path, and status.",
                "# TYPE nvda_api_route_requests_total counter",
            ]
            for (method, path, status), count in sorted(self.by_route.items()):
                esc_path = path.replace('"', '\\"')
                lines.append(
                    f'nvda_api_route_requests_total{{method="{method}",path="{esc_path}",status="{status}"}} {count}'
                )
        return "\n".join(lines) + "\n"


def get_settings() -> dict[str, str]:
    """Read runtime artifact paths from environment variables with repo defaults."""
    return {
        "model_path": os.environ.get("MODEL_PATH", MODEL_PATH),
        "clean_path": os.environ.get("CLEAN_PATH", CLEAN_PATH),
        "params_path": os.environ.get("PARAMS_PATH", PARAMS_PATH),
    }


def _validate_bundle(bundle: object) -> dict:
    if not isinstance(bundle, dict) or not REQUIRED_BUNDLE_KEYS.issubset(bundle):
        missing = sorted(REQUIRED_BUNDLE_KEYS - set(bundle)) if isinstance(bundle, dict) else ["dict"]
        raise ValueError(f"invalid model bundle; missing keys: {missing}")
    if not hasattr(bundle["pipeline"], "predict_proba"):
        raise ValueError("invalid model bundle; pipeline lacks predict_proba")
    return bundle


def _get_cached_bundle(application: FastAPI, model_path: str) -> dict:
    model_file = Path(model_path)
    if not model_file.is_file():
        raise FileNotFoundError(f"model artifact not found: {model_file}")

    resolved = str(model_file.resolve())
    mtime_ns = model_file.stat().st_mtime_ns
    cache = getattr(application.state, "model_cache", None)
    if cache is not None and cache["path"] == resolved and cache["mtime_ns"] == mtime_ns:
        return cache["bundle"]

    bundle = _validate_bundle(load_model(str(model_file)))
    application.state.model_cache = {
        "path": resolved,
        "mtime_ns": mtime_ns,
        "bundle": bundle,
    }
    return bundle


def _check_readiness(application: FastAPI, settings: dict[str, str]) -> ReadyResponse:
    params_file = Path(settings["params_path"])
    model_file = Path(settings["model_path"])

    if not params_file.is_file():
        return ReadyResponse(
            ready=False,
            status="not_ready",
            reason=f"params file not found: {params_file}",
            model_path=str(model_file),
            params_path=str(params_file),
        )
    try:
        load_params(params_file)
    except Exception as exc:
        return ReadyResponse(
            ready=False,
            status="not_ready",
            reason=f"failed to load params: {exc}",
            model_path=str(model_file),
            params_path=str(params_file),
        )

    try:
        bundle = _get_cached_bundle(application, str(model_file))
    except FileNotFoundError as exc:
        return ReadyResponse(
            ready=False,
            status="not_ready",
            reason=str(exc),
            model_path=str(model_file),
            params_path=str(params_file),
        )
    except Exception as exc:
        return ReadyResponse(
            ready=False,
            status="not_ready",
            reason=f"invalid model artifact: {exc}",
            model_path=str(model_file),
            params_path=str(params_file),
        )

    return ReadyResponse(
        ready=True,
        status="ready",
        reason=None,
        model_path=str(model_file),
        params_path=str(params_file),
        model_version=str(bundle["model_version"]),
    )


def _format_prediction(out: dict) -> PredictionResponse:
    p = float(out["probability_up"])
    return PredictionResponse(
        as_of=out["as_of"],
        direction=out["direction"],
        probability_up=p,
        confidence=round(max(p, 1.0 - p), 6),
        model_version=str(out["model_version"]),
        predicted_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )


@asynccontextmanager
async def _lifespan(application: FastAPI):
    application.state.model_cache = None
    settings = get_settings()
    if Path(settings["model_path"]).is_file():
        try:
            _get_cached_bundle(application, settings["model_path"])
        except Exception:
            # Keep startup non-fatal so /health stays up and /ready reports 503.
            pass
    yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    application = FastAPI(
        title="NVDA MLOps Prediction API",
        version=__version__,
        description="REST API for NVDA next-session direction prediction.",
        lifespan=_lifespan,
    )
    application.state.metrics = _MetricsStore()

    @application.middleware("http")
    async def _track_metrics(request: Request, call_next):
        start = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            route = request.scope.get("route")
            path = route.path if route is not None else request.url.path
            request.app.state.metrics.record(
                request.method,
                path,
                status_code,
                time.perf_counter() - start,
            )

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        """Liveness probe; does not load the ML model."""
        return HealthResponse(service="nvda-mlops-api", status="ok", version=__version__)

    @application.get(
        "/ready",
        response_model=ReadyResponse,
        responses={503: {"model": ReadyResponse}},
        tags=["system"],
    )
    def ready(request: Request):
        """Readiness probe checking configuration and cached model artifact."""
        status = _check_readiness(request.app, get_settings())
        if not status.ready:
            return JSONResponse(status_code=503, content=status.model_dump())
        return status

    @application.get("/prediction/latest", response_model=PredictionResponse, tags=["prediction"])
    def prediction_latest(request: Request) -> PredictionResponse:
        """Score the latest row of the clean NVDA dataset using the cached model bundle."""
        settings = get_settings()
        try:
            bundle = _get_cached_bundle(request.app, settings["model_path"])
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"invalid model artifact: {exc}") from exc

        clean_file = Path(settings["clean_path"])
        if not clean_file.is_file():
            raise HTTPException(status_code=503, detail=f"clean data file not found: {clean_file}")
        try:
            clean_df = read_clean(str(clean_file))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"failed to read clean data: {exc}") from exc

        if clean_df.empty:
            raise HTTPException(status_code=422, detail="clean dataset is empty")

        try:
            out = predict_latest(bundle, clean_df)
        except InsufficientHistory as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return _format_prediction(out)

    @application.post("/prediction", response_model=PredictionResponse, tags=["prediction"])
    def prediction_custom(payload: PredictionRequest, request: Request) -> PredictionResponse:
        """Validate OHLCV bar history and score the latest bar via the existing pipeline."""
        settings = get_settings()
        try:
            bundle = _get_cached_bundle(request.app, settings["model_path"])
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"invalid model artifact: {exc}") from exc

        max_gap_days = 10
        max_abs_log_move = 0.40
        params_file = Path(settings["params_path"])
        if params_file.is_file():
            try:
                dcfg = load_params(params_file).get("data", {})
                max_gap_days = int(dcfg.get("max_gap_days", max_gap_days))
                max_abs_log_move = float(dcfg.get("max_abs_log_move", max_abs_log_move))
            except Exception:
                pass

        raw_df = pd.DataFrame([b.model_dump() for b in payload.bars])
        clean_df, report = validate_bars(
            raw_df,
            max_gap_days=max_gap_days,
            max_abs_log_move=max_abs_log_move,
        )
        if report["n_invalid_rows"] > 0 or clean_df.empty:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "invalid OHLCV bar(s) supplied",
                    "rule_violations": report["rule_violations"],
                },
            )

        try:
            out = predict_latest(bundle, clean_df)
        except InsufficientHistory as exc:
            raise HTTPException(
                status_code=422,
                detail=f"{exc}; supply enough historical bars for rolling features",
            ) from exc
        return _format_prediction(out)

    @application.get("/metrics", tags=["monitoring"])
    def metrics(request: Request) -> PlainTextResponse:
        """Expose lightweight request, error, and latency metrics in Prometheus format."""
        return PlainTextResponse(
            content=request.app.state.metrics.to_prometheus(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @application.get("/agent/status", response_model=AgentStatusResponse, tags=["agent"])
    def agent_status() -> AgentStatusResponse:
        """Honest placeholder until an autonomous agent is integrated."""
        return AgentStatusResponse(
            status="NOT_CONFIGURED",
            configured=False,
            detail="Autonomous agent integration is not configured yet.",
        )

    return application


app = create_app()
