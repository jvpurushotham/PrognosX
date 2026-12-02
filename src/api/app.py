"""
PrognosX — FastAPI Application (Phase 12)
=========================================
Serves the trained models from the production inference pipeline.

    GET  /health            liveness + which variants are loaded (works with no models)
    GET  /model/info        model names, versions, horizons per loaded variant
    POST /predict           RUL + failure risk + survival + risk level + recommendation
    POST /predict/rul       RUL only
    POST /predict/failure   failure probabilities, risk level, (optional) risk factors
    POST /predict/survival  survival / failure-probability curve

Run:  uvicorn src.api.app:app --reload        (docs at http://127.0.0.1:8001/docs)

Status codes: 422 invalid payload/history, 404 unknown variant name,
503 models for that variant have not been trained yet.
"""
import importlib
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, create_model

from src.config.config import (
    API_VARIANTS,
    API_VERSION,
    DATASET_VARIANTS,
    DEFAULT_VARIANT,
    MAX_HISTORY_CYCLES,
    MODELS_DIR,
    SENSOR_COLUMNS,
    SETTING_COLUMNS,
)
from src.utils.logger import get_logger

logger = get_logger("prognosx.api")

_inference = importlib.import_module("src.pipelines.inference-pipeline")
InferencePipeline = _inference.InferencePipeline
InvalidHistoryError = _inference.InvalidHistoryError
ModelsNotFoundError = _inference.ModelsNotFoundError


# ----------------------------------------------------------------------
# Schemas
# ----------------------------------------------------------------------
_reading_fields: Dict[str, Any] = {
    "time_in_cycles": (int, Field(..., ge=1, description="Operating cycle number of this reading")),
}
for _col in SETTING_COLUMNS + SENSOR_COLUMNS:
    _reading_fields[_col] = (float, Field(..., allow_inf_nan=False))

SensorReading = create_model(
    "SensorReading", __config__=ConfigDict(extra="forbid"), **_reading_fields
)
SensorReading.__doc__ = "One cycle of readings: 3 operational settings + 21 sensors (C-MAPSS layout)."


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    machine_id: Optional[str] = Field(None, max_length=64, description="Your identifier for the machine")
    variant: Optional[str] = Field(None, description="Dataset/model family, e.g. FD001. Defaults to the server default.")
    readings: List[SensorReading] = Field(  # type: ignore[valid-type]
        ..., min_length=1, max_length=MAX_HISTORY_CYCLES,
        description="Chronological sensor history of the machine (the more of its life the better).",
    )
    explain: bool = Field(False, description="Add top risk factors (SHAP)")
    top_n: int = Field(5, ge=1, le=10)


class HealthResponse(BaseModel):
    status: str
    version: str
    models_loaded: bool
    loaded_variants: List[str]
    available_variants: List[str]


# ----------------------------------------------------------------------
# App factory
# ----------------------------------------------------------------------
def create_app(models_dir: Optional[Path] = None, variants: Optional[List[str]] = None) -> FastAPI:
    models_dir = Path(models_dir or os.getenv("PROGNOSX_MODELS_DIR", MODELS_DIR))
    preload = list(variants if variants is not None else API_VARIANTS)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        for v in preload:
            _load_variant(app, v)
        logger.info("API ready. Loaded variants: %s", sorted(app.state.pipelines))
        yield

    app = FastAPI(
        title="PrognosX API",
        description="Predictive maintenance for turbofan engines: remaining useful life, "
                    "failure risk and survival analysis (NASA C-MAPSS).",
        version=API_VERSION,
        lifespan=lifespan,
    )
    app.state.pipelines = {}
    app.state.models_dir = models_dir

    # Browser dashboard, served by the same origin as the prediction API.
    frontend_dir = Path(__file__).with_name("static")
    if frontend_dir.is_dir():
        app.mount("/ui", StaticFiles(directory=frontend_dir, html=True), name="frontend")

    # -- helpers ---------------------------------------------------------
    def _load_variant(app_: FastAPI, variant: str) -> Optional[Any]:
        try:
            pipe = InferencePipeline.load(variant, app_.state.models_dir)
        except ModelsNotFoundError as exc:
            logger.warning("No models for %s: %s", variant, exc)
            return None
        except Exception:  # a corrupt artifact must not stop the whole API
            logger.exception("Failed to load models for %s", variant)
            return None
        app_.state.pipelines[variant] = pipe
        return pipe

    def _pipeline(variant: Optional[str]):
        variant = (variant or DEFAULT_VARIANT).upper()
        if variant not in DATASET_VARIANTS:
            raise HTTPException(404, f"Unknown variant '{variant}'. Available: {list(DATASET_VARIANTS)}")
        pipe = app.state.pipelines.get(variant) or _load_variant(app, variant)
        if pipe is None:
            raise HTTPException(
                503,
                f"No trained models for {variant}. Train them first: "
                f"python -m src.pipelines.training-pipeline --variant {variant}",
            )
        return pipe

    def _score(req: PredictRequest) -> Dict:
        pipe = _pipeline(req.variant)
        import pandas as pd

        history = pd.DataFrame([r.model_dump() for r in req.readings])
        try:
            return pipe.predict(history, explain=req.explain, top_n=req.top_n, machine_id=req.machine_id)
        except InvalidHistoryError as exc:
            raise HTTPException(422, str(exc))

    # -- middleware / errors ---------------------------------------------
    @app.middleware("http")
    async def add_request_id_and_timing(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        start = time.perf_counter()
        response = await call_next(request)
        ms = (time.perf_counter() - start) * 1000
        response.headers["X-Request-ID"] = rid
        response.headers["X-Process-Time-ms"] = f"{ms:.1f}"
        logger.info("%s %s -> %s in %.0f ms [%s]", request.method, request.url.path, response.status_code, ms, rid)
        return response

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        logger.exception("Unhandled error on %s", request.url.path)
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})

    # -- endpoints -------------------------------------------------------
    @app.get("/", include_in_schema=False)
    def root():
        return {"service": "PrognosX", "version": API_VERSION, "docs": "/docs", "health": "/health"}

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health():
        loaded = sorted(app.state.pipelines)
        return HealthResponse(status="ok", version=API_VERSION, models_loaded=bool(loaded),
                              loaded_variants=loaded, available_variants=list(DATASET_VARIANTS))

    @app.get("/model/info", tags=["system"])
    def model_info(variant: Optional[str] = None):
        if variant:
            return _pipeline(variant).model_info
        if not app.state.pipelines:
            raise HTTPException(503, "No models loaded. Train a variant first "
                                     "(python -m src.pipelines.training-pipeline --variant FD001).")
        return {v: p.model_info for v, p in sorted(app.state.pipelines.items())}

    @app.post("/predict", tags=["prediction"])
    def predict(req: PredictRequest):
        return _score(req)

    @app.post("/predict/rul", tags=["prediction"])
    def predict_rul(req: PredictRequest):
        r = _score(req)
        return {k: r[k] for k in ("machine_id", "variant", "cycles_observed", "current_cycle", "rul", "warnings")}

    @app.post("/predict/failure", tags=["prediction"])
    def predict_failure(req: PredictRequest):
        r = _score(req)
        return {k: r[k] for k in ("machine_id", "variant", "current_cycle", "failure", "risk_level",
                                  "risk_basis", "recommendation", "top_risk_factors", "warnings")}

    @app.post("/predict/survival", tags=["prediction"])
    def predict_survival(req: PredictRequest):
        r = _score(req)
        if r["survival"] is None:
            raise HTTPException(503, f"No survival model available for {r['variant']}.")
        return {"machine_id": r["machine_id"], "variant": r["variant"], "current_cycle": r["current_cycle"],
                "survival": r["survival"], "warnings": r["warnings"]}

    return app


app = create_app()

if __name__ == "__main__":  # python -m src.api.app
    import uvicorn

    from src.config.config import API_HOST, API_PORT

    uvicorn.run("src.api.app:app", host=API_HOST, port=API_PORT)
