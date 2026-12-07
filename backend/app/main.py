"""WeatherMind AI FastAPI entry point."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .api import analytics, auth, data_api, locations, models_api, predictions, weather
from .core.config import settings
from .database import SessionLocal, db_diagnostics, init_db
from .ml.data_ingestion.pipeline import get_provider_status
from .ml.forecasting.engine import ModelNotLoadedError, get_engine
from .services.weather_service import seed_initial_db_state

log = logging.getLogger("weathermind")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db(allow_sqlite_dev_fallback=True)
    db = SessionLocal()
    try:
        seed_initial_db_state(db)
    finally:
        db.close()
    try:
        eng = get_engine()
        log.info("Loaded WeatherMindEngine active version: %s", eng.version)
    except ModelNotLoadedError as exc:
        log.warning("Model engine not loaded on startup: %s", exc)
    yield


app = FastAPI(
    title="WeatherMind AI API",
    version="1.0.0",
    description="End-to-End Machine Learning Weather Forecasting & Meteorological Intelligence Platform",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

for router in (
    auth.router,
    locations.router,
    weather.router,
    predictions.router,
    models_api.router,
    analytics.router,
    data_api.router,
):
    app.include_router(router, prefix="/api")

settings.reports_dir.mkdir(parents=True, exist_ok=True)
app.mount("/reports", StaticFiles(directory=str(settings.reports_dir)), name="reports")


@app.get("/api/health")
def health():
    model_ready = False
    active_version = None
    try:
        eng = get_engine()
        model_ready = True
        active_version = eng.version
    except ModelNotLoadedError:
        pass

    return {
        "status": "ok",
        "app": settings.app_name,
        "model_ready": model_ready,
        "active_model_version": active_version,
        "database": db_diagnostics(),
        "providers": get_provider_status(),
        "time": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/")
def root():
    return {"name": settings.app_name, "docs": "/docs", "health": "/api/health"}
