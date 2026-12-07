"""Dedicated ML prediction endpoints for temperature, rainfall, humidity, wind, and extreme weather."""
from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..database import get_db
from ..ml.forecasting.engine import ModelNotLoadedError, get_engine
from ..schemas.weather import WeatherObservationInput
from ..services.weather_service import get_location_meta, load_recent_history

router = APIRouter(prefix="/predictions", tags=["predictions"])


def _build_input_history(req: WeatherObservationInput, db: Session) -> pd.DataFrame:
    meta = get_location_meta(db, req.location_code, req.latitude, req.longitude)
    if req.use_live_context:
        bundle = load_recent_history(meta["code"], meta["latitude"], meta["longitude"], meta["elevation_m"], past_hours=168, forecast_days=1)
        hist = bundle["history"].copy()
    else:
        hist = pd.DataFrame(
            [
                {
                    "location_code": meta["code"],
                    "latitude": meta["latitude"],
                    "longitude": meta["longitude"],
                    "elevation_m": meta["elevation_m"],
                    "timestamp": pd.Timestamp.now(tz="UTC"),
                    "temperature_c": req.temperature_c if req.temperature_c is not None else 30.0,
                    "humidity_pct": req.humidity_pct if req.humidity_pct is not None else 70.0,
                    "dew_point_c": req.dew_point_c,
                    "rainfall_mm": req.rainfall_mm if req.rainfall_mm is not None else 0.0,
                    "pressure_hpa": req.pressure_hpa if req.pressure_hpa is not None else 1010.0,
                    "wind_speed_kmh": req.wind_speed_kmh if req.wind_speed_kmh is not None else 12.0,
                    "wind_direction_deg": req.wind_direction_deg if req.wind_direction_deg is not None else 140.0,
                    "cloud_cover_pct": req.cloud_cover_pct if req.cloud_cover_pct is not None else 45.0,
                    "solar_radiation_wm2": req.solar_radiation_wm2 if req.solar_radiation_wm2 is not None else 350.0,
                }
            ]
        )
    # Apply any user-supplied overrides onto the latest observation row
    idx = hist.index[-1]
    overrides = {
        "temperature_c": req.temperature_c,
        "humidity_pct": req.humidity_pct,
        "dew_point_c": req.dew_point_c,
        "rainfall_mm": req.rainfall_mm,
        "pressure_hpa": req.pressure_hpa,
        "wind_speed_kmh": req.wind_speed_kmh,
        "wind_direction_deg": req.wind_direction_deg,
        "cloud_cover_pct": req.cloud_cover_pct,
        "solar_radiation_wm2": req.solar_radiation_wm2,
    }
    for k, v in overrides.items():
        if v is not None:
            hist.loc[idx, k] = v
    return hist


def _run_predict(req: WeatherObservationInput, db: Session):
    try:
        engine = get_engine()
    except ModelNotLoadedError as exc:
        raise HTTPException(503, str(exc)) from exc
    hist = _build_input_history(req, db)
    return engine.predict_single_state(hist, include_shap=True)


@router.post("/temperature")
def predict_temperature(req: WeatherObservationInput, db: Session = Depends(get_db)):
    out = _run_predict(req, db)
    p = out["predictions"]
    return {
        "model_version": out["model_version"],
        "temperature_c": p["temperature_c"],
        "uncertainty_c": p["temperature_uncertainty_c"],
        "tmax_24h_c": p["tmax_24h_c"],
        "tmin_24h_c": p["tmin_24h_c"],
        "explainability": out.get("explainability", {}).get("temperature"),
    }


@router.post("/rainfall")
def predict_rainfall(req: WeatherObservationInput, db: Session = Depends(get_db)):
    out = _run_predict(req, db)
    p = out["predictions"]
    return {
        "model_version": out["model_version"],
        "rainfall_mm": p["rainfall_mm"],
        "uncertainty_mm": p["rainfall_uncertainty_mm"],
        "rainfall_probability": p["rainfall_probability"],
        "explainability": out.get("explainability", {}).get("rainfall"),
    }


@router.post("/humidity")
def predict_humidity(req: WeatherObservationInput, db: Session = Depends(get_db)):
    out = _run_predict(req, db)
    p = out["predictions"]
    return {
        "model_version": out["model_version"],
        "humidity_pct": p["humidity_pct"],
        "uncertainty_pct": p["humidity_uncertainty_pct"],
        "pressure_hpa": p["pressure_hpa"],
        "pressure_uncertainty_hpa": p["pressure_uncertainty_hpa"],
    }


@router.post("/wind")
def predict_wind(req: WeatherObservationInput, db: Session = Depends(get_db)):
    out = _run_predict(req, db)
    p = out["predictions"]
    return {
        "model_version": out["model_version"],
        "wind_speed_kmh": p["wind_speed_kmh"],
        "uncertainty_kmh": p["wind_uncertainty_kmh"],
        "wind_direction_deg": p["wind_direction_deg"],
    }


@router.post("/extreme-weather")
def predict_extreme_weather(req: WeatherObservationInput, db: Session = Depends(get_db)):
    out = _run_predict(req, db)
    return {
        "model_version": out["model_version"],
        "extreme_weather": out["extreme_weather"],
        "anomaly": out["anomaly"],
    }


@router.post("/explain")
def explain_full_prediction(req: WeatherObservationInput, db: Session = Depends(get_db)):
    return _run_predict(req, db)
