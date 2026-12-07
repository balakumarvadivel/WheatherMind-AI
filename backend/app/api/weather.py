"""Weather current, history, and ML forecast endpoints."""
from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from ..core.config import settings
from ..database import get_db
from ..ml.forecasting.engine import ModelNotLoadedError, get_engine
from ..services.weather_service import get_location_meta, load_recent_history, persist_forecast_and_alerts

router = APIRouter(prefix="/weather", tags=["weather"])


@router.get("/current")
def current_weather(
    location_code: str | None = None,
    lat: float | None = Query(None, ge=-90, le=90),
    lon: float | None = Query(None, ge=-180, le=180),
    db: Session = Depends(get_db),
):
    meta = get_location_meta(db, location_code, lat, lon)
    bundle = load_recent_history(meta["code"], meta["latitude"], meta["longitude"], meta["elevation_m"], past_hours=72, forecast_days=2)
    hist = bundle["history"]
    last = hist.iloc[-1]
    return {
        "location": meta,
        "data_mode": bundle["data_mode"],
        "current": bundle["current"],
        "latest_hourly": {
            "timestamp": pd.Timestamp(last["timestamp"]).isoformat(),
            "temperature_c": float(last["temperature_c"]),
            "humidity_pct": float(last["humidity_pct"]),
            "rainfall_mm": float(last["rainfall_mm"]),
            "pressure_hpa": float(last["pressure_hpa"]),
            "wind_speed_kmh": float(last["wind_speed_kmh"]),
            "wind_direction_deg": float(last.get("wind_direction_deg", 0.0)),
            "cloud_cover_pct": float(last.get("cloud_cover_pct", 0.0)),
        },
        "recent_24h": [
            {
                "timestamp": pd.Timestamp(r["timestamp"]).isoformat(),
                "temperature_c": round(float(r["temperature_c"]), 2),
                "humidity_pct": round(float(r["humidity_pct"]), 1),
                "rainfall_mm": round(float(r["rainfall_mm"]), 2),
                "pressure_hpa": round(float(r["pressure_hpa"]), 1),
                "wind_speed_kmh": round(float(r["wind_speed_kmh"]), 1),
            }
            for _, r in hist.tail(24).iterrows()
        ],
    }


@router.get("/history")
def weather_history(
    location_code: str = "TN-CHN",
    start_date: str | None = None,
    end_date: str | None = None,
    limit: int = Query(500, ge=10, le=5000),
    db: Session = Depends(get_db),
):
    proc_path = settings.processed_dir / "observations_processed.parquet"
    if not proc_path.exists():
        raise HTTPException(503, "Processed dataset not available yet. Run ingestion & preprocessing.")
    df = pd.read_parquet(proc_path)
    sub = df[df["location_code"] == location_code].copy()
    if sub.empty:
        raise HTTPException(404, f"No historical records for location '{location_code}'")
    sub["timestamp"] = pd.to_datetime(sub["timestamp"], utc=True)
    if start_date:
        sub = sub[sub["timestamp"] >= pd.to_datetime(start_date, utc=True)]
    if end_date:
        sub = sub[sub["timestamp"] <= pd.to_datetime(end_date, utc=True)]
    sub = sub.sort_values("timestamp")
    total_rows = len(sub)
    if total_rows > limit:
        # Thin evenly across range or take recent slice
        sub = sub.tail(limit)

    records = [
        {
            "timestamp": pd.Timestamp(r["timestamp"]).isoformat(),
            "temperature_c": round(float(r["temperature_c"]), 2),
            "humidity_pct": round(float(r["humidity_pct"]), 1),
            "rainfall_mm": round(float(r["rainfall_mm"]), 2),
            "pressure_hpa": round(float(r["pressure_hpa"]), 1),
            "wind_speed_kmh": round(float(r["wind_speed_kmh"]), 1),
            "wind_direction_deg": round(float(r.get("wind_direction_deg", 0.0)), 1),
            "cloud_cover_pct": round(float(r.get("cloud_cover_pct", 0.0)), 1),
        }
        for _, r in sub.iterrows()
    ]
    return {"location_code": location_code, "total_matching": total_rows, "returned": len(records), "observations": records}


@router.get("/forecast")
def weather_forecast(
    location_code: str | None = None,
    lat: float | None = Query(None, ge=-90, le=90),
    lon: float | None = Query(None, ge=-180, le=180),
    persist: bool = True,
    db: Session = Depends(get_db),
):
    meta = get_location_meta(db, location_code, lat, lon)
    try:
        engine = get_engine()
    except ModelNotLoadedError as exc:
        raise HTTPException(503, str(exc)) from exc
    bundle = load_recent_history(meta["code"], meta["latitude"], meta["longitude"], meta["elevation_m"], past_hours=168, forecast_days=7)
    fc = engine.generate_forecast(bundle["history"], bundle["future"])
    if persist and meta.get("id") is not None:
        persist_forecast_and_alerts(db, meta["id"], meta["code"], fc)
    return {
        "location": meta,
        "data_mode": bundle["data_mode"],
        **fc,
    }
