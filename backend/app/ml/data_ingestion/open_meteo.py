"""Open-Meteo Historical Weather Archive, Forecast, and Geocoding providers."""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List

import httpx
import numpy as np
import pandas as pd

from ...core.config import settings
from .base import STANDARD_COLUMNS, WeatherDataProvider, utc_now_iso

log = logging.getLogger("weathermind.ingestion.open_meteo")

HOURLY_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "apparent_temperature",
    "precipitation",
    "surface_pressure",
    "pressure_msl",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "shortwave_radiation",
    "soil_moisture_0_to_7cm",
]


def _get_with_retry(url: str, params: Dict[str, Any]) -> Dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(settings.http_retries):
        try:
            with httpx.Client(timeout=settings.http_timeout_s) as client:
                r = client.get(url, params=params)
                r.raise_for_status()
                return r.json()
        except Exception as exc:
            last_err = exc
            sleep_s = 0.8 * (2**attempt)
            log.warning("Open-Meteo request failed (attempt %d/%d): %s", attempt + 1, settings.http_retries, exc)
            time.sleep(sleep_s)
    raise RuntimeError(f"Open-Meteo request failed after {settings.http_retries} retries: {last_err}") from last_err


class OpenMeteoArchiveProvider(WeatherDataProvider):
    name = "open_meteo_archive"

    def fetch_historical(
        self,
        location_code: str,
        location_name: str,
        latitude: float,
        longitude: float,
        elevation_m: float,
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        payload = _get_with_retry(
            settings.open_meteo_archive_url,
            {
                "latitude": latitude,
                "longitude": longitude,
                "start_date": start_date,
                "end_date": end_date,
                "hourly": ",".join(HOURLY_VARS),
                "timezone": "UTC",
                "wind_speed_unit": "kmh",
            },
        )
        hourly = payload.get("hourly") or {}
        times = hourly.get("time") or []
        if not times:
            raise ValueError(f"Open-Meteo returned no hourly records for {location_code} ({start_date}..{end_date})")

        collected = utc_now_iso()
        df = pd.DataFrame(
            {
                "location_code": location_code,
                "location_name": location_name,
                "latitude": float(payload.get("latitude", latitude)),
                "longitude": float(payload.get("longitude", longitude)),
                "elevation_m": float(payload.get("elevation", elevation_m)),
                "timestamp": pd.to_datetime(times, utc=True),
                "temperature_c": hourly.get("temperature_2m"),
                "humidity_pct": hourly.get("relative_humidity_2m"),
                "dew_point_c": hourly.get("dew_point_2m"),
                "apparent_temp_c": hourly.get("apparent_temperature"),
                "rainfall_mm": hourly.get("precipitation"),
                "pressure_hpa": hourly.get("surface_pressure"),
                "pressure_msl_hpa": hourly.get("pressure_msl"),
                "wind_speed_kmh": hourly.get("wind_speed_10m"),
                "wind_direction_deg": hourly.get("wind_direction_10m"),
                "wind_gusts_kmh": hourly.get("wind_gusts_10m"),
                "cloud_cover_pct": hourly.get("cloud_cover"),
                "solar_radiation_wm2": hourly.get("shortwave_radiation"),
                "soil_moisture_m3": hourly.get("soil_moisture_0_to_7cm"),
                "source": self.name,
                "collected_at": collected,
            }
        )
        for col in STANDARD_COLUMNS:
            if col not in df.columns:
                df[col] = np.nan
        return df[STANDARD_COLUMNS]


def fetch_live_weather_and_nwp(latitude: float, longitude: float, past_hours: int = 168, forecast_days: int = 7) -> Dict[str, pd.DataFrame]:
    """Retrieve recent observed/assimilated hours + NWP future input features from Open-Meteo Forecast API."""
    payload = _get_with_retry(
        settings.open_meteo_forecast_url,
        {
            "latitude": latitude,
            "longitude": longitude,
            "hourly": ",".join(HOURLY_VARS),
            "past_days": max(1, min(92, (past_hours + 23) // 24)),
            "forecast_days": max(1, min(16, forecast_days)),
            "timezone": "UTC",
            "wind_speed_unit": "kmh",
            "current": "temperature_2m,relative_humidity_2m,apparent_temperature,precipitation,surface_pressure,pressure_msl,cloud_cover,wind_speed_10m,wind_direction_10m,wind_gusts_10m",
        },
    )
    hourly = payload.get("hourly") or {}
    times = pd.to_datetime(hourly.get("time") or [], utc=True)
    df = pd.DataFrame(
        {
            "timestamp": times,
            "latitude": float(payload.get("latitude", latitude)),
            "longitude": float(payload.get("longitude", longitude)),
            "elevation_m": float(payload.get("elevation", 0.0)),
            "temperature_c": hourly.get("temperature_2m"),
            "humidity_pct": hourly.get("relative_humidity_2m"),
            "dew_point_c": hourly.get("dew_point_2m"),
            "apparent_temp_c": hourly.get("apparent_temperature"),
            "rainfall_mm": hourly.get("precipitation"),
            "pressure_hpa": hourly.get("surface_pressure"),
            "pressure_msl_hpa": hourly.get("pressure_msl"),
            "wind_speed_kmh": hourly.get("wind_speed_10m"),
            "wind_direction_deg": hourly.get("wind_direction_10m"),
            "wind_gusts_kmh": hourly.get("wind_gusts_10m"),
            "cloud_cover_pct": hourly.get("cloud_cover"),
            "solar_radiation_wm2": hourly.get("shortwave_radiation"),
            "soil_moisture_m3": hourly.get("soil_moisture_0_to_7cm"),
        }
    )
    now = pd.Timestamp.now(tz="UTC")
    hist = df[df["timestamp"] <= now].tail(past_hours).reset_index(drop=True)
    fut = df[df["timestamp"] > now].reset_index(drop=True)
    return {"history": hist, "future": fut, "current": payload.get("current") or {}, "elevation_m": float(payload.get("elevation", 0.0))}


def geocode_location(query: str, count: int = 5) -> List[Dict[str, Any]]:
    payload = _get_with_retry(settings.open_meteo_geocoding_url, {"name": query, "count": count, "language": "en", "format": "json"})
    return payload.get("results") or []
