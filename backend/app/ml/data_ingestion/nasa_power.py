"""NASA POWER hourly meteorological data provider."""
from __future__ import annotations

import logging
import time
from typing import Any, Dict

import httpx
import numpy as np
import pandas as pd

from ...core.config import settings
from .base import STANDARD_COLUMNS, WeatherDataProvider, utc_now_iso

log = logging.getLogger("weathermind.ingestion.nasa_power")

NASA_PARAMS = ["T2M", "RH2M", "T2MDEW", "PRECTOTCORR", "PS", "WS10M", "WD10M", "ALLSKY_SFC_SW_DWN", "CLOUD_AMT"]


class NasaPowerProvider(WeatherDataProvider):
    name = "nasa_power"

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
        start_compact = start_date.replace("-", "")
        end_compact = end_date.replace("-", "")
        params = {
            "parameters": ",".join(NASA_PARAMS),
            "community": "RE",
            "longitude": longitude,
            "latitude": latitude,
            "start": start_compact,
            "end": end_compact,
            "format": "JSON",
            "time-standard": "UTC",
        }
        payload: Dict[str, Any] = {}
        last_err: Exception | None = None
        for attempt in range(settings.http_retries):
            try:
                with httpx.Client(timeout=settings.http_timeout_s) as client:
                    r = client.get(settings.nasa_power_url, params=params)
                    r.raise_for_status()
                    payload = r.json()
                    break
            except Exception as exc:
                last_err = exc
                log.warning("NASA POWER attempt %d failed: %s", attempt + 1, exc)
                time.sleep(0.8 * (2**attempt))
        else:
            raise RuntimeError(f"NASA POWER request failed: {last_err}") from last_err

        param_data = (payload.get("properties") or {}).get("parameter") or {}
        if not param_data or "T2M" not in param_data:
            raise ValueError(f"NASA POWER returned empty parameters for {location_code}")

        keys = sorted(param_data["T2M"].keys())
        ts = pd.to_datetime(keys, format="%Y%m%d%H", utc=True)

        def _series(name: str, scale: float = 1.0) -> np.ndarray:
            d = param_data.get(name, {})
            arr = np.array([d.get(k, -999.0) for k in keys], dtype=float)
            # NASA POWER marks missing values as -999; preserve as NaN (never fabricate)
            arr[arr <= -900.0] = np.nan
            return arr * scale

        coords = (payload.get("geometry") or {}).get("coordinates") or [longitude, latitude, elevation_m]
        collected = utc_now_iso()
        df = pd.DataFrame(
            {
                "location_code": location_code,
                "location_name": location_name,
                "latitude": float(coords[1]),
                "longitude": float(coords[0]),
                "elevation_m": float(coords[2]) if len(coords) > 2 else elevation_m,
                "timestamp": ts,
                "temperature_c": _series("T2M"),
                "humidity_pct": _series("RH2M"),
                "dew_point_c": _series("T2MDEW"),
                "apparent_temp_c": np.nan,
                "rainfall_mm": _series("PRECTOTCORR"),
                # NASA PS is in kPa -> convert to hPa (* 10)
                "pressure_hpa": _series("PS", scale=10.0),
                "pressure_msl_hpa": np.nan,
                # NASA WS10M is in m/s -> convert to km/h (* 3.6)
                "wind_speed_kmh": _series("WS10M", scale=3.6),
                "wind_direction_deg": _series("WD10M"),
                "wind_gusts_kmh": np.nan,
                "cloud_cover_pct": _series("CLOUD_AMT"),
                "solar_radiation_wm2": _series("ALLSKY_SFC_SW_DWN"),
                "soil_moisture_m3": np.nan,
                "source": self.name,
                "collected_at": collected,
            }
        )
        return df[STANDARD_COLUMNS]
