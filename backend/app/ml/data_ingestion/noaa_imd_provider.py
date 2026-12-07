"""NOAA Climate Data Online (CDO) and India Meteorological Department (IMD) ingestion adapters."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import httpx
import numpy as np
import pandas as pd

from ...core.config import settings
from .base import STANDARD_COLUMNS, WeatherDataProvider, utc_now_iso


class NoaaCdoProvider(WeatherDataProvider):
    name = "noaa_cdo"

    def is_configured(self) -> bool:
        return bool(settings.noaa_cdo_token)

    def fetch_historical(
        self,
        location_code: str,
        location_name: str,
        latitude: float,
        longitude: float,
        elevation_m: float,
        start_date: str,
        end_date: str,
        station_id: Optional[str] = None,
    ) -> pd.DataFrame:
        if not self.is_configured():
            raise RuntimeError("NOAA CDO requires NOAA_CDO_TOKEN in .env")
        headers = {"token": settings.noaa_cdo_token}
        with httpx.Client(timeout=settings.http_timeout_s, headers=headers) as client:
            if not station_id:
                bbox = f"{latitude - 0.5},{longitude - 0.5},{latitude + 0.5},{longitude + 0.5}"
                st = client.get("https://www.ncei.noaa.gov/cdo-web/api/v2/stations", params={"extent": bbox, "limit": 5}).json()
                results = st.get("results") or []
                if not results:
                    raise ValueError(f"No NOAA CDO stations found near ({latitude}, {longitude})")
                station_id = results[0]["id"]
            r = client.get(
                "https://www.ncei.noaa.gov/cdo-web/api/v2/data",
                params={"datasetid": "GHCND", "stationid": station_id, "startdate": start_date, "enddate": end_date, "units": "metric", "limit": 1000},
            )
            r.raise_for_status()
            rows = r.json().get("results") or []
        if not rows:
            raise ValueError(f"NOAA CDO returned no data for {station_id}")
        raw = pd.DataFrame(rows)
        piv = raw.pivot_table(index="date", columns="datatype", values="value", aggfunc="mean").reset_index()
        out = pd.DataFrame(
            {
                "location_code": location_code,
                "location_name": location_name,
                "latitude": latitude,
                "longitude": longitude,
                "elevation_m": elevation_m,
                "timestamp": pd.to_datetime(piv["date"], utc=True),
                "temperature_c": piv.get("TAVG", (piv.get("TMAX", np.nan) + piv.get("TMIN", np.nan)) / 2.0),
                "humidity_pct": np.nan,
                "dew_point_c": np.nan,
                "apparent_temp_c": np.nan,
                "rainfall_mm": piv.get("PRCP", np.nan),
                "pressure_hpa": np.nan,
                "pressure_msl_hpa": np.nan,
                "wind_speed_kmh": piv.get("AWND", np.nan) * 3.6 if "AWND" in piv else np.nan,
                "wind_direction_deg": np.nan,
                "wind_gusts_kmh": np.nan,
                "cloud_cover_pct": np.nan,
                "solar_radiation_wm2": np.nan,
                "soil_moisture_m3": np.nan,
                "source": self.name,
                "collected_at": utc_now_iso(),
            }
        )
        return out[STANDARD_COLUMNS]


class ImdProvider(WeatherDataProvider):
    """IMD station CSV / API adapter (supports configurable IMD_API_BASE_URL or local IMD CSV archives)."""

    name = "imd"

    def is_configured(self) -> bool:
        return bool(settings.imd_api_base_url)

    def load_local_csv(
        self,
        csv_path: Path,
        location_code: str,
        location_name: str,
        latitude: float,
        longitude: float,
        elevation_m: float,
    ) -> pd.DataFrame:
        df = pd.read_csv(csv_path)
        ts_col = next((c for c in ("timestamp", "date", "DATE", "dt") if c in df.columns), None)
        if not ts_col:
            raise ValueError(f"IMD CSV {csv_path} must include a timestamp/date column")
        out = pd.DataFrame(
            {
                "location_code": location_code,
                "location_name": location_name,
                "latitude": latitude,
                "longitude": longitude,
                "elevation_m": elevation_m,
                "timestamp": pd.to_datetime(df[ts_col], utc=True),
                "temperature_c": pd.to_numeric(df.get("temperature_c", df.get("TEMP", np.nan)), errors="coerce"),
                "humidity_pct": pd.to_numeric(df.get("humidity_pct", df.get("RH", np.nan)), errors="coerce"),
                "dew_point_c": pd.to_numeric(df.get("dew_point_c", np.nan), errors="coerce"),
                "apparent_temp_c": np.nan,
                "rainfall_mm": pd.to_numeric(df.get("rainfall_mm", df.get("RAINFALL", np.nan)), errors="coerce"),
                "pressure_hpa": pd.to_numeric(df.get("pressure_hpa", df.get("MSLP", np.nan)), errors="coerce"),
                "pressure_msl_hpa": pd.to_numeric(df.get("pressure_msl_hpa", np.nan), errors="coerce"),
                "wind_speed_kmh": pd.to_numeric(df.get("wind_speed_kmh", np.nan), errors="coerce"),
                "wind_direction_deg": pd.to_numeric(df.get("wind_direction_deg", np.nan), errors="coerce"),
                "wind_gusts_kmh": np.nan,
                "cloud_cover_pct": np.nan,
                "solar_radiation_wm2": np.nan,
                "soil_moisture_m3": np.nan,
                "source": self.name,
                "collected_at": utc_now_iso(),
            }
        )
        return out[STANDARD_COLUMNS]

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
        if not self.is_configured():
            raise RuntimeError("IMD API endpoint not configured (set IMD_API_BASE_URL or use load_local_csv).")
        with httpx.Client(timeout=settings.http_timeout_s) as client:
            r = client.get(
                settings.imd_api_base_url,
                params={"lat": latitude, "lon": longitude, "start": start_date, "end": end_date},
            )
            r.raise_for_status()
            rows = r.json()
        raw = pd.DataFrame(rows)
        out = pd.DataFrame(
            {
                "location_code": location_code,
                "location_name": location_name,
                "latitude": latitude,
                "longitude": longitude,
                "elevation_m": elevation_m,
                "timestamp": pd.to_datetime(raw["timestamp"], utc=True),
                "temperature_c": raw.get("temperature_c", np.nan),
                "humidity_pct": raw.get("humidity_pct", np.nan),
                "dew_point_c": raw.get("dew_point_c", np.nan),
                "apparent_temp_c": np.nan,
                "rainfall_mm": raw.get("rainfall_mm", np.nan),
                "pressure_hpa": raw.get("pressure_hpa", np.nan),
                "pressure_msl_hpa": raw.get("pressure_msl_hpa", np.nan),
                "wind_speed_kmh": raw.get("wind_speed_kmh", np.nan),
                "wind_direction_deg": raw.get("wind_direction_deg", np.nan),
                "wind_gusts_kmh": np.nan,
                "cloud_cover_pct": np.nan,
                "solar_radiation_wm2": np.nan,
                "soil_moisture_m3": np.nan,
                "source": self.name,
                "collected_at": utc_now_iso(),
            }
        )
        return out[STANDARD_COLUMNS]
