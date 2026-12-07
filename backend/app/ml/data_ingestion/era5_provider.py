"""Copernicus ERA5 Climate Data Store (CDS) provider."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from ...core.config import settings
from .base import STANDARD_COLUMNS, WeatherDataProvider, utc_now_iso

log = logging.getLogger("weathermind.ingestion.era5")


class CopernicusERA5Provider(WeatherDataProvider):
    name = "copernicus_era5"

    def is_configured(self) -> bool:
        return bool(settings.cdsapi_key) or (Path.home() / ".cdsapirc").exists()

    def fetch_historical(
        self,
        location_code: str,
        location_name: str,
        latitude: float,
        longitude: float,
        elevation_m: float,
        start_date: str,
        end_date: str,
        local_nc_path: Optional[Path] = None,
    ) -> pd.DataFrame:
        if local_nc_path is None:
            if not self.is_configured():
                raise RuntimeError(
                    "Copernicus ERA5 requires CDSAPI_KEY in .env or ~/.cdsapirc. "
                    "Pass a local ERA5 NetCDF file or configure CDS credentials."
                )
            import cdsapi  # noqa: WPS433

            target = settings.raw_dir / f"era5_{location_code}_{start_date}_{end_date}.nc"
            target.parent.mkdir(parents=True, exist_ok=True)
            dates = pd.date_range(start_date, end_date, freq="D")
            c = cdsapi.Client(url=settings.cdsapi_url, key=settings.cdsapi_key or None)
            c.retrieve(
                "reanalysis-era5-single-levels",
                {
                    "product_type": "reanalysis",
                    "variable": ["2m_temperature", "2m_dewpoint_temperature", "total_precipitation", "surface_pressure", "10m_u_component_of_wind", "10m_v_component_of_wind"],
                    "year": sorted({str(d.year) for d in dates}),
                    "month": sorted({f"{d.month:02d}" for d in dates}),
                    "day": sorted({f"{d.day:02d}" for d in dates}),
                    "time": [f"{h:02d}:00" for h in range(24)],
                    "area": [latitude + 0.15, longitude - 0.15, latitude - 0.15, longitude + 0.15],
                    "format": "netcdf",
                },
                str(target),
            )
            local_nc_path = target

        import xarray as xr

        ds = xr.open_dataset(local_nc_path)
        pt = ds.sel(latitude=latitude, longitude=longitude, method="nearest")
        df_raw = pt.to_dataframe().reset_index()
        time_col = "valid_time" if "valid_time" in df_raw.columns else "time"
        temp_c = df_raw["t2m"] - 273.15 if "t2m" in df_raw else np.nan
        dew_c = df_raw["d2m"] - 273.15 if "d2m" in df_raw else np.nan
        u10 = df_raw["u10"] if "u10" in df_raw else np.zeros(len(df_raw))
        v10 = df_raw["v10"] if "v10" in df_raw else np.zeros(len(df_raw))
        wind_ms = np.sqrt(u10**2 + v10**2)
        wind_dir = (np.degrees(np.arctan2(-u10, -v10)) + 360.0) % 360.0
        # Magnus formula for RH from T and Td when available
        rh = np.clip(100.0 * np.exp((17.625 * dew_c) / (243.04 + dew_c)) / np.exp((17.625 * temp_c) / (243.04 + temp_c)), 0, 100)

        out = pd.DataFrame(
            {
                "location_code": location_code,
                "location_name": location_name,
                "latitude": latitude,
                "longitude": longitude,
                "elevation_m": elevation_m,
                "timestamp": pd.to_datetime(df_raw[time_col], utc=True),
                "temperature_c": temp_c,
                "humidity_pct": rh,
                "dew_point_c": dew_c,
                "apparent_temp_c": np.nan,
                "rainfall_mm": df_raw["tp"] * 1000.0 if "tp" in df_raw else np.nan,
                "pressure_hpa": df_raw["sp"] / 100.0 if "sp" in df_raw else np.nan,
                "pressure_msl_hpa": df_raw["msl"] / 100.0 if "msl" in df_raw else np.nan,
                "wind_speed_kmh": wind_ms * 3.6,
                "wind_direction_deg": wind_dir,
                "wind_gusts_kmh": np.nan,
                "cloud_cover_pct": np.nan,
                "solar_radiation_wm2": np.nan,
                "soil_moisture_m3": np.nan,
                "source": self.name,
                "collected_at": utc_now_iso(),
            }
        )
        return out[STANDARD_COLUMNS]
