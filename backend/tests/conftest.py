"""Pytest fixtures for WeatherMind AI (isolated temp dirs & test DB)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


@pytest.fixture
def sample_weather_df() -> pd.DataFrame:
    """Create a realistic 14-day hourly meteorological dataframe for 2 Tamil Nadu stations (for unit tests only)."""
    rng = np.random.default_rng(42)
    hours = 24 * 14
    ts = pd.date_range("2025-10-01", periods=hours, freq="1h", tz="UTC")
    rows = []
    for code, name, lat, lon, elev, base_t in [
        ("TN-CHN", "Chennai", 13.0827, 80.2707, 6.0, 29.5),
        ("TN-CBE", "Coimbatore", 11.0168, 76.9558, 411.0, 26.5),
    ]:
        h_idx = np.arange(hours)
        temp = base_t + 3.5 * np.sin(2 * np.pi * (h_idx - 8) / 24.0) + rng.normal(0, 0.6, hours)
        hum = np.clip(75.0 - 12.0 * np.sin(2 * np.pi * (h_idx - 8) / 24.0) + rng.normal(0, 3.0, hours), 25, 99)
        pres = 1010.0 + 2.0 * np.sin(2 * np.pi * h_idx / 12.0) + rng.normal(0, 0.5, hours)
        rain = np.where(rng.random(hours) < 0.14, rng.exponential(2.5, hours), 0.0)
        wind = np.clip(12.0 + 4.0 * np.sin(2 * np.pi * h_idx / 24.0) + rng.normal(0, 2.0, hours), 0.5, 45.0)
        wdir = (140.0 + 30.0 * np.sin(2 * np.pi * h_idx / 48.0) + rng.normal(0, 10, hours)) % 360.0
        for i in range(hours):
            rows.append({
                "location_code": code,
                "location_name": name,
                "latitude": lat,
                "longitude": lon,
                "elevation_m": elev,
                "timestamp": ts[i],
                "temperature_c": float(temp[i]),
                "humidity_pct": float(hum[i]),
                "dew_point_c": float(temp[i] - (100.0 - hum[i]) / 5.0),
                "apparent_temp_c": float(temp[i] + 1.5),
                "rainfall_mm": float(rain[i]),
                "pressure_hpa": float(pres[i]),
                "pressure_msl_hpa": float(pres[i] + 1.0),
                "wind_speed_kmh": float(wind[i]),
                "wind_direction_deg": float(wdir[i]),
                "wind_gusts_kmh": float(wind[i] * 1.4),
                "cloud_cover_pct": float(np.clip(40 + rain[i] * 8, 0, 100)),
                "solar_radiation_wm2": float(max(0.0, 750.0 * np.sin(2 * np.pi * (i % 24 - 6) / 24.0))),
                "soil_moisture_m3": 0.25,
                "source": "test_fixture",
                "collected_at": "2025-10-15T00:00:00+00:00",
            })
    return pd.DataFrame(rows)
