"""Pydantic API schemas for WeatherMind AI."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class LocationCreate(BaseModel):
    code: str = Field(..., min_length=2, max_length=32)
    name: str = Field(..., min_length=2, max_length=120)
    region: str = "Tamil Nadu"
    country: str = "India"
    scope: str = "tamil_nadu"
    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)
    elevation_m: float = 0.0
    terrain_type: str = "plains"
    heatwave_threshold_c: float = 40.0


class WeatherObservationInput(BaseModel):
    location_code: str = "TN-CHN"
    latitude: float = 13.0827
    longitude: float = 80.2707
    elevation_m: float = 6.0
    temperature_c: Optional[float] = None
    humidity_pct: Optional[float] = None
    dew_point_c: Optional[float] = None
    rainfall_mm: Optional[float] = None
    pressure_hpa: Optional[float] = None
    wind_speed_kmh: Optional[float] = None
    wind_direction_deg: Optional[float] = None
    cloud_cover_pct: Optional[float] = None
    solar_radiation_wm2: Optional[float] = None
    use_live_context: bool = True


class IngestRequest(BaseModel):
    station_codes: Optional[List[str]] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    provider: str = "open_meteo_archive"
    incremental: bool = True
    run_preprocessing: bool = True


class TrainRequest(BaseModel):
    fast: bool = False
    n_trials: int = Field(default=4, ge=1, le=25)
    use_mlflow: bool = True


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=5)
    full_name: str = Field(..., min_length=2)
    password: str = Field(..., min_length=6)
    role: str = "viewer"


class LoginRequest(BaseModel):
    email: str
    password: str


class ForecastPersistEval(BaseModel):
    location_code: str
    horizon_hours: int
    pred_temp_c: float
    pred_rainfall_mm: float
