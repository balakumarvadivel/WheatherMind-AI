"""Centralized application settings loaded from environment / .env."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "WeatherMind AI"
    app_env: str = "development"
    secret_key: str = Field(default_factory=lambda: os.getenv("SECRET_KEY", "dev-only-insecure-key-change-me"))
    access_token_expire_minutes: int = 60 * 24 * 7

    # Default targets local PostgreSQL 18; override DATABASE_URL in .env or environment
    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/weathermind"
    cors_origins_raw: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173,http://localhost:5175,http://127.0.0.1:5175",
        alias="CORS_ORIGINS",
    )

    open_meteo_archive_url: str = "https://archive-api.open-meteo.com/v1/archive"
    open_meteo_forecast_url: str = "https://api.open-meteo.com/v1/forecast"
    open_meteo_geocoding_url: str = "https://geocoding-api.open-meteo.com/v1/search"
    nasa_power_url: str = "https://power.larc.nasa.gov/api/temporal/hourly/point"
    cdsapi_url: str = "https://cds.climate.copernicus.eu/api"
    cdsapi_key: str = ""
    noaa_cdo_token: str = ""
    imd_api_base_url: str = ""

    data_dir: Path = REPO_ROOT / "data"
    models_dir: Path = REPO_ROOT / "models"
    reports_dir: Path = REPO_ROOT / "reports"
    mlflow_tracking_uri: str = f"sqlite:///{(REPO_ROOT / 'mlflow_tracking.db').as_posix()}"

    enable_scheduler: bool = True
    forecast_refresh_minutes: int = 60
    drift_mae_threshold_c: float = 2.5
    http_timeout_s: float = 30.0
    http_retries: int = 3

    @property
    def cors_origins(self) -> List[str]:
        return [o.strip() for o in self.cors_origins_raw.split(",") if o.strip()]

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def intermediate_dir(self) -> Path:
        return self.data_dir / "intermediate"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
