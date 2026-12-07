"""Base abstractions and provenance metadata for meteorological data ingestion."""
from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


STANDARD_COLUMNS = [
    "location_code",
    "location_name",
    "latitude",
    "longitude",
    "elevation_m",
    "timestamp",
    "temperature_c",
    "humidity_pct",
    "dew_point_c",
    "apparent_temp_c",
    "rainfall_mm",
    "pressure_hpa",
    "pressure_msl_hpa",
    "wind_speed_kmh",
    "wind_direction_deg",
    "wind_gusts_kmh",
    "cloud_cover_pct",
    "solar_radiation_wm2",
    "soil_moisture_m3",
    "source",
    "collected_at",
]


@dataclass
class ProvenanceRecord:
    source: str
    location_code: str
    location_name: str
    latitude: float
    longitude: float
    start_date: str
    end_date: str
    collected_at: str
    row_count: int
    variables: List[str]
    api_url: str
    raw_file: str
    sha256: str
    notes: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class WeatherDataProvider(ABC):
    name: str

    @abstractmethod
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
        """Download historical hourly observations for a coordinate and date range (YYYY-MM-DD)."""
        raise NotImplementedError

    def is_configured(self) -> bool:
        return True
