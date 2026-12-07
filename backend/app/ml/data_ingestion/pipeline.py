"""Unified multi-source historical data ingestion pipeline with provenance & incremental updates."""
from __future__ import annotations

import json
import logging
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd

from ...core.config import settings
from ...core.locations import DEFAULT_STATIONS, STATION_BY_CODE, StationMeta
from .base import STANDARD_COLUMNS, ProvenanceRecord, WeatherDataProvider, file_sha256, utc_now_iso
from .era5_provider import CopernicusERA5Provider
from .nasa_power import NasaPowerProvider
from .noaa_imd_provider import ImdProvider, NoaaCdoProvider
from .open_meteo import OpenMeteoArchiveProvider

log = logging.getLogger("weathermind.ingestion.pipeline")

PROVIDERS: Dict[str, WeatherDataProvider] = {
    "open_meteo_archive": OpenMeteoArchiveProvider(),
    "nasa_power": NasaPowerProvider(),
    "copernicus_era5": CopernicusERA5Provider(),
    "noaa_cdo": NoaaCdoProvider(),
    "imd": ImdProvider(),
}


def get_provider_status() -> List[Dict[str, object]]:
    return [
        {"name": name, "configured": p.is_configured(), "requires_credentials": name in {"copernicus_era5", "noaa_cdo", "imd"}}
        for name, p in PROVIDERS.items()
    ]


def _manifest_path(raw_dir: Path) -> Path:
    return raw_dir / "provenance_manifest.json"


def load_manifest(raw_dir: Path | None = None) -> List[Dict[str, object]]:
    p = _manifest_path(raw_dir or settings.raw_dir)
    if not p.exists():
        return []
    return json.loads(p.read_text(encoding="utf-8"))


def _save_manifest(records: List[Dict[str, object]], raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    _manifest_path(raw_dir).write_text(json.dumps(records, indent=2), encoding="utf-8")


def ingest_historical_data(
    station_codes: Optional[Sequence[str]] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    provider_name: str = "open_meteo_archive",
    secondary_provider: Optional[str] = "nasa_power",
    incremental: bool = True,
    raw_dir: Optional[Path] = None,
) -> Dict[str, object]:
    """Download real historical meteorological observations, store untouched raw Parquet, and record provenance.

    If `incremental=True`, checks existing raw file for each station+provider and fetches only newer dates.
    """
    raw_dir = raw_dir or settings.raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Open-Meteo Archive lags ~5 days behind today; cap default end_date safely
    today = date.today()
    default_end = (today - timedelta(days=5)).isoformat()
    default_start = (today - timedelta(days=735)).isoformat()
    start_date = start_date or default_start
    end_date = end_date or default_end

    stations: List[StationMeta] = (
        [STATION_BY_CODE[c] for c in station_codes if c in STATION_BY_CODE]
        if station_codes
        else list(DEFAULT_STATIONS)
    )
    if not stations:
        raise ValueError("No valid station_codes supplied.")

    if provider_name not in PROVIDERS:
        raise ValueError(f"Unknown provider '{provider_name}'. Available: {list(PROVIDERS)}")
    primary = PROVIDERS[provider_name]
    secondary = PROVIDERS.get(secondary_provider) if secondary_provider else None

    manifest = load_manifest(raw_dir)
    ingested_files: List[str] = []
    total_rows = 0
    errors: List[Dict[str, str]] = []

    for st in stations:
        station_file = raw_dir / f"{st.code}_{provider_name}.parquet"
        req_start = start_date
        existing_df: Optional[pd.DataFrame] = None

        if incremental and station_file.exists():
            existing_df = pd.read_parquet(station_file)
            if not existing_df.empty:
                max_ts = pd.to_datetime(existing_df["timestamp"], utc=True).max()
                next_day = (max_ts + timedelta(hours=1)).date().isoformat()
                if next_day > end_date:
                    log.info("%s already up to date through %s", st.code, max_ts)
                    ingested_files.append(str(station_file))
                    total_rows += len(existing_df)
                    continue
                req_start = max(start_date, next_day)

        try:
            df = primary.fetch_historical(
                st.code, st.name, st.latitude, st.longitude, st.elevation_m, req_start, end_date
            )
            used_provider = provider_name
        except Exception as exc:
            if secondary is not None and secondary.is_configured():
                log.warning("Primary %s failed for %s (%s); trying secondary %s", provider_name, st.code, exc, secondary.name)
                try:
                    df = secondary.fetch_historical(
                        st.code, st.name, st.latitude, st.longitude, st.elevation_m, req_start, end_date
                    )
                    used_provider = secondary.name
                except Exception as exc2:
                    errors.append({"location": st.code, "error": f"{exc} | secondary: {exc2}"})
                    continue
            else:
                errors.append({"location": st.code, "error": str(exc)})
                continue

        if existing_df is not None and not existing_df.empty:
            combined = pd.concat([existing_df, df], ignore_index=True)
            combined["timestamp"] = pd.to_datetime(combined["timestamp"], utc=True)
            combined = combined.drop_duplicates(subset=["location_code", "timestamp", "source"]).sort_values("timestamp")
        else:
            combined = df.sort_values("timestamp").reset_index(drop=True)

        combined.to_parquet(station_file, index=False)
        ingested_files.append(str(station_file))
        total_rows += len(combined)

        rec = ProvenanceRecord(
            source=used_provider,
            location_code=st.code,
            location_name=st.name,
            latitude=st.latitude,
            longitude=st.longitude,
            start_date=req_start,
            end_date=end_date,
            collected_at=utc_now_iso(),
            row_count=len(df),
            variables=STANDARD_COLUMNS,
            api_url=settings.open_meteo_archive_url if used_provider == "open_meteo_archive" else settings.nasa_power_url,
            raw_file=str(station_file),
            sha256=file_sha256(station_file),
            notes="incremental" if existing_df is not None else "initial",
        )
        manifest.append(rec.to_dict())

    # Also store a combined multi-station raw snapshot for convenience
    raw_frames = [pd.read_parquet(f) for f in ingested_files if Path(f).exists()]
    combined_path = raw_dir / "observations_raw.parquet"
    if raw_frames:
        all_raw = pd.concat(raw_frames, ignore_index=True).sort_values(["location_code", "timestamp"]).reset_index(drop=True)
        all_raw.to_parquet(combined_path, index=False)

    _save_manifest(manifest, raw_dir)
    return {
        "status": "completed" if not errors else ("partial" if ingested_files else "failed"),
        "stations_ingested": len(ingested_files),
        "total_rows": total_rows,
        "combined_raw_path": str(combined_path),
        "errors": errors,
        "collected_at": utc_now_iso(),
    }
