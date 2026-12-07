"""Data ingestion, provenance, and preprocessing management endpoints."""
from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..core.config import settings
from ..core.security import require_roles
from ..database import HistoricalDataset, ProcessedDataset, get_db
from ..ml.data_ingestion.pipeline import get_provider_status, ingest_historical_data, load_manifest
from ..ml.preprocessing.cleaner import clean_and_validate
from ..ml.preprocessing.eda import generate_eda_report
from ..schemas.weather import IngestRequest
from ..services.weather_service import sync_ingestion_to_db

router = APIRouter(prefix="/data", tags=["data"])


@router.get("/status")
def data_status(db: Session = Depends(get_db)):
    manifest = load_manifest()
    quality_path = settings.intermediate_dir / "quality_report.json"
    quality = json.loads(quality_path.read_text(encoding="utf-8")) if quality_path.exists() else None
    hist_db = db.query(HistoricalDataset).order_by(HistoricalDataset.collected_at.desc()).limit(25).all()
    proc_db = db.query(ProcessedDataset).order_by(ProcessedDataset.created_at.desc()).limit(10).all()

    return {
        "providers": get_provider_status(),
        "raw_files_count": len(list(settings.raw_dir.glob("*.parquet"))),
        "intermediate_exists": (settings.intermediate_dir / "observations_intermediate.parquet").exists(),
        "processed_exists": (settings.processed_dir / "observations_processed.parquet").exists(),
        "quality_report": quality,
        "provenance_manifest": manifest[-30:][::-1],
        "db_historical_datasets": len(hist_db),
        "db_processed_datasets": len(proc_db),
    }


@router.post("/ingest")
def trigger_ingestion(
    req: IngestRequest,
    db: Session = Depends(get_db),
    _user=Depends(require_roles("admin", "analyst")),
):
    res = ingest_historical_data(
        station_codes=req.station_codes,
        start_date=req.start_date,
        end_date=req.end_date,
        provider_name=req.provider,
        incremental=req.incremental,
    )
    if res["status"] == "failed":
        raise HTTPException(502, f"Ingestion failed: {res['errors']}")

    quality = None
    eda = None
    if req.run_preprocessing:
        quality = clean_and_validate()
        eda = generate_eda_report()

    manifest = load_manifest()
    sync_ingestion_to_db(db, manifest, quality)
    return {"ingestion": res, "quality_report": quality, "eda_summary": {"rows_processed": eda["rows_processed"]} if eda else None}
