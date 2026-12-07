"""Service layer linking ML ingestion/forecasting/monitoring with SQLAlchemy persistence."""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd
from sqlalchemy.orm import Session

from ..core.config import settings
from ..core.locations import DEFAULT_STATIONS, STATION_BY_CODE
from ..core.security import hash_password
from ..database import (
    AnomalyRecord,
    ForecastPrediction,
    HistoricalDataset,
    Location,
    ModelEvaluationMetric,
    ModelExperiment,
    ModelMetadata,
    PredictionError,
    ProcessedDataset,
    UserAccount,
    WeatherAlert,
    WeatherObservation,
)
from ..ml.data_ingestion.open_meteo import fetch_live_weather_and_nwp
from ..ml.forecasting.engine import get_engine

log = logging.getLogger("weathermind.services.weather")


def seed_initial_db_state(db: Session) -> None:
    """Seed default Tamil Nadu, India, and international stations + default admin/analyst accounts if empty."""
    for st in DEFAULT_STATIONS:
        exists = db.query(Location).filter(Location.code == st.code).first()
        if not exists:
            db.add(
                Location(
                    code=st.code,
                    name=st.name,
                    region=st.region,
                    country=st.country,
                    scope=st.scope,
                    latitude=st.latitude,
                    longitude=st.longitude,
                    elevation_m=st.elevation_m,
                    terrain_type=st.terrain_type,
                    heatwave_threshold_c=st.heatwave_threshold_c,
                    timezone_name=st.timezone,
                )
            )
    if db.query(UserAccount).count() == 0:
        db.add(
            UserAccount(
                email="admin@weathermind.ai",
                full_name="WeatherMind Administrator",
                password_hash=hash_password("WeatherMindAdmin!2026"),
                role="admin",
            )
        )
        db.add(
            UserAccount(
                email="analyst@weathermind.ai",
                full_name="Meteorology Analyst",
                password_hash=hash_password("WeatherMindAnalyst!2026"),
                role="analyst",
            )
        )
    db.commit()


def get_location_meta(db: Session, location_code: Optional[str], lat: Optional[float], lon: Optional[float]) -> Dict[str, Any]:
    if location_code:
        row = db.query(Location).filter(Location.code == location_code).first()
        if row:
            return {
                "id": row.id,
                "code": row.code,
                "name": row.name,
                "region": row.region,
                "country": row.country,
                "latitude": row.latitude,
                "longitude": row.longitude,
                "elevation_m": row.elevation_m,
            }
        if location_code in STATION_BY_CODE:
            st = STATION_BY_CODE[location_code]
            return {
                "id": None,
                "code": st.code,
                "name": st.name,
                "region": st.region,
                "country": st.country,
                "latitude": st.latitude,
                "longitude": st.longitude,
                "elevation_m": st.elevation_m,
            }
    if lat is not None and lon is not None:
        return {
            "id": None,
            "code": f"PT-{lat:.2f}_{lon:.2f}",
            "name": f"({lat:.3f}, {lon:.3f})",
            "region": "Custom",
            "country": "Custom",
            "latitude": lat,
            "longitude": lon,
            "elevation_m": 0.0,
        }
    st = STATION_BY_CODE["TN-CHN"]
    return {
        "id": None,
        "code": st.code,
        "name": st.name,
        "region": st.region,
        "country": st.country,
        "latitude": st.latitude,
        "longitude": st.longitude,
        "elevation_m": st.elevation_m,
    }


def load_recent_history(
    location_code: str,
    latitude: float,
    longitude: float,
    elevation_m: float = 0.0,
    past_hours: int = 168,
    forecast_days: int = 7,
) -> Dict[str, Any]:
    """Retrieve recent hourly observations + future NWP inputs; falls back to processed archive if offline."""
    try:
        live = fetch_live_weather_and_nwp(latitude, longitude, past_hours=past_hours, forecast_days=forecast_days)
        hist = live["history"].copy()
        hist["location_code"] = location_code
        fut = live["future"].copy()
        fut["location_code"] = location_code
        if not hist.empty:
            return {"history": hist, "future": fut, "current": live["current"], "data_mode": "live_open_meteo"}
    except Exception as exc:
        log.warning("Live Open-Meteo fetch failed for %s (%s); checking local processed archive", location_code, exc)

    proc_path = settings.processed_dir / "observations_processed.parquet"
    if proc_path.exists():
        df = pd.read_parquet(proc_path)
        sub = df[df["location_code"] == location_code].sort_values("timestamp").tail(past_hours)
        if sub.empty:
            sub = df.sort_values("timestamp").tail(past_hours).copy()
            sub["location_code"] = location_code
            sub["latitude"] = latitude
            sub["longitude"] = longitude
            sub["elevation_m"] = elevation_m
        last = sub.iloc[-1]
        return {
            "history": sub.reset_index(drop=True),
            "future": pd.DataFrame(),
            "current": {
                "temperature_2m": float(last["temperature_c"]),
                "relative_humidity_2m": float(last["humidity_pct"]),
                "precipitation": float(last["rainfall_mm"]),
                "surface_pressure": float(last["pressure_hpa"]),
                "wind_speed_10m": float(last["wind_speed_kmh"]),
                "wind_direction_10m": float(last.get("wind_direction_deg", 180.0)),
                "time": pd.Timestamp(last["timestamp"]).isoformat(),
            },
            "data_mode": "local_processed_archive",
        }
    raise RuntimeError("Neither live Open-Meteo data nor local processed archive is available.")


def persist_forecast_and_alerts(db: Session, loc_id: Optional[int], loc_code: str, forecast_out: Dict[str, Any]) -> None:
    if loc_id is None:
        return
    now = datetime.now(timezone.utc)
    version = forecast_out["model_version"]
    for h_row in forecast_out.get("hourly_24h", [])[:24]:
        db.add(
            ForecastPrediction(
                location_id=loc_id,
                model_version=version,
                issued_at=now,
                target_timestamp=pd.to_datetime(h_row["timestamp"], utc=True).to_pydatetime(),
                horizon_hours=int(h_row["horizon_h"]),
                pred_temp_c=h_row.get("temperature_c"),
                pred_rainfall_mm=h_row.get("rainfall_mm"),
                pred_rain_prob=forecast_out["predictions"].get("rainfall_probability"),
                pred_humidity_pct=h_row.get("humidity_pct"),
                pred_wind_kmh=h_row.get("wind_speed_kmh"),
                pred_pressure_hpa=h_row.get("pressure_hpa"),
                temp_uncertainty_c=forecast_out["predictions"].get("temperature_uncertainty_c"),
                method=h_row.get("method", "ml_engine"),
            )
        )

    ext = forecast_out.get("extreme_weather") or {}
    thresholds = [
        ("extreme_rain", ext.get("extreme_rain_probability"), 0.45, "CRITICAL"),
        ("heavy_rain", ext.get("heavy_rain_probability"), 0.45, "HIGH"),
        ("heatwave", ext.get("heatwave_probability"), 0.50, "HIGH"),
        ("unusual_wind", ext.get("unusual_wind_probability"), 0.55, "MEDIUM"),
    ]
    for atype, prob, cutoff, sev in thresholds:
        if prob is not None and prob >= cutoff:
            db.add(
                WeatherAlert(
                    location_id=loc_id,
                    alert_type=atype,
                    severity=sev,
                    probability=float(prob),
                    message=f"{atype.replace('_', ' ').title()} probability at {loc_code}: {prob:.0%} (model {version})",
                )
            )
    anom = forecast_out.get("anomaly") or {}
    if anom.get("is_anomalous"):
        db.add(
            AnomalyRecord(
                location_id=loc_id,
                timestamp=now,
                isolation_forest_flag=bool(anom.get("isolation_forest", {}).get("flag")),
                lof_flag=bool(anom.get("local_outlier_factor", {}).get("flag")),
                autoencoder_flag=bool(anom.get("autoencoder", {}).get("flag")),
                consensus_anomaly=True,
                anomaly_score=float(anom.get("autoencoder", {}).get("reconstruction_error", 0.0)),
                details=anom,
            )
        )
    db.commit()


def sync_training_metadata_to_db(db: Session, eval_report: Dict[str, Any]) -> None:
    """Persist model metadata, experiments, and test/val evaluation metrics into PostgreSQL."""
    ver = eval_report["version"]
    reg_tasks = eval_report.get("tabular", {}).get("regression", {})
    clf_tasks = eval_report.get("tabular", {}).get("classification", {})
    passed = bool(eval_report.get("validation_gate", {}).get("passed", False))

    if passed:
        db.query(ModelMetadata).update({ModelMetadata.is_active: False})

    temp_info = reg_tasks.get("temperature", {})
    meta = db.query(ModelMetadata).filter(ModelMetadata.version == ver).first()
    if not meta:
        meta = ModelMetadata(
            version=ver,
            task_name="weather_suite",
            model_type=temp_info.get("best_model", "lightgbm"),
            artifact_path=temp_info.get("best_artifact", ""),
            hyperparameters=temp_info.get("best_hyperparameters", {}),
            is_active=passed,
            passed_validation=passed,
        )
        db.add(meta)
        db.flush()

    ds = eval_report.get("dataset", {})
    db.add(
        ModelExperiment(
            version=ver,
            mlflow_run_id=eval_report.get("mlflow_run_id"),
            train_rows=int(ds.get("train_rows", 0)),
            val_rows=int(ds.get("val_rows", 0)),
            test_rows=int(ds.get("test_rows", 0)),
            train_seconds=float(eval_report.get("train_seconds", 0.0)),
            status="completed" if passed else "validation_failed",
            summary=eval_report.get("validation_gate", {}),
        )
    )

    for tname, tinfo in reg_tasks.items():
        for mtype, cand in tinfo.get("candidates", {}).items():
            tm = cand.get("test", {})
            db.add(
                ModelEvaluationMetric(
                    model_metadata_id=meta.id,
                    split_name="test",
                    task_name=tname,
                    model_type=mtype,
                    mae=tm.get("mae"),
                    rmse=tm.get("rmse"),
                    r2=tm.get("r2"),
                    bias=tm.get("bias"),
                )
            )
    for tname, tinfo in clf_tasks.items():
        for mtype, cand in tinfo.get("candidates", {}).items():
            tm = cand.get("test", {})
            db.add(
                ModelEvaluationMetric(
                    model_metadata_id=meta.id,
                    split_name="test",
                    task_name=tname,
                    model_type=mtype,
                    accuracy=tm.get("accuracy"),
                    f1=tm.get("f1"),
                    roc_auc=tm.get("roc_auc"),
                    pr_auc=tm.get("pr_auc"),
                )
            )
    db.commit()


def sync_ingestion_to_db(db: Session, manifest_records: List[Dict[str, Any]], quality_report: Optional[Dict[str, Any]] = None) -> None:
    for rec in manifest_records[-20:]:
        exists = (
            db.query(HistoricalDataset)
            .filter(HistoricalDataset.sha256 == rec["sha256"], HistoricalDataset.location_code == rec["location_code"])
            .first()
        )
        if not exists:
            db.add(
                HistoricalDataset(
                    location_code=rec["location_code"],
                    source=rec["source"],
                    start_date=rec["start_date"],
                    end_date=rec["end_date"],
                    row_count=int(rec["row_count"]),
                    file_path=rec["raw_file"],
                    sha256=rec["sha256"],
                )
            )
    if quality_report:
        db.add(
            ProcessedDataset(
                stage="processed",
                file_path=quality_report.get("processed_path", ""),
                row_count=int(quality_report.get("processed_rows", 0)),
                locations_count=int(quality_report.get("locations", 0)),
                quality_summary=quality_report,
            )
        )
    db.commit()


def evaluate_stored_forecasts(db: Session) -> Dict[str, Any]:
    """Compare stored ForecastPrediction rows against actual WeatherObservation or processed data."""
    forecasts = db.query(ForecastPrediction).order_by(ForecastPrediction.issued_at.desc()).limit(300).all()
    matched_records: List[Dict[str, Any]] = []
    if forecasts:
        proc_path = settings.processed_dir / "observations_processed.parquet"
        proc_df = pd.read_parquet(proc_path) if proc_path.exists() else pd.DataFrame()
        if not proc_df.empty:
            proc_df["timestamp"] = pd.to_datetime(proc_df["timestamp"], utc=True)
            loc_map = {loc.id: loc.code for loc in db.query(Location).all()}
            for f in forecasts:
                code = loc_map.get(f.location_id)
                if not code:
                    continue
                t_ts = pd.Timestamp(f.target_timestamp)
                if t_ts.tzinfo is None:
                    t_ts = t_ts.tz_localize("UTC")
                hit = proc_df[(proc_df["location_code"] == code) & (proc_df["timestamp"] == t_ts)]
                if not hit.empty and f.pred_temp_c is not None:
                    act_t = float(hit.iloc[0]["temperature_c"])
                    act_r = float(hit.iloc[0]["rainfall_mm"])
                    matched_records.append({
                        "location_code": code,
                        "target_timestamp": t_ts.isoformat(),
                        "pred_temp_c": f.pred_temp_c,
                        "actual_temp_c": act_t,
                        "pred_rainfall_mm": f.pred_rainfall_mm or 0.0,
                        "actual_rainfall_mm": act_r,
                    })
                    existing_err = db.query(PredictionError).filter(PredictionError.forecast_id == f.id).first()
                    if not existing_err:
                        db.add(
                            PredictionError(
                                forecast_id=f.id,
                                location_code=code,
                                model_version=f.model_version,
                                actual_temp_c=act_t,
                                actual_rainfall_mm=act_r,
                                temp_abs_error_c=abs(f.pred_temp_c - act_t),
                                rain_abs_error_mm=abs((f.pred_rainfall_mm or 0.0) - act_r),
                            )
                        )
            db.commit()
    return {"matched_records": matched_records}
