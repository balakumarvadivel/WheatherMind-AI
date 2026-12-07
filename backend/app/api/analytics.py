"""EDA, seasonal analytics, trends, anomalies, and extreme-weather alerts endpoints."""
from __future__ import annotations

import json

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from ..core.config import settings
from ..database import AnomalyRecord, Location, WeatherAlert, get_db
from ..ml.forecasting.engine import ModelNotLoadedError, get_engine
from ..ml.preprocessing.eda import SEASON_MAP

router = APIRouter(tags=["analytics"])


@router.get("/analytics/eda")
def get_eda_report():
    p = settings.reports_dir / "eda_report.json"
    if not p.exists():
        raise HTTPException(503, "EDA report not generated yet. Run preprocessing/EDA first.")
    return json.loads(p.read_text(encoding="utf-8"))


@router.get("/analytics/seasonal")
def seasonal_analytics(location_code: str | None = None):
    proc_path = settings.processed_dir / "observations_processed.parquet"
    if not proc_path.exists():
        raise HTTPException(503, "Processed dataset not available yet.")
    df = pd.read_parquet(proc_path)
    if location_code:
        df = df[df["location_code"] == location_code]
    if df.empty:
        raise HTTPException(404, f"No observations found for {location_code}")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["month"] = df["timestamp"].dt.month
    df["season"] = df["month"].map(SEASON_MAP)

    grp = (
        df.groupby("season")
        .agg(
            mean_temp_c=("temperature_c", "mean"),
            max_temp_c=("temperature_c", "max"),
            min_temp_c=("temperature_c", "min"),
            total_rainfall_mm=("rainfall_mm", "sum"),
            mean_humidity_pct=("humidity_pct", "mean"),
            mean_wind_kmh=("wind_speed_kmh", "mean"),
            mean_pressure_hpa=("pressure_hpa", "mean"),
            observations=("temperature_c", "count"),
        )
        .reset_index()
    )
    return {
        "location_code": location_code or "ALL",
        "seasons": [
            {k: (v if k == "season" else (int(v) if k == "observations" else round(float(v), 2))) for k, v in row.items()}
            for row in grp.to_dict("records")
        ],
    }


@router.get("/analytics/trends")
def weather_trends(location_code: str = "TN-CHN", granularity: str = Query("monthly", pattern="^(daily|monthly)$")):
    proc_path = settings.processed_dir / "observations_processed.parquet"
    if not proc_path.exists():
        raise HTTPException(503, "Processed dataset not available yet.")
    df = pd.read_parquet(proc_path)
    sub = df[df["location_code"] == location_code].copy()
    if sub.empty:
        raise HTTPException(404, f"No data for {location_code}")
    sub["timestamp"] = pd.to_datetime(sub["timestamp"], utc=True)
    rule = "1D" if granularity == "daily" else "1ME"
    agg = (
        sub.set_index("timestamp")
        .resample(rule)
        .agg(
            mean_temp_c=("temperature_c", "mean"),
            max_temp_c=("temperature_c", "max"),
            min_temp_c=("temperature_c", "min"),
            rainfall_sum_mm=("rainfall_mm", "sum"),
            mean_humidity_pct=("humidity_pct", "mean"),
            mean_pressure_hpa=("pressure_hpa", "mean"),
            mean_wind_kmh=("wind_speed_kmh", "mean"),
        )
        .dropna(subset=["mean_temp_c"])
        .reset_index()
    )
    if granularity == "daily" and len(agg) > 180:
        agg = agg.tail(180)
    return {
        "location_code": location_code,
        "granularity": granularity,
        "points": [
            {
                "date": pd.Timestamp(r["timestamp"]).strftime("%Y-%m-%d"),
                "mean_temp_c": round(float(r["mean_temp_c"]), 2),
                "max_temp_c": round(float(r["max_temp_c"]), 2),
                "min_temp_c": round(float(r["min_temp_c"]), 2),
                "rainfall_sum_mm": round(float(r["rainfall_sum_mm"]), 2),
                "mean_humidity_pct": round(float(r["mean_humidity_pct"]), 1),
                "mean_pressure_hpa": round(float(r["mean_pressure_hpa"]), 1),
                "mean_wind_kmh": round(float(r["mean_wind_kmh"]), 1),
            }
            for _, r in agg.iterrows()
        ],
    }


@router.get("/anomalies")
def list_anomalies(location_code: str = "TN-CHN", limit: int = Query(100, ge=10, le=500), db: Session = Depends(get_db)):
    proc_path = settings.processed_dir / "observations_processed.parquet"
    model_anomalies = []
    if proc_path.exists():
        df = pd.read_parquet(proc_path)
        sub = df[df["location_code"] == location_code].sort_values("timestamp").tail(limit).copy()
        if not sub.empty:
            try:
                eng = get_engine()
                from ..ml.feature_engineering.features import engineer_features_only
                from ..ml.training.anomaly import ANOMALY_FEATURES
                import numpy as np
                import torch

                fe = engineer_features_only(sub)
                for c in ANOMALY_FEATURES:
                    fe[c] = fe[c].fillna(0.0)
                if eng.anom_bundle is not None:
                    X = eng.anom_bundle["scaler"].transform(fe[ANOMALY_FEATURES].to_numpy(dtype=float))
                    iso_p = eng.anom_bundle["iso"].predict(X) == -1
                    lof_p = eng.anom_bundle["lof"].predict(X) == -1
                    ae_err = np.zeros(len(X))
                    ae_p = np.zeros(len(X), dtype=bool)
                    if eng.ae_model is not None:
                        with torch.no_grad():
                            xt = torch.from_numpy(X.astype(np.float32))
                            ae_err = ((eng.ae_model(xt) - xt) ** 2).mean(dim=1).numpy()
                        ae_p = ae_err > float(eng.anom_bundle["ae_threshold"])
                    for i, (_, row) in enumerate(fe.iterrows()):
                        votes = int(iso_p[i]) + int(lof_p[i]) + int(ae_p[i])
                        if votes >= 1 or bool(row.get("is_anomalous_obs", False)):
                            model_anomalies.append({
                                "timestamp": pd.Timestamp(row["timestamp"]).isoformat(),
                                "location_code": location_code,
                                "temperature_c": round(float(row["temperature_c"]), 2),
                                "rainfall_mm": round(float(row["rainfall_mm"]), 2),
                                "pressure_hpa": round(float(row["pressure_hpa"]), 1),
                                "wind_speed_kmh": round(float(row["wind_speed_kmh"]), 1),
                                "isolation_forest": bool(iso_p[i]),
                                "lof": bool(lof_p[i]),
                                "autoencoder": bool(ae_p[i]),
                                "ae_error": round(float(ae_err[i]), 4),
                                "consensus_votes": votes,
                            })
            except ModelNotLoadedError:
                pass

    db_rows = (
        db.query(AnomalyRecord, Location.code)
        .join(Location, AnomalyRecord.location_id == Location.id)
        .order_by(AnomalyRecord.detected_at.desc())
        .limit(30)
        .all()
    )
    return {
        "location_code": location_code,
        "detected_in_recent_window": model_anomalies[-40:][::-1],
        "persisted_anomalies": [
            {
                "location_code": code,
                "timestamp": rec.timestamp.isoformat(),
                "consensus_anomaly": rec.consensus_anomaly,
                "anomaly_score": rec.anomaly_score,
                "isolation_forest_flag": rec.isolation_forest_flag,
                "lof_flag": rec.lof_flag,
                "autoencoder_flag": rec.autoencoder_flag,
            }
            for rec, code in db_rows
        ],
    }


@router.get("/alerts")
def list_alerts(limit: int = Query(50, ge=5, le=200), db: Session = Depends(get_db)):
    rows = (
        db.query(WeatherAlert, Location.code, Location.name)
        .join(Location, WeatherAlert.location_id == Location.id)
        .order_by(WeatherAlert.issued_at.desc())
        .limit(limit)
        .all()
    )
    return {
        "alerts": [
            {
                "id": a.id,
                "location_code": code,
                "location_name": name,
                "alert_type": a.alert_type,
                "severity": a.severity,
                "probability": a.probability,
                "message": a.message,
                "issued_at": a.issued_at.isoformat(),
            }
            for a, code, name in rows
        ]
    }
