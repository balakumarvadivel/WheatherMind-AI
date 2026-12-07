"""Normalized PostgreSQL / SQLAlchemy ORM schema for WeatherMind AI (12 tables)."""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, relationship


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Location(Base):
    __tablename__ = "locations"

    id = Column(Integer, primary_key=True, index=True)
    code = Column(String(32), unique=True, nullable=False, index=True)
    name = Column(String(120), nullable=False, index=True)
    region = Column(String(120), nullable=False)
    country = Column(String(120), nullable=False)
    scope = Column(String(32), nullable=False, default="tamil_nadu")
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)
    elevation_m = Column(Float, nullable=False, default=0.0)
    terrain_type = Column(String(32), nullable=False, default="plains")
    heatwave_threshold_c = Column(Float, nullable=False, default=40.0)
    timezone_name = Column(String(64), nullable=False, default="Asia/Kolkata")
    is_active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)

    observations = relationship("WeatherObservation", back_populates="location", cascade="all, delete-orphan")
    forecasts = relationship("ForecastPrediction", back_populates="location", cascade="all, delete-orphan")
    alerts = relationship("WeatherAlert", back_populates="location", cascade="all, delete-orphan")
    anomalies = relationship("AnomalyRecord", back_populates="location", cascade="all, delete-orphan")


class WeatherObservation(Base):
    __tablename__ = "weather_observations"
    __table_args__ = (
        UniqueConstraint("location_id", "timestamp", "source", name="uq_obs_loc_ts_source"),
        Index("ix_obs_loc_ts", "location_id", "timestamp"),
    )

    id = Column(Integer, primary_key=True)
    location_id = Column(Integer, ForeignKey("locations.id", ondelete="CASCADE"), nullable=False, index=True)
    timestamp = Column(DateTime(timezone=True), nullable=False, index=True)
    temperature_c = Column(Float, nullable=True)
    humidity_pct = Column(Float, nullable=True)
    dew_point_c = Column(Float, nullable=True)
    rainfall_mm = Column(Float, nullable=True)
    pressure_hpa = Column(Float, nullable=True)
    wind_speed_kmh = Column(Float, nullable=True)
    wind_direction_deg = Column(Float, nullable=True)
    cloud_cover_pct = Column(Float, nullable=True)
    solar_radiation_wm2 = Column(Float, nullable=True)
    source = Column(String(64), nullable=False, default="open_meteo_archive")
    is_anomalous = Column(Boolean, nullable=False, default=False)
    collected_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)

    location = relationship("Location", back_populates="observations")


class HistoricalDataset(Base):
    __tablename__ = "historical_datasets"

    id = Column(Integer, primary_key=True)
    location_code = Column(String(32), nullable=False, index=True)
    source = Column(String(64), nullable=False)
    start_date = Column(String(32), nullable=False)
    end_date = Column(String(32), nullable=False)
    row_count = Column(Integer, nullable=False)
    file_path = Column(String(512), nullable=False)
    sha256 = Column(String(64), nullable=False)
    collected_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)


class ProcessedDataset(Base):
    __tablename__ = "processed_datasets"

    id = Column(Integer, primary_key=True)
    stage = Column(String(32), nullable=False, index=True)  # intermediate | processed
    file_path = Column(String(512), nullable=False)
    row_count = Column(Integer, nullable=False)
    locations_count = Column(Integer, nullable=False)
    quality_summary = Column(JSON, nullable=False, default=dict)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)


class ModelMetadata(Base):
    __tablename__ = "model_metadata"

    id = Column(Integer, primary_key=True)
    version = Column(String(64), unique=True, nullable=False, index=True)
    task_name = Column(String(64), nullable=False, index=True)
    model_type = Column(String(64), nullable=False)
    artifact_path = Column(String(512), nullable=False)
    hyperparameters = Column(JSON, nullable=False, default=dict)
    is_active = Column(Boolean, nullable=False, default=False, index=True)
    passed_validation = Column(Boolean, nullable=False, default=False)
    trained_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)

    metrics = relationship("ModelEvaluationMetric", back_populates="model_meta", cascade="all, delete-orphan")


class ModelExperiment(Base):
    __tablename__ = "model_experiments"

    id = Column(Integer, primary_key=True)
    version = Column(String(64), nullable=False, index=True)
    mlflow_run_id = Column(String(128), nullable=True)
    train_rows = Column(Integer, nullable=False)
    val_rows = Column(Integer, nullable=False)
    test_rows = Column(Integer, nullable=False)
    train_seconds = Column(Float, nullable=False)
    status = Column(String(32), nullable=False, default="completed")
    summary = Column(JSON, nullable=False, default=dict)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)


class ModelEvaluationMetric(Base):
    __tablename__ = "model_evaluation_metrics"

    id = Column(Integer, primary_key=True)
    model_metadata_id = Column(Integer, ForeignKey("model_metadata.id", ondelete="CASCADE"), nullable=False, index=True)
    split_name = Column(String(32), nullable=False)  # validation | test
    task_name = Column(String(64), nullable=False)
    model_type = Column(String(64), nullable=False)
    mae = Column(Float, nullable=True)
    rmse = Column(Float, nullable=True)
    r2 = Column(Float, nullable=True)
    bias = Column(Float, nullable=True)
    accuracy = Column(Float, nullable=True)
    f1 = Column(Float, nullable=True)
    roc_auc = Column(Float, nullable=True)
    pr_auc = Column(Float, nullable=True)
    extra = Column(JSON, nullable=False, default=dict)

    model_meta = relationship("ModelMetadata", back_populates="metrics")


class ForecastPrediction(Base):
    __tablename__ = "forecast_predictions"
    __table_args__ = (Index("ix_forecast_loc_target_ts", "location_id", "target_timestamp"),)

    id = Column(Integer, primary_key=True)
    location_id = Column(Integer, ForeignKey("locations.id", ondelete="CASCADE"), nullable=False, index=True)
    model_version = Column(String(64), nullable=False, index=True)
    issued_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)
    target_timestamp = Column(DateTime(timezone=True), nullable=False, index=True)
    horizon_hours = Column(Integer, nullable=False)
    pred_temp_c = Column(Float, nullable=True)
    pred_rainfall_mm = Column(Float, nullable=True)
    pred_rain_prob = Column(Float, nullable=True)
    pred_humidity_pct = Column(Float, nullable=True)
    pred_wind_kmh = Column(Float, nullable=True)
    pred_pressure_hpa = Column(Float, nullable=True)
    temp_uncertainty_c = Column(Float, nullable=True)
    method = Column(String(64), nullable=False, default="ml_engine")

    location = relationship("Location", back_populates="forecasts")
    errors = relationship("PredictionError", back_populates="forecast", cascade="all, delete-orphan")


class PredictionError(Base):
    __tablename__ = "prediction_errors"

    id = Column(Integer, primary_key=True)
    forecast_id = Column(Integer, ForeignKey("forecast_predictions.id", ondelete="CASCADE"), nullable=False, index=True)
    location_code = Column(String(32), nullable=False, index=True)
    model_version = Column(String(64), nullable=False, index=True)
    actual_temp_c = Column(Float, nullable=True)
    actual_rainfall_mm = Column(Float, nullable=True)
    temp_abs_error_c = Column(Float, nullable=True)
    rain_abs_error_mm = Column(Float, nullable=True)
    evaluated_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)

    forecast = relationship("ForecastPrediction", back_populates="errors")


class WeatherAlert(Base):
    __tablename__ = "weather_alerts"

    id = Column(Integer, primary_key=True)
    location_id = Column(Integer, ForeignKey("locations.id", ondelete="CASCADE"), nullable=False, index=True)
    alert_type = Column(String(64), nullable=False, index=True)  # heavy_rain | extreme_rain | heatwave | unusual_wind
    severity = Column(String(32), nullable=False)
    probability = Column(Float, nullable=False)
    message = Column(Text, nullable=False)
    issued_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow, index=True)
    acknowledged = Column(Boolean, nullable=False, default=False)

    location = relationship("Location", back_populates="alerts")


class AnomalyRecord(Base):
    __tablename__ = "anomaly_records"

    id = Column(Integer, primary_key=True)
    location_id = Column(Integer, ForeignKey("locations.id", ondelete="CASCADE"), nullable=False, index=True)
    timestamp = Column(DateTime(timezone=True), nullable=False, index=True)
    isolation_forest_flag = Column(Boolean, nullable=False, default=False)
    lof_flag = Column(Boolean, nullable=False, default=False)
    autoencoder_flag = Column(Boolean, nullable=False, default=False)
    consensus_anomaly = Column(Boolean, nullable=False, default=False)
    anomaly_score = Column(Float, nullable=False, default=0.0)
    details = Column(JSON, nullable=False, default=dict)
    detected_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)

    location = relationship("Location", back_populates="anomalies")


class UserAccount(Base):
    __tablename__ = "user_accounts"

    id = Column(Integer, primary_key=True)
    email = Column(String(255), unique=True, nullable=False, index=True)
    full_name = Column(String(120), nullable=False)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(32), nullable=False, default="viewer")  # viewer | analyst | admin
    is_active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)
