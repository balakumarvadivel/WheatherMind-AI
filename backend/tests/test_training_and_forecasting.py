"""Tests for Stages 4-7 & 11: Training pipeline, saving/reloading, prediction, SHAP, and monitoring."""
from __future__ import annotations

from app.ml.forecasting.engine import WeatherMindEngine
from app.ml.monitoring.drift import compute_data_drift, evaluate_forecast_vs_actuals
from app.ml.preprocessing.cleaner import clean_and_validate
from app.ml.training.orchestrator import run_training_pipeline


def test_end_to_end_training_loading_and_prediction(tmp_path, sample_weather_df):
    raw_dir = tmp_path / "raw"
    inter_dir = tmp_path / "intermediate"
    proc_dir = tmp_path / "processed"
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    raw_dir.mkdir(parents=True)

    raw_path = raw_dir / "observations_raw.parquet"
    sample_weather_df.to_parquet(raw_path, index=False)
    clean_and_validate(raw_path=raw_path, intermediate_dir=inter_dir, processed_dir=proc_dir)

    rep = run_training_pipeline(
        processed_path=proc_dir / "observations_processed.parquet",
        models_dir=models_dir,
        reports_dir=reports_dir,
        fast=True,
        n_trials=2,
        use_mlflow=False,
    )
    assert rep["validation_gate"]["passed"] is True
    assert "temperature" in rep["tabular"]["regression"]
    assert "rainfall_classification" in rep["tabular"]["classification"]
    assert "isolation_forest" in rep["anomaly"]

    # Load saved artifacts via WeatherMindEngine and generate forecast + SHAP
    eng = WeatherMindEngine(models_dir=models_dir)
    hist = sample_weather_df[sample_weather_df["location_code"] == "TN-CHN"].tail(72).copy()
    out = eng.generate_forecast(hist)
    assert out["model_version"] == rep["version"]
    assert out["predictions"]["temperature_c"] is not None
    assert 0.0 <= out["predictions"]["rainfall_probability"] <= 1.0
    assert len(out["hourly_24h"]) >= 1
    assert "temperature" in out["explainability"]
    assert len(out["explainability"]["temperature"]["contributions"]) > 0


def test_monitoring_drift_and_error_evaluation(sample_weather_df):
    ref = sample_weather_df.iloc[:300].copy()
    shifted = sample_weather_df.iloc[300:500].copy()
    shifted["temperature_c"] += 12.0  # induce clear data drift

    drift = compute_data_drift(ref, shifted)
    assert drift["drift_detected"] is True
    assert drift["max_psi"] >= 0.25

    fc_eval = evaluate_forecast_vs_actuals(
        [{"pred_temp_c": 30.0, "actual_temp_c": 34.5, "pred_rainfall_mm": 0.0, "actual_rainfall_mm": 2.0}],
        baseline_temp_mae=1.0,
    )
    assert fc_eval["retrain_recommended"] is True
