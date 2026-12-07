"""Model registry, performance evaluation, training laboratory, experiments, and monitoring endpoints."""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..core.config import settings
from ..core.security import require_roles
from ..database import ModelExperiment, ModelMetadata, PredictionError, SessionLocal, get_db
from ..ml.forecasting.engine import ModelNotLoadedError, get_engine, reload_engine
from ..ml.monitoring.drift import compute_data_drift, evaluate_forecast_vs_actuals
from ..ml.training.orchestrator import load_registry, run_training_pipeline
from ..schemas.weather import TrainRequest
from ..services.weather_service import evaluate_stored_forecasts, sync_training_metadata_to_db

router = APIRouter(prefix="/models", tags=["models"])

_train_state: Dict[str, Any] = {
    "running": False,
    "started_at": None,
    "finished_at": None,
    "error": None,
    "last_version": None,
    "logs": [],
}
_train_lock = threading.Lock()


def _bg_train(fast: bool, n_trials: int, use_mlflow: bool) -> None:
    def _append_log(msg: str):
        with _train_lock:
            _train_state["logs"] = (_train_state["logs"] + [f"{datetime.now(timezone.utc).strftime('%H:%M:%S')} {msg}"])[-80:]

    try:
        report = run_training_pipeline(fast=fast, n_trials=n_trials, use_mlflow=use_mlflow, log_cb=_append_log)
        db = SessionLocal()
        try:
            sync_training_metadata_to_db(db, report)
        finally:
            db.close()
        reload_engine()
        with _train_lock:
            _train_state["last_version"] = report["version"]
            _train_state["error"] = None
    except Exception as exc:
        with _train_lock:
            _train_state["error"] = str(exc)
    finally:
        with _train_lock:
            _train_state["running"] = False
            _train_state["finished_at"] = datetime.now(timezone.utc).isoformat()


@router.get("")
def list_models(db: Session = Depends(get_db)):
    reg = load_registry()
    db_rows = db.query(ModelMetadata).order_by(ModelMetadata.trained_at.desc()).limit(20).all()
    return {
        "active_version": reg.get("active_version"),
        "latest_version": reg.get("latest_version"),
        "promoted_at": reg.get("promoted_at"),
        "history": reg.get("history", []),
        "db_versions": [
            {
                "version": r.version,
                "task_name": r.task_name,
                "model_type": r.model_type,
                "is_active": r.is_active,
                "passed_validation": r.passed_validation,
                "trained_at": r.trained_at.isoformat(),
            }
            for r in db_rows
        ],
    }


@router.get("/performance")
def model_performance(version: str | None = None):
    reg = load_registry()
    target_dir = None
    if version:
        cand = settings.models_dir / version
        if cand.exists():
            target_dir = cand
    elif reg.get("active_dir"):
        target_dir = Path(reg["active_dir"])

    if target_dir and (target_dir / "evaluation_report.json").exists():
        return json.loads((target_dir / "evaluation_report.json").read_text(encoding="utf-8"))

    latest_report = settings.reports_dir / "latest_evaluation_report.json"
    if latest_report.exists():
        return json.loads(latest_report.read_text(encoding="utf-8"))
    raise HTTPException(503, "No trained model evaluation report available yet. Train models first.")


@router.post("/train", status_code=202)
def trigger_training(req: TrainRequest, _user=Depends(require_roles("admin", "analyst"))):
    with _train_lock:
        if _train_state["running"]:
            raise HTTPException(409, "Model training is already in progress.")
        _train_state.update(
            running=True,
            started_at=datetime.now(timezone.utc).isoformat(),
            finished_at=None,
            error=None,
            logs=["Training queued..."],
        )
    t = threading.Thread(target=_bg_train, args=(req.fast, req.n_trials, req.use_mlflow), daemon=True)
    t.start()
    return {"status": "started", "fast": req.fast, "n_trials": req.n_trials}


@router.get("/train/status")
def training_status():
    with _train_lock:
        return dict(_train_state)


@router.get("/experiments")
def list_experiments(db: Session = Depends(get_db)):
    exps = db.query(ModelExperiment).order_by(ModelExperiment.created_at.desc()).limit(30).all()
    reg = load_registry()
    return {
        "mlflow_tracking_uri": settings.mlflow_tracking_uri,
        "registry_history": reg.get("history", []),
        "experiments": [
            {
                "id": e.id,
                "version": e.version,
                "mlflow_run_id": e.mlflow_run_id,
                "train_rows": e.train_rows,
                "val_rows": e.val_rows,
                "test_rows": e.test_rows,
                "train_seconds": e.train_seconds,
                "status": e.status,
                "summary": e.summary,
                "created_at": e.created_at.isoformat(),
            }
            for e in exps
        ],
    }


@router.get("/monitoring")
def model_monitoring(db: Session = Depends(get_db)):
    reg = load_registry()
    proc_path = settings.processed_dir / "observations_processed.parquet"
    drift_res: Dict[str, Any] = {"max_psi": 0.0, "drift_detected": False, "features": []}
    baseline_mae = None

    try:
        eng = get_engine()
        temp_info = eng.evaluation.get("tabular", {}).get("regression", {}).get("temperature", {})
        bm = temp_info.get("best_model")
        if bm:
            baseline_mae = temp_info["candidates"][bm]["test"].get("mae")
    except ModelNotLoadedError:
        pass

    if proc_path.exists():
        df = pd.read_parquet(proc_path).sort_values("timestamp")
        if len(df) > 200:
            cut = int(len(df) * 0.70)
            ref_df = df.iloc[:cut]
            recent_df = df.iloc[max(cut, len(df) - 1000) :]
            drift_res = compute_data_drift(ref_df, recent_df)

    matched = evaluate_stored_forecasts(db)["matched_records"]
    fc_eval = evaluate_forecast_vs_actuals(matched, baseline_temp_mae=baseline_mae)
    stored_errors = db.query(PredictionError).order_by(PredictionError.evaluated_at.desc()).limit(50).all()

    retrain_recommended = bool(drift_res.get("drift_detected") or fc_eval.get("retrain_recommended"))
    return {
        "active_version": reg.get("active_version"),
        "baseline_test_temp_mae": baseline_mae,
        "data_drift": drift_res,
        "forecast_vs_observed": fc_eval,
        "recent_errors": [
            {
                "location_code": e.location_code,
                "model_version": e.model_version,
                "actual_temp_c": e.actual_temp_c,
                "temp_abs_error_c": e.temp_abs_error_c,
                "rain_abs_error_mm": e.rain_abs_error_mm,
                "evaluated_at": e.evaluated_at.isoformat(),
            }
            for e in stored_errors
        ],
        "retrain_recommended": retrain_recommended,
        "version_history": reg.get("history", []),
    }
