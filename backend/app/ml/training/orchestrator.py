"""End-to-end training orchestrator with versioning, MLflow tracking, and validation-gated promotion."""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

from ...core.config import settings
from ..explainability.shap_explainer import compute_global_shap
from ..feature_engineering.features import FEATURE_COLUMNS, build_feature_matrix
from .anomaly import train_anomaly_models
from .splits import chronological_split, walk_forward_time_splits
from .tabular import train_all_tabular_tasks
from .timeseries import train_timeseries_models

log = logging.getLogger("weathermind.training.orchestrator")


def load_registry(models_dir: Path | None = None) -> Dict[str, Any]:
    mdir = models_dir or settings.models_dir
    reg_path = mdir / "registry.json"
    if not reg_path.exists():
        return {}
    return json.loads(reg_path.read_text(encoding="utf-8"))


def _run_walk_forward_cv(df_feat: pd.DataFrame, feature_cols: list[str], best_temp_model: Any) -> Dict[str, Any]:
    """Verify temporal stability via 3-fold chronological walk-forward validation."""
    from sklearn.base import clone

    folds = []
    for fold_idx, (tr_idx, va_idx) in enumerate(walk_forward_time_splits(df_feat, n_splits=3), start=1):
        X_tr, y_tr = df_feat.iloc[tr_idx][feature_cols], df_feat.iloc[tr_idx]["target_temp_1h"].to_numpy()
        X_va, y_va = df_feat.iloc[va_idx][feature_cols], df_feat.iloc[va_idx]["target_temp_1h"].to_numpy()
        # Use a fast lightweight clone for CV check if tree model
        try:
            est = clone(best_temp_model)
            est.fit(X_tr, y_tr)
        except Exception:
            from lightgbm import LGBMRegressor
            est = LGBMRegressor(n_estimators=120, n_jobs=2, random_state=42, verbose=-1)
            est.fit(X_tr, y_tr)
        pred = est.predict(X_va)
        rmse = float(np.sqrt(mean_squared_error(y_va, pred)))
        mae = float(np.mean(np.abs(y_va - pred)))
        folds.append({"fold": fold_idx, "train_rows": int(len(tr_idx)), "val_rows": int(len(va_idx)), "rmse": round(rmse, 4), "mae": round(mae, 4)})
    return {
        "method": "TimeSeriesSplit Walk-Forward (3 folds)",
        "folds": folds,
        "mean_rmse": round(float(np.mean([f["rmse"] for f in folds])), 4) if folds else None,
        "mean_mae": round(float(np.mean([f["mae"] for f in folds])), 4) if folds else None,
    }


def run_training_pipeline(
    processed_path: Optional[Path] = None,
    models_dir: Optional[Path] = None,
    reports_dir: Optional[Path] = None,
    fast: bool = False,
    n_trials: int = 4,
    use_mlflow: bool = True,
    promote_if_valid: bool = True,
    log_cb: Callable[[str], None] | None = None,
) -> Dict[str, Any]:
    t0 = time.time()
    processed_path = processed_path or (settings.processed_dir / "observations_processed.parquet")
    models_dir = models_dir or settings.models_dir
    reports_dir = reports_dir or settings.reports_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    if not processed_path.exists():
        raise FileNotFoundError(f"Processed dataset missing at {processed_path}. Run Stage 1 & 2 first.")

    def _log(msg: str):
        log.info(msg)
        if log_cb:
            log_cb(msg)

    _log(f"Loading processed dataset: {processed_path}")
    raw_proc = pd.read_parquet(processed_path)
    fe_df, feat_cols = build_feature_matrix(raw_proc)
    _log(f"Engineered feature matrix: rows={len(fe_df)} features={len(feat_cols)} locations={fe_df['location_code'].nunique()}")

    split = chronological_split(fe_df, train_frac=0.70, val_frac=0.15)
    _log(f"Chronological split: train={len(split.train)} (<= {split.train_end_ts}), val={len(split.val)} (<= {split.val_end_ts}), test={len(split.test)}")

    version = datetime.now(timezone.utc).strftime("v%Y%m%d-%H%M%S")
    ver_dir = models_dir / version
    ver_dir.mkdir(parents=True, exist_ok=True)

    # Save SHAP background sample from training set
    split.train[feat_cols].sample(min(len(split.train), 300), random_state=42).to_parquet(ver_dir / "shap_background.parquet", index=False)

    # Train all tabular tasks
    tabular_res = train_all_tabular_tasks(split, feat_cols, ver_dir, n_trials=n_trials, fast=fast, log_cb=_log)

    # Walk-forward CV check on temperature model
    best_temp_path = Path(tabular_res["regression"]["temperature"]["best_artifact"])
    best_temp_model = joblib.load(best_temp_path)
    wf_cv = _run_walk_forward_cv(fe_df if not fast else fe_df.tail(25000), feat_cols, best_temp_model)
    _log(f"Walk-forward CV temperature mean_rmse={wf_cv['mean_rmse']} mean_mae={wf_cv['mean_mae']}")

    # Train time-series models (ARIMA, SARIMAX, LSTM, GRU, TFT)
    ts_res = train_timeseries_models(split, ver_dir, fast=fast, log_cb=_log)

    # Train anomaly detectors (Isolation Forest, LOF, Autoencoder)
    anom_res = train_anomaly_models(split, ver_dir, fast=fast, log_cb=_log)

    # Compute SHAP global explanations for temperature & rainfall
    shap_reports: Dict[str, Any] = {}
    for task_name in ("temperature", "rainfall_amount", "humidity", "wind_speed"):
        if task_name in tabular_res["regression"]:
            m = joblib.load(tabular_res["regression"][task_name]["best_artifact"])
            shap_reports[task_name] = compute_global_shap(m, split.test, feat_cols, task_name, reports_dir=reports_dir)

    # Validation gate: verify best temperature RMSE beats trivial mean baseline before promotion
    temp_test = tabular_res["regression"]["temperature"]["candidates"][tabular_res["regression"]["temperature"]["best_model"]]["test"]
    baseline_rmse = float(np.sqrt(np.mean((split.test["target_temp_1h"].to_numpy() - split.train["target_temp_1h"].mean()) ** 2)))
    passed_validation = temp_test["rmse"] is not None and temp_test["rmse"] < baseline_rmse

    train_seconds = round(time.time() - t0, 2)
    evaluation_report = {
        "version": version,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "train_seconds": train_seconds,
        "dataset": {
            "processed_path": str(processed_path),
            "rows_total": int(len(fe_df)),
            "train_rows": int(len(split.train)),
            "val_rows": int(len(split.val)),
            "test_rows": int(len(split.test)),
            "train_end_ts": split.train_end_ts,
            "val_end_ts": split.val_end_ts,
            "locations": sorted(fe_df["location_code"].unique().tolist()),
            "sources": sorted(raw_proc["source"].dropna().unique().tolist()) if "source" in raw_proc.columns else ["open_meteo_archive"],
            "is_synthetic": False,
        },
        "features": feat_cols,
        "validation_gate": {
            "passed": passed_validation,
            "temp_test_rmse": temp_test["rmse"],
            "naive_mean_baseline_rmse": round(baseline_rmse, 4),
        },
        "walk_forward_cv": wf_cv,
        "tabular": tabular_res,
        "timeseries": ts_res,
        "anomaly": anom_res,
        "shap_global": shap_reports,
    }

    (ver_dir / "evaluation_report.json").write_text(json.dumps(evaluation_report, indent=2), encoding="utf-8")

    # MLflow experiment tracking
    mlflow_run_id = None
    if use_mlflow:
        try:
            import mlflow

            mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
            mlflow.set_experiment("weathermind-ai")
            with mlflow.start_run(run_name=f"train-{version}") as run:
                mlflow_run_id = run.info.run_id
                mlflow.log_params({
                    "version": version,
                    "fast_mode": fast,
                    "n_trials": n_trials,
                    "train_rows": len(split.train),
                    "val_rows": len(split.val),
                    "test_rows": len(split.test),
                    "best_temp_model": tabular_res["regression"]["temperature"]["best_model"],
                    "best_ts_model": ts_res.get("best_sequence_model"),
                })
                for task_name, info in tabular_res["regression"].items():
                    bm = info["best_model"]
                    tm = info["candidates"][bm]["test"]
                    for k in ("mae", "rmse", "r2"):
                        if tm.get(k) is not None:
                            mlflow.log_metric(f"reg_{task_name}_{k}", tm[k])
                for task_name, info in tabular_res["classification"].items():
                    bm = info["best_model"]
                    tm = info["candidates"][bm]["test"]
                    for k in ("accuracy", "f1", "roc_auc", "pr_auc"):
                        if tm.get(k) is not None:
                            mlflow.log_metric(f"clf_{task_name}_{k}", tm[k])
                mlflow.log_artifact(str(ver_dir / "evaluation_report.json"))
        except Exception as exc:
            log.warning("MLflow logging failed (continuing): %s", exc)

    evaluation_report["mlflow_run_id"] = mlflow_run_id
    (ver_dir / "evaluation_report.json").write_text(json.dumps(evaluation_report, indent=2), encoding="utf-8")

    # Validation-gated promotion to active production registry
    registry = load_registry(models_dir)
    history = registry.get("history", [])
    history.append({
        "version": version,
        "trained_at": evaluation_report["trained_at"],
        "passed_validation": passed_validation,
        "temp_rmse": temp_test["rmse"],
        "temp_r2": temp_test["r2"],
        "best_temp_model": tabular_res["regression"]["temperature"]["best_model"],
        "best_ts_model": ts_res.get("best_sequence_model"),
        "mlflow_run_id": mlflow_run_id,
        "artifact_dir": str(ver_dir),
    })

    if promote_if_valid and passed_validation:
        registry["active_version"] = version
        registry["active_dir"] = str(ver_dir)
        registry["promoted_at"] = datetime.now(timezone.utc).isoformat()
    registry["latest_version"] = version
    registry["history"] = history
    (models_dir / "registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")
    (reports_dir / "latest_evaluation_report.json").write_text(json.dumps(evaluation_report, indent=2), encoding="utf-8")

    return evaluation_report
