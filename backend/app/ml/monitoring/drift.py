"""Stage 11: Model monitoring (forecast vs observed error, PSI data drift, concept drift, retrain advice)."""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from ...core.config import settings
from ..evaluation.metrics import regression_metrics


def _psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index between reference (train) and recent observations."""
    e = expected[np.isfinite(expected)]
    a = actual[np.isfinite(actual)]
    if len(e) < 20 or len(a) < 10:
        return 0.0
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(e, quantiles))
    if len(edges) < 3:
        return 0.0
    e_cnt, _ = np.histogram(e, bins=edges)
    a_cnt, _ = np.histogram(a, bins=edges)
    e_pct = np.clip(e_cnt / max(1, e_cnt.sum()), 1e-4, 1.0)
    a_pct = np.clip(a_cnt / max(1, a_cnt.sum()), 1e-4, 1.0)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def compute_data_drift(
    reference_df: pd.DataFrame,
    recent_df: pd.DataFrame,
    columns: List[str] | None = None,
) -> Dict[str, Any]:
    cols = columns or ["temperature_c", "humidity_pct", "rainfall_mm", "pressure_hpa", "wind_speed_kmh"]
    feature_drift: List[Dict[str, Any]] = []
    max_psi = 0.0
    for c in cols:
        if c not in reference_df.columns or c not in recent_df.columns:
            continue
        psi_val = _psi(reference_df[c].to_numpy(dtype=float), recent_df[c].to_numpy(dtype=float))
        max_psi = max(max_psi, psi_val)
        status = "stable" if psi_val < 0.1 else ("moderate_shift" if psi_val < 0.25 else "significant_drift")
        feature_drift.append({
            "feature": c,
            "psi": round(psi_val, 4),
            "ref_mean": round(float(reference_df[c].mean()), 3),
            "recent_mean": round(float(recent_df[c].mean()), 3),
            "status": status,
        })
    return {
        "max_psi": round(max_psi, 4),
        "drift_detected": max_psi >= 0.25,
        "features": feature_drift,
    }


def evaluate_forecast_vs_actuals(
    records: List[Dict[str, Any]],
    baseline_temp_mae: float | None = None,
) -> Dict[str, Any]:
    """Compare stored forecast predictions against observed ground truth."""
    if not records:
        return {
            "evaluated_count": 0,
            "temperature": {"mae": None, "rmse": None, "r2": None, "bias": None},
            "rainfall": {"mae": None, "rmse": None, "r2": None, "bias": None},
            "retrain_recommended": False,
            "reason": "No matched forecast-observation pairs recorded yet.",
        }

    df = pd.DataFrame(records)
    temp_m = regression_metrics(df["actual_temp_c"].to_numpy(), df["pred_temp_c"].to_numpy()) if "actual_temp_c" in df else {}
    rain_m = regression_metrics(df["actual_rainfall_mm"].to_numpy(), df["pred_rainfall_mm"].to_numpy()) if "actual_rainfall_mm" in df else {}

    degradation = False
    reason = "Model performance within expected operating bounds."
    if temp_m.get("mae") is not None:
        if temp_m["mae"] > settings.drift_mae_threshold_c:
            degradation = True
            reason = f"Observed temperature MAE ({temp_m['mae']}°C) exceeds threshold ({settings.drift_mae_threshold_c}°C)."
        elif baseline_temp_mae is not None and temp_m["mae"] > baseline_temp_mae * 1.5:
            degradation = True
            reason = f"Observed temperature MAE ({temp_m['mae']}°C) degraded >50% vs test baseline ({baseline_temp_mae}°C)."

    return {
        "evaluated_count": int(len(df)),
        "temperature": temp_m,
        "rainfall": rain_m,
        "retrain_recommended": degradation,
        "reason": reason,
    }
