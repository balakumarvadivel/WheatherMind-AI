"""Stage 6: Rigorous regression, classification, residual, seasonal, and spatial evaluation metrics."""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

from ..preprocessing.eda import SEASON_MAP


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[mask], yp[mask]
    if len(yt) == 0:
        return {"mae": None, "rmse": None, "r2": None, "bias": None, "mape_pct": None, "n": 0}

    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp)) if np.std(yt) > 1e-9 else 0.0
    bias = float(np.mean(yp - yt))

    # Safe MAPE over non-trivial magnitudes (|y_true| >= 1.0) so zero rainfall/0C doesn't blow up
    nz = np.abs(yt) >= 1.0
    mape = float(np.mean(np.abs((yt[nz] - yp[nz]) / yt[nz])) * 100.0) if nz.any() else None

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "bias": round(bias, 4),
        "mape_pct": round(mape, 3) if mape is not None else None,
        "n": int(len(yt)),
    }


def classification_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, Any]:
    yt = np.asarray(y_true, dtype=int)
    yp_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    yp = (yp_prob >= threshold).astype(int)
    has_both = len(np.unique(yt)) == 2
    roc = float(roc_auc_score(yt, yp_prob)) if has_both else None
    pr = float(average_precision_score(yt, yp_prob)) if has_both else None
    cm = confusion_matrix(yt, yp, labels=[0, 1]).tolist()
    return {
        "accuracy": round(float(accuracy_score(yt, yp)), 4),
        "precision": round(float(precision_score(yt, yp, zero_division=0)), 4),
        "recall": round(float(recall_score(yt, yp, zero_division=0)), 4),
        "f1": round(float(f1_score(yt, yp, zero_division=0)), 4),
        "roc_auc": round(roc, 4) if roc is not None else None,
        "pr_auc": round(pr, 4) if pr is not None else None,
        "confusion_matrix": cm,
        "positive_rate": round(float(yt.mean()), 4),
        "n": int(len(yt)),
    }


def actual_vs_predicted_sample(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    timestamps: pd.Series | None = None,
    locations: pd.Series | None = None,
    max_points: int = 250,
) -> List[Dict[str, Any]]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    n = len(yt)
    if n == 0:
        return []
    idx = np.unique(np.linspace(0, n - 1, min(max_points, n)).astype(int))
    rows = []
    for i in idx:
        row: Dict[str, Any] = {
            "actual": round(float(yt[i]), 3),
            "predicted": round(float(yp[i]), 3),
            "residual": round(float(yp[i] - yt[i]), 3),
        }
        if timestamps is not None:
            row["timestamp"] = pd.Timestamp(timestamps.iloc[i]).isoformat()
        if locations is not None:
            row["location_code"] = str(locations.iloc[i])
        rows.append(row)
    return rows


def residual_histogram(y_true: np.ndarray, y_pred: np.ndarray, bins: int = 24) -> List[Dict[str, Any]]:
    res = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    res = res[np.isfinite(res)]
    if len(res) == 0:
        return []
    counts, edges = np.histogram(res, bins=bins)
    return [
        {"bin_center": round(float((edges[i] + edges[i + 1]) / 2.0), 3), "count": int(counts[i])}
        for i in range(len(counts))
    ]


def seasonal_breakdown(df_test: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray) -> List[Dict[str, Any]]:
    ts = pd.to_datetime(df_test["timestamp"], utc=True)
    seasons = ts.dt.month.map(SEASON_MAP)
    out = []
    for season_name in ["Winter (DJF)", "Summer (MAM)", "SW Monsoon (JJAS)", "NE Monsoon (OND)"]:
        mask = (seasons == season_name).to_numpy()
        if mask.any():
            m = regression_metrics(y_true[mask], y_pred[mask])
            out.append({"season": season_name, **m})
    return out


def location_breakdown(df_test: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray) -> List[Dict[str, Any]]:
    out = []
    for code, grp in df_test.groupby("location_code"):
        idx = grp.index.to_numpy()
        m = regression_metrics(y_true[idx], y_pred[idx])
        name = str(grp["location_name"].iloc[0]) if "location_name" in grp.columns else str(code)
        out.append({"location_code": str(code), "location_name": name, **m})
    return out
