"""Stage 6: SHAP explainability (global importance, beeswarm summaries, local attribution)."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from ..feature_engineering.features import FEATURE_GROUPS

log = logging.getLogger("weathermind.explainability.shap")


def _extract_shap_values(model: Any, X: pd.DataFrame, background: pd.DataFrame | None = None) -> Tuple[np.ndarray, float]:
    """Return 2D SHAP matrix (n_rows, n_features) and scalar base value."""
    est = model
    X_eval = X
    bg_eval = background if background is not None else X.iloc[: min(100, len(X))]

    if isinstance(est, Pipeline):
        # StandardScaler + Linear/LogisticRegression
        scaler = est.steps[0][1]
        inner = est.steps[-1][1]
        X_scaled = scaler.transform(X_eval)
        bg_scaled = scaler.transform(bg_eval)
        expl = shap.LinearExplainer(inner, bg_scaled)
        vals = np.asarray(expl.shap_values(X_scaled), dtype=float)
        ev = expl.expected_value
    else:
        expl = shap.TreeExplainer(est)
        vals = expl.shap_values(X_eval, check_additivity=False)
        ev = expl.expected_value

    if isinstance(vals, list):
        # Binary classifier returns [neg, pos]
        vals = np.asarray(vals[1], dtype=float)
        base = float(ev[1]) if isinstance(ev, (list, np.ndarray)) and len(np.atleast_1d(ev)) > 1 else float(np.atleast_1d(ev)[0])
    else:
        arr = np.asarray(vals, dtype=float)
        if arr.ndim == 3:
            vals = arr[:, :, 1]
            base = float(np.atleast_1d(ev)[1]) if len(np.atleast_1d(ev)) > 1 else float(np.atleast_1d(ev)[0])
        else:
            vals = arr
            base = float(np.atleast_1d(ev)[0]) if np.ndim(ev) > 0 else float(ev)
    return vals, base


def compute_global_shap(
    model: Any,
    X_sample: pd.DataFrame,
    feature_cols: List[str],
    task_name: str,
    reports_dir: Path | None = None,
) -> Dict[str, Any]:
    xs = X_sample[feature_cols].iloc[: min(400, len(X_sample))].copy()
    vals, base = _extract_shap_values(model, xs)
    mean_abs = np.abs(vals).mean(axis=0)
    order = np.argsort(-mean_abs)

    group_totals: Dict[str, float] = {}
    for f, v in zip(feature_cols, mean_abs):
        grp = FEATURE_GROUPS.get(f, "Other")
        group_totals[grp] = group_totals.get(grp, 0.0) + float(v)
    tot = sum(group_totals.values()) or 1.0

    top_features = [
        {
            "feature": feature_cols[j],
            "group": FEATURE_GROUPS.get(feature_cols[j], "Other"),
            "mean_abs_shap": round(float(mean_abs[j]), 5),
        }
        for j in order[:15]
    ]

    beeswarm: Dict[str, Any] = {}
    rng = np.random.default_rng(42)
    pick = rng.choice(len(xs), size=min(150, len(xs)), replace=False)
    for j in order[:10]:
        f = feature_cols[j]
        pct = pd.Series(xs[f].to_numpy()).rank(pct=True).to_numpy()
        beeswarm[f] = [
            {
                "shap": round(float(vals[i, j]), 4),
                "value": round(float(xs.iloc[i][f]), 3),
                "pct": round(float(pct[i]), 3),
            }
            for i in pick
        ]

    if reports_dir is not None:
        reports_dir.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(9, 5.5))
        names = [t["feature"] for t in top_features[:12]][::-1]
        scores = [t["mean_abs_shap"] for t in top_features[:12]][::-1]
        ax.barh(names, scores, color="#0284c7")
        ax.set_title(f"SHAP Global Feature Importance ({task_name})")
        ax.set_xlabel("Mean |SHAP value|")
        plt.tight_layout()
        fig.savefig(reports_dir / f"shap_{task_name}_summary.png", dpi=140)
        plt.close(fig)

    return {
        "task": task_name,
        "base_value": round(base, 4),
        "sample_size": int(len(xs)),
        "top_features": top_features,
        "group_share": {k: round(v / tot, 4) for k, v in sorted(group_totals.items(), key=lambda kv: -kv[1])},
        "beeswarm": beeswarm,
        "note": "SHAP values quantify feature associations with model output, not physical causation.",
    }


def explain_prediction(
    model: Any,
    X_row: pd.DataFrame,
    feature_cols: List[str],
    background: pd.DataFrame | None = None,
    unit: str = "",
) -> Dict[str, Any]:
    xr = X_row[feature_cols].iloc[[0]]
    vals, base = _extract_shap_values(model, xr, background=background[feature_cols] if background is not None else None)
    v = vals[0]
    pred_val = float(model.predict(xr)[0]) if hasattr(model, "predict") else base + float(v.sum())

    order = np.argsort(-np.abs(v))
    contributions = []
    for j in order[:10]:
        f = feature_cols[j]
        s = float(v[j])
        contributions.append(
            {
                "feature": f,
                "group": FEATURE_GROUPS.get(f, "Other"),
                "value": round(float(xr.iloc[0][f]), 4),
                "shap_value": round(s, 4),
                "direction": "increases" if s >= 0 else "decreases",
            }
        )

    top3 = contributions[:3]
    summary_text = "; ".join(
        f"{c['feature']} ({c['value']}) {c['direction']} output by {abs(c['shap_value']):.3f} {unit}".strip()
        for c in top3
    )
    return {
        "base_value": round(base, 4),
        "model_output": round(pred_val, 4),
        "contributions": contributions,
        "summary": f"Model attribution (correlational, not causal): {summary_text}",
    }
