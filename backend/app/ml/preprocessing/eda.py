"""Stage 2: Exploratory Data Analysis (statistics, seasonal decomposition, charts, JSON report)."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose

from ...core.config import settings

log = logging.getLogger("weathermind.preprocessing.eda")

SEASON_MAP = {
    12: "Winter (DJF)", 1: "Winter (DJF)", 2: "Winter (DJF)",
    3: "Summer (MAM)", 4: "Summer (MAM)", 5: "Summer (MAM)",
    6: "SW Monsoon (JJAS)", 7: "SW Monsoon (JJAS)", 8: "SW Monsoon (JJAS)", 9: "SW Monsoon (JJAS)",
    10: "NE Monsoon (OND)", 11: "NE Monsoon (OND)",
}

EDA_VARS = [
    "temperature_c", "humidity_pct", "dew_point_c", "rainfall_mm",
    "pressure_hpa", "wind_speed_kmh", "wind_direction_deg", "cloud_cover_pct", "solar_radiation_wm2",
]


def _histogram(series: pd.Series, bins: int = 20) -> List[Dict[str, Any]]:
    s = series.dropna().to_numpy(dtype=float)
    if len(s) == 0:
        return []
    counts, edges = np.histogram(s, bins=bins)
    return [
        {"bin_start": round(float(edges[i]), 2), "bin_end": round(float(edges[i + 1]), 2), "label": f"{edges[i]:.1f}", "count": int(counts[i])}
        for i in range(len(counts))
    ]


def _wind_rose(df: pd.DataFrame) -> List[Dict[str, Any]]:
    valid = df[["wind_direction_deg", "wind_speed_kmh"]].dropna()
    if valid.empty:
        return []
    dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    sector_idx = (((valid["wind_direction_deg"] + 22.5) % 360.0) // 45.0).astype(int)
    valid = valid.assign(sector=sector_idx)
    out = []
    for i, label in enumerate(dirs):
        sub = valid[valid["sector"] == i]
        out.append({
            "direction": label,
            "count": int(len(sub)),
            "share_pct": round(float(len(sub) / len(valid) * 100.0), 2),
            "mean_speed_kmh": round(float(sub["wind_speed_kmh"].mean()), 2) if len(sub) else 0.0,
        })
    return out


def generate_eda_report(
    processed_path: Path | None = None,
    intermediate_path: Path | None = None,
    reports_dir: Path | None = None,
) -> Dict[str, Any]:
    processed_path = processed_path or (settings.processed_dir / "observations_processed.parquet")
    intermediate_path = intermediate_path or (settings.intermediate_dir / "observations_intermediate.parquet")
    reports_dir = reports_dir or settings.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(processed_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["month"] = df["timestamp"].dt.month
    df["hour"] = df["timestamp"].dt.hour
    df["season"] = df["month"].map(SEASON_MAP)

    inter = pd.read_parquet(intermediate_path) if intermediate_path.exists() else df
    quality_path = settings.intermediate_dir / "quality_report.json"
    quality = json.loads(quality_path.read_text(encoding="utf-8")) if quality_path.exists() else {}

    # Summary stats
    summary_stats: Dict[str, Dict[str, float]] = {}
    for col in EDA_VARS:
        if col in df.columns and df[col].notna().any():
            s = df[col].dropna()
            summary_stats[col] = {
                "mean": round(float(s.mean()), 3),
                "std": round(float(s.std()), 3),
                "min": round(float(s.min()), 3),
                "p25": round(float(s.quantile(0.25)), 3),
                "median": round(float(s.median()), 3),
                "p75": round(float(s.quantile(0.75)), 3),
                "p95": round(float(s.quantile(0.95)), 3),
                "max": round(float(s.max()), 3),
            }

    # Monthly rainfall & temperature patterns
    monthly = (
        df.groupby("month")
        .agg(
            mean_temp_c=("temperature_c", "mean"),
            max_temp_c=("temperature_c", "max"),
            min_temp_c=("temperature_c", "min"),
            total_rainfall_mm=("rainfall_mm", "sum"),
            mean_rainfall_mm=("rainfall_mm", "mean"),
            mean_humidity_pct=("humidity_pct", "mean"),
            mean_pressure_hpa=("pressure_hpa", "mean"),
        )
        .reset_index()
    )
    monthly_records = [{k: (int(v) if k == "month" else round(float(v), 3)) for k, v in row.items()} for row in monthly.to_dict("records")]

    # Seasonal summary
    seasonal = (
        df.groupby("season")
        .agg(
            mean_temp_c=("temperature_c", "mean"),
            mean_humidity_pct=("humidity_pct", "mean"),
            mean_wind_kmh=("wind_speed_kmh", "mean"),
            total_rainfall_mm=("rainfall_mm", "sum"),
            rainy_hours=("label_rain_event", "sum"),
            observations=("temperature_c", "count"),
        )
        .reset_index()
    )
    seasonal_records = [
        {k: (v if k == "season" else (int(v) if k in {"rainy_hours", "observations"} else round(float(v), 3))) for k, v in row.items()}
        for row in seasonal.to_dict("records")
    ]

    # Location-based comparison
    loc_summary = (
        df.groupby(["location_code", "location_name"])
        .agg(
            observations=("temperature_c", "count"),
            mean_temp_c=("temperature_c", "mean"),
            max_temp_c=("temperature_c", "max"),
            min_temp_c=("temperature_c", "min"),
            total_rainfall_mm=("rainfall_mm", "sum"),
            mean_humidity_pct=("humidity_pct", "mean"),
            mean_wind_kmh=("wind_speed_kmh", "mean"),
            mean_pressure_hpa=("pressure_hpa", "mean"),
            heavy_rain_hours=("label_heavy_rain", "sum"),
            heatwave_hours=("label_heatwave", "sum"),
        )
        .reset_index()
    )
    location_records = [
        {
            k: (v if k in {"location_code", "location_name"} else (int(v) if k in {"observations", "heavy_rain_hours", "heatwave_hours"} else round(float(v), 2)))
            for k, v in row.items()
        }
        for row in loc_summary.to_dict("records")
    ]

    # Correlation matrix
    corr_cols = [c for c in EDA_VARS if c in df.columns and df[c].notna().sum() > 10]
    corr_df = df[corr_cols].corr().round(3).fillna(0.0)
    correlation_matrix = {"columns": corr_cols, "matrix": corr_df.to_dict()}

    # Rainfall correlations sorted
    rain_corrs = [
        {"feature": c, "correlation": round(float(corr_df.loc["rainfall_mm", c]), 4)}
        for c in corr_cols if c != "rainfall_mm"
    ]
    rain_corrs.sort(key=lambda x: -abs(x["correlation"]))

    # Seasonal decomposition on daily mean temperature for primary station (TN-CHN or first available)
    primary_code = "TN-CHN" if "TN-CHN" in df["location_code"].unique() else df["location_code"].iloc[0]
    daily_temp = (
        df[df["location_code"] == primary_code]
        .set_index("timestamp")["temperature_c"]
        .resample("1D")
        .mean()
        .dropna()
    )
    decomp_data: Dict[str, Any] = {"station": str(primary_code), "points": []}
    if len(daily_temp) >= 60:
        period = 30 if len(daily_temp) < 730 else 365
        dec = seasonal_decompose(daily_temp, model="additive", period=period, extrapolate_trend="freq")
        # Thin to ~180 points for clean API/chart display
        step = max(1, len(daily_temp) // 180)
        for ts, obs, tr, se, re in zip(
            daily_temp.index[::step],
            dec.observed.iloc[::step],
            dec.trend.iloc[::step],
            dec.seasonal.iloc[::step],
            dec.resid.iloc[::step],
        ):
            decomp_data["points"].append({
                "date": ts.strftime("%Y-%m-%d"),
                "observed": round(float(obs), 2),
                "trend": round(float(tr), 2),
                "seasonal": round(float(se), 2),
                "residual": round(float(re), 2),
            })

    # Generate publication-quality PNG charts in reports/
    sns.set_theme(style="whitegrid", palette="Blues_d")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.histplot(df["temperature_c"].dropna(), bins=35, kde=True, ax=axes[0], color="#0284c7")
    axes[0].set_title("Temperature Distribution (°C)")
    sns.histplot(df["humidity_pct"].dropna(), bins=30, kde=True, ax=axes[1], color="#0369a1")
    axes[1].set_title("Relative Humidity Distribution (%)")
    plt.tight_layout()
    fig.savefig(reports_dir / "temp_humidity_distributions.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.barplot(data=monthly, x="month", y="total_rainfall_mm", ax=ax, color="#0ea5e9")
    ax.set_title("Monthly Total Rainfall Across Stations (mm)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Total Rainfall (mm)")
    plt.tight_layout()
    fig.savefig(reports_dir / "monthly_rainfall.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
    ax.set_title("Meteorological Feature Correlation Matrix")
    plt.tight_layout()
    fig.savefig(reports_dir / "correlation_heatmap.png", dpi=140)
    plt.close(fig)

    if len(daily_temp) >= 60:
        fig = dec.plot()
        fig.set_size_inches(11, 7)
        plt.suptitle(f"Seasonal Decomposition of Daily Mean Temperature ({primary_code})", y=1.01)
        plt.tight_layout()
        fig.savefig(reports_dir / "seasonal_decomposition.png", dpi=140, bbox_inches="tight")
        plt.close(fig)

    report = {
        "rows_processed": int(len(df)),
        "rows_intermediate": int(len(inter)),
        "locations_count": int(df["location_code"].nunique()),
        "date_range": {"start": df["timestamp"].min().isoformat(), "end": df["timestamp"].max().isoformat()},
        "summary_stats": summary_stats,
        "distributions": {
            "temperature_c": _histogram(df["temperature_c"], 24),
            "humidity_pct": _histogram(df["humidity_pct"], 20),
            "pressure_hpa": _histogram(df["pressure_hpa"], 20),
            "rainfall_nonzero_mm": _histogram(df.loc[df["rainfall_mm"] > 0.1, "rainfall_mm"], 20),
        },
        "monthly_patterns": monthly_records,
        "seasonal_summary": seasonal_records,
        "location_comparison": location_records,
        "wind_rose": _wind_rose(df),
        "correlation_matrix": correlation_matrix,
        "rainfall_correlations": rain_corrs,
        "seasonal_decomposition": decomp_data,
        "missing_distribution": quality.get("missing_pct_by_column", {}),
        "outlier_distribution": quality.get("outlier_counts", {}),
        "extreme_event_counts": quality.get("extreme_event_counts", {}),
        "generated_charts": [
            "temp_humidity_distributions.png",
            "monthly_rainfall.png",
            "correlation_heatmap.png",
            "seasonal_decomposition.png",
        ],
    }
    (reports_dir / "eda_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
