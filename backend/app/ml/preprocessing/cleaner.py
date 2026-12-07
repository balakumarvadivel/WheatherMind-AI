"""Stage 2: Data cleaning, physical range validation, gap & anomaly auditing.

Never fabricates missing observations. Missing timestamps are preserved on the hourly grid
with NaN values and explicitly tracked in quality_report.json.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from ...core.config import settings
from ...core.locations import METEOROLOGICAL_THRESHOLDS, STATION_BY_CODE

log = logging.getLogger("weathermind.preprocessing.cleaner")

PHYSICAL_RANGES: Dict[str, Tuple[float, float]] = {
    "temperature_c": (-60.0, 58.0),
    "humidity_pct": (0.0, 100.0),
    "dew_point_c": (-70.0, 40.0),
    "apparent_temp_c": (-65.0, 65.0),
    "rainfall_mm": (0.0, 300.0),
    "pressure_hpa": (850.0, 1085.0),
    "pressure_msl_hpa": (870.0, 1085.0),
    "wind_speed_kmh": (0.0, 300.0),
    "wind_direction_deg": (0.0, 360.0),
    "wind_gusts_kmh": (0.0, 360.0),
    "cloud_cover_pct": (0.0, 100.0),
    "solar_radiation_wm2": (0.0, 1400.0),
    "soil_moisture_m3": (0.0, 1.0),
}

NUMERIC_COLS = list(PHYSICAL_RANGES.keys())


def _robust_zscore(s: pd.Series) -> pd.Series:
    med = s.median()
    mad = (s - med).abs().median()
    if pd.isna(mad) or mad < 1e-6:
        std = s.std()
        if pd.isna(std) or std < 1e-6:
            return pd.Series(0.0, index=s.index)
        return (s - s.mean()) / std
    return 0.6745 * (s - med) / mad


def clean_and_validate(
    raw_path: Path | None = None,
    intermediate_dir: Path | None = None,
    processed_dir: Path | None = None,
) -> Dict[str, Any]:
    raw_path = raw_path or (settings.raw_dir / "observations_raw.parquet")
    intermediate_dir = intermediate_dir or settings.intermediate_dir
    processed_dir = processed_dir or settings.processed_dir
    intermediate_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset not found at {raw_path}. Run Stage 1 ingestion first.")

    df = pd.read_parquet(raw_path)
    initial_rows = len(df)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # 1. Deduplicate by (location_code, timestamp), keeping latest collected_at
    df = df.sort_values(["location_code", "timestamp", "collected_at"])
    dup_mask = df.duplicated(subset=["location_code", "timestamp"], keep="last")
    duplicate_rows_removed = int(dup_mask.sum())
    df = df[~dup_mask].reset_index(drop=True)

    # 2. Align to contiguous hourly grid per location WITHOUT fabricating missing observations
    reindexed_frames = []
    missing_timestamp_gaps: Dict[str, int] = {}
    for loc_code, grp in df.groupby("location_code", sort=True):
        grp = grp.sort_values("timestamp")
        full_idx = pd.date_range(grp["timestamp"].min(), grp["timestamp"].max(), freq="1h", tz="UTC")
        missing_count = int(len(full_idx) - len(grp))
        missing_timestamp_gaps[str(loc_code)] = max(0, missing_count)

        g_re = grp.set_index("timestamp").reindex(full_idx)
        g_re.index.name = "timestamp"
        g_re = g_re.reset_index()
        g_re["location_code"] = loc_code
        # Static location metadata can safely carry forward for missing grid timestamps
        for static_col in ("location_name", "latitude", "longitude", "elevation_m", "source"):
            if static_col in grp.columns:
                val = grp[static_col].dropna().iloc[0] if not grp[static_col].dropna().empty else None
                g_re[static_col] = g_re[static_col].fillna(val)
        g_re["is_missing_timestamp"] = g_re["temperature_c"].isna() & g_re["rainfall_mm"].isna()
        reindexed_frames.append(g_re)

    df = pd.concat(reindexed_frames, ignore_index=True).sort_values(["location_code", "timestamp"]).reset_index(drop=True)

    # 3. Physical range validation (invalid readings become NaN, never fabricated)
    range_violations: Dict[str, int] = {}
    for col, (lo, hi) in PHYSICAL_RANGES.items():
        if col not in df.columns:
            continue
        bad = df[col].notna() & ((df[col] < lo) | (df[col] > hi))
        cnt = int(bad.sum())
        range_violations[col] = cnt
        if cnt:
            df.loc[bad, col] = np.nan

    # 4. Anomaly / spike audit (hourly jump or robust z-score per location)
    outlier_counts: Dict[str, int] = {}
    df["is_anomalous_obs"] = False
    for col in ("temperature_c", "humidity_pct", "rainfall_mm", "pressure_hpa", "wind_speed_kmh"):
        if col not in df.columns:
            continue
        z = df.groupby("location_code")[col].transform(_robust_zscore)
        if col == "rainfall_mm":
            # Rainfall is zero-inflated; flag only physically extreme spikes > 150 mm/h
            out = df[col].notna() & (df[col] > 150.0)
        else:
            out = df[col].notna() & (z.abs() > 4.5)
        outlier_counts[col] = int(out.sum())
        df["is_anomalous_obs"] = df["is_anomalous_obs"] | out

    # Hourly temperature spike check (> 15 C jump in 1h)
    temp_jump = df.groupby("location_code")["temperature_c"].diff().abs() > 15.0
    outlier_counts["temperature_1h_jump_gt_15c"] = int(temp_jump.sum())
    df["is_anomalous_obs"] = df["is_anomalous_obs"] | temp_jump.fillna(False)

    # 5. Missingness audit
    missing_by_col = {col: int(df[col].isna().sum()) for col in NUMERIC_COLS if col in df.columns}
    missing_pct_by_col = {col: round(float(df[col].isna().mean() * 100.0), 3) for col in NUMERIC_COLS if col in df.columns}

    inter_path = intermediate_dir / "observations_intermediate.parquet"
    df.to_parquet(inter_path, index=False)

    # 6. Build processed observation table with verified extreme-weather labels (aligned with IMD thresholds)
    proc = df.copy()
    # Rolling 24h observed rainfall up to current hour (only past/present, no leakage)
    proc["rainfall_24h_obs"] = proc.groupby("location_code")["rainfall_mm"].transform(
        lambda s: s.rolling(24, min_periods=1).sum()
    )
    proc["temp_24h_max_obs"] = proc.groupby("location_code")["temperature_c"].transform(
        lambda s: s.rolling(24, min_periods=1).max()
    )
    proc["temp_24h_min_obs"] = proc.groupby("location_code")["temperature_c"].transform(
        lambda s: s.rolling(24, min_periods=1).min()
    )

    def _heat_thresh(code: str) -> float:
        st = STATION_BY_CODE.get(str(code))
        return st.heatwave_threshold_c if st else 40.0

    heat_thresholds = proc["location_code"].map(_heat_thresh)
    proc["label_rain_event"] = (proc["rainfall_mm"] >= METEOROLOGICAL_THRESHOLDS["rain_event_mm_1h"]).astype("float")
    proc.loc[proc["rainfall_mm"].isna(), "label_rain_event"] = np.nan

    proc["label_heavy_rain"] = (
        (proc["rainfall_mm"] >= METEOROLOGICAL_THRESHOLDS["heavy_rain_mm_1h"])
        | (proc["rainfall_24h_obs"] >= METEOROLOGICAL_THRESHOLDS["heavy_rain_mm_24h"])
    ).astype(int)
    proc["label_extreme_rain"] = (
        (proc["rainfall_mm"] >= METEOROLOGICAL_THRESHOLDS["extreme_rain_mm_1h"])
        | (proc["rainfall_24h_obs"] >= METEOROLOGICAL_THRESHOLDS["extreme_rain_mm_24h"])
    ).astype(int)
    proc["label_heatwave"] = (proc["temperature_c"] >= heat_thresholds).astype(int)
    proc["label_strong_wind"] = (proc["wind_speed_kmh"] >= METEOROLOGICAL_THRESHOLDS["strong_wind_kmh"]).astype(int)

    # Location seasonal z-score for unusual temperature / wind
    proc["month"] = proc["timestamp"].dt.month
    t_grp = proc.groupby(["location_code", "month"])["temperature_c"]
    t_z = (proc["temperature_c"] - t_grp.transform("mean")) / t_grp.transform("std").replace(0, np.nan)
    proc["label_unusual_temp"] = (t_z.abs() >= METEOROLOGICAL_THRESHOLDS["unusual_temp_zscore"]).fillna(False).astype(int)

    w_grp = proc.groupby(["location_code", "month"])["wind_speed_kmh"]
    w_z = (proc["wind_speed_kmh"] - w_grp.transform("mean")) / w_grp.transform("std").replace(0, np.nan)
    proc["label_unusual_wind"] = (w_z >= METEOROLOGICAL_THRESHOLDS["unusual_wind_zscore"]).fillna(False).astype(int)

    # Drop rows missing core meteorological measurements when saving processed dataset
    core_req = ["temperature_c", "humidity_pct", "rainfall_mm", "pressure_hpa", "wind_speed_kmh"]
    proc_clean = proc.dropna(subset=core_req).reset_index(drop=True)
    proc_path = processed_dir / "observations_processed.parquet"
    proc_clean.to_parquet(proc_path, index=False)

    report = {
        "raw_path": str(raw_path),
        "intermediate_path": str(inter_path),
        "processed_path": str(proc_path),
        "initial_rows": initial_rows,
        "duplicate_rows_removed": duplicate_rows_removed,
        "intermediate_rows": int(len(df)),
        "processed_rows": int(len(proc_clean)),
        "rows_dropped_missing_core": int(len(df) - len(proc_clean)),
        "locations": int(df["location_code"].nunique()),
        "date_range": {
            "start": df["timestamp"].min().isoformat(),
            "end": df["timestamp"].max().isoformat(),
        },
        "missing_timestamp_gaps": missing_timestamp_gaps,
        "range_violations": range_violations,
        "outlier_counts": outlier_counts,
        "missing_by_column": missing_by_col,
        "missing_pct_by_column": missing_pct_by_col,
        "extreme_event_counts": {
            "rain_events": int(proc_clean["label_rain_event"].sum()),
            "heavy_rain_hours": int(proc_clean["label_heavy_rain"].sum()),
            "extreme_rain_hours": int(proc_clean["label_extreme_rain"].sum()),
            "heatwave_hours": int(proc_clean["label_heatwave"].sum()),
            "strong_wind_hours": int(proc_clean["label_strong_wind"].sum()),
            "unusual_temp_hours": int(proc_clean["label_unusual_temp"].sum()),
            "unusual_wind_hours": int(proc_clean["label_unusual_wind"].sum()),
        },
    }
    (intermediate_dir / "quality_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
