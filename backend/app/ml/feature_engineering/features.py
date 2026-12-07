"""Stage 3: Leak-free feature engineering for multi-task weather forecasting.

CRITICAL INVARIANT:
Every column in FEATURE_COLUMNS uses ONLY observations available at or before timestamp `t`.
Future-shifted values appear strictly as `target_*` columns and are never included in features.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from ...core.locations import METEOROLOGICAL_THRESHOLDS, STATION_BY_CODE

FEATURE_COLUMNS: List[str] = [
    # Current observed meteorological state at t
    "temperature_c",
    "humidity_pct",
    "dew_point_c",
    "rainfall_mm",
    "pressure_hpa",
    "wind_speed_kmh",
    "wind_dir_sin",
    "wind_dir_cos",
    "cloud_cover_pct",
    "solar_radiation_wm2",
    "dew_point_spread_c",
    # Lags (strictly t - k, k >= 1)
    "temp_lag_1h",
    "temp_lag_3h",
    "temp_lag_6h",
    "temp_lag_24h",
    "humidity_lag_1h",
    "humidity_lag_24h",
    "pressure_lag_1h",
    "pressure_lag_3h",
    "pressure_lag_24h",
    "wind_lag_1h",
    "wind_lag_24h",
    "rain_prev_1h",
    # Rolling statistics (strictly backward-looking up to t)
    "temp_roll_mean_6h",
    "temp_roll_mean_24h",
    "temp_roll_std_24h",
    "temp_prev_week_mean",
    "humidity_roll_mean_24h",
    "humidity_roll_std_24h",
    "humidity_prev_week_mean",
    "pressure_roll_mean_24h",
    "pressure_roll_std_24h",
    "pressure_prev_week_mean",
    "wind_roll_mean_24h",
    "wind_roll_std_24h",
    "rain_roll_mean_24h",
    "rain_cum_3h",
    "rain_cum_6h",
    "rain_cum_24h",
    "rain_prev_24h_sum",
    "rain_prev_week_sum",
    # Temporal changes (gradients up to t)
    "temp_diff_1h",
    "temp_diff_3h",
    "temp_diff_24h",
    "humidity_diff_1h",
    "humidity_diff_3h",
    "humidity_diff_24h",
    "pressure_diff_1h",
    "pressure_diff_3h",
    "pressure_diff_24h",
    # Calendar & cyclic encodings
    "month",
    "day",
    "hour",
    "day_of_week",
    "season_idx",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
    "dow_sin",
    "dow_cos",
    # Spatial metadata
    "latitude",
    "longitude",
    "elevation_m",
]

FEATURE_GROUPS: Dict[str, str] = {
    **{c: "Current State" for c in FEATURE_COLUMNS[:11]},
    **{c: "Lags & History" for c in FEATURE_COLUMNS[11:23]},
    **{c: "Rolling & Weekly" for c in FEATURE_COLUMNS[23:41]},
    **{c: "Tendency & Gradients" for c in FEATURE_COLUMNS[41:50]},
    **{c: "Calendar & Cyclic" for c in FEATURE_COLUMNS[50:61]},
    **{c: "Location & Terrain" for c in FEATURE_COLUMNS[61:]},
}


def _season_index(month: pd.Series) -> pd.Series:
    # 0=Winter(DJF), 1=Summer(MAM), 2=SW Monsoon(JJAS), 3=NE Monsoon(OND)
    return month.map(lambda m: 0 if m in (12, 1, 2) else (1 if m in (3, 4, 5) else (2 if m in (6, 7, 8, 9) else 3)))


def engineer_features_only(df: pd.DataFrame) -> pd.DataFrame:
    """Compute leak-free features for a dataframe sorted by (location_code, timestamp)."""
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    if "location_code" not in out.columns:
        out["location_code"] = "CUSTOM"
    out = out.sort_values(["location_code", "timestamp"]).reset_index(drop=True)

    # Fill optional atmospheric columns gracefully with physical defaults only if column absent
    if "dew_point_c" not in out.columns:
        out["dew_point_c"] = out["temperature_c"] - ((100.0 - out["humidity_pct"].fillna(60.0)) / 5.0)
    else:
        missing_dp = out["dew_point_c"].isna()
        if missing_dp.any():
            out.loc[missing_dp, "dew_point_c"] = out.loc[missing_dp, "temperature_c"] - ((100.0 - out.loc[missing_dp, "humidity_pct"].fillna(60.0)) / 5.0)

    if "cloud_cover_pct" not in out.columns:
        out["cloud_cover_pct"] = 50.0
    else:
        out["cloud_cover_pct"] = out["cloud_cover_pct"].fillna(50.0)

    if "solar_radiation_wm2" not in out.columns:
        out["solar_radiation_wm2"] = 200.0
    else:
        out["solar_radiation_wm2"] = out["solar_radiation_wm2"].fillna(0.0)

    if "wind_direction_deg" not in out.columns:
        out["wind_direction_deg"] = 180.0
    wd_rad = np.deg2rad(out["wind_direction_deg"].fillna(180.0))
    out["wind_dir_sin"] = np.sin(wd_rad)
    out["wind_dir_cos"] = np.cos(wd_rad)
    out["dew_point_spread_c"] = out["temperature_c"] - out["dew_point_c"]

    g = out.groupby("location_code", sort=False)

    # Lags
    out["temp_lag_1h"] = g["temperature_c"].shift(1)
    out["temp_lag_3h"] = g["temperature_c"].shift(3)
    out["temp_lag_6h"] = g["temperature_c"].shift(6)
    out["temp_lag_24h"] = g["temperature_c"].shift(24)

    out["humidity_lag_1h"] = g["humidity_pct"].shift(1)
    out["humidity_lag_24h"] = g["humidity_pct"].shift(24)

    out["pressure_lag_1h"] = g["pressure_hpa"].shift(1)
    out["pressure_lag_3h"] = g["pressure_hpa"].shift(3)
    out["pressure_lag_24h"] = g["pressure_hpa"].shift(24)

    out["wind_lag_1h"] = g["wind_speed_kmh"].shift(1)
    out["wind_lag_24h"] = g["wind_speed_kmh"].shift(24)

    out["rain_prev_1h"] = g["rainfall_mm"].shift(1)

    # Backward rolling means & stds
    out["temp_roll_mean_6h"] = g["temperature_c"].transform(lambda s: s.rolling(6, min_periods=1).mean())
    out["temp_roll_mean_24h"] = g["temperature_c"].transform(lambda s: s.rolling(24, min_periods=1).mean())
    out["temp_roll_std_24h"] = g["temperature_c"].transform(lambda s: s.rolling(24, min_periods=2).std()).fillna(0.0)
    out["temp_prev_week_mean"] = g["temperature_c"].transform(lambda s: s.rolling(168, min_periods=1).mean())

    out["humidity_roll_mean_24h"] = g["humidity_pct"].transform(lambda s: s.rolling(24, min_periods=1).mean())
    out["humidity_roll_std_24h"] = g["humidity_pct"].transform(lambda s: s.rolling(24, min_periods=2).std()).fillna(0.0)
    out["humidity_prev_week_mean"] = g["humidity_pct"].transform(lambda s: s.rolling(168, min_periods=1).mean())

    out["pressure_roll_mean_24h"] = g["pressure_hpa"].transform(lambda s: s.rolling(24, min_periods=1).mean())
    out["pressure_roll_std_24h"] = g["pressure_hpa"].transform(lambda s: s.rolling(24, min_periods=2).std()).fillna(0.0)
    out["pressure_prev_week_mean"] = g["pressure_hpa"].transform(lambda s: s.rolling(168, min_periods=1).mean())

    out["wind_roll_mean_24h"] = g["wind_speed_kmh"].transform(lambda s: s.rolling(24, min_periods=1).mean())
    out["wind_roll_std_24h"] = g["wind_speed_kmh"].transform(lambda s: s.rolling(24, min_periods=2).std()).fillna(0.0)

    out["rain_roll_mean_24h"] = g["rainfall_mm"].transform(lambda s: s.rolling(24, min_periods=1).mean())
    out["rain_cum_3h"] = g["rainfall_mm"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    out["rain_cum_6h"] = g["rainfall_mm"].transform(lambda s: s.rolling(6, min_periods=1).sum())
    out["rain_cum_24h"] = g["rainfall_mm"].transform(lambda s: s.rolling(24, min_periods=1).sum())
    out["rain_prev_24h_sum"] = g["rain_cum_24h"].shift(24).fillna(out["rain_cum_24h"])
    out["rain_prev_week_sum"] = g["rainfall_mm"].transform(lambda s: s.rolling(168, min_periods=1).sum())

    # Gradients (current minus past)
    out["temp_diff_1h"] = out["temperature_c"] - out["temp_lag_1h"]
    out["temp_diff_3h"] = out["temperature_c"] - out["temp_lag_3h"]
    out["temp_diff_24h"] = out["temperature_c"] - out["temp_lag_24h"]

    out["humidity_diff_1h"] = out["humidity_pct"] - out["humidity_lag_1h"]
    out["humidity_diff_3h"] = out["humidity_pct"] - g["humidity_pct"].shift(3)
    out["humidity_diff_24h"] = out["humidity_pct"] - out["humidity_lag_24h"]

    out["pressure_diff_1h"] = out["pressure_hpa"] - out["pressure_lag_1h"]
    out["pressure_diff_3h"] = out["pressure_hpa"] - out["pressure_lag_3h"]
    out["pressure_diff_24h"] = out["pressure_hpa"] - out["pressure_lag_24h"]

    # Calendar & cyclic time features
    out["month"] = out["timestamp"].dt.month
    out["day"] = out["timestamp"].dt.day
    out["hour"] = out["timestamp"].dt.hour
    out["day_of_week"] = out["timestamp"].dt.dayofweek
    out["season_idx"] = _season_index(out["month"])

    out["hour_sin"] = np.sin(2.0 * np.pi * out["hour"] / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * out["hour"] / 24.0)
    out["month_sin"] = np.sin(2.0 * np.pi * (out["month"] - 1) / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * (out["month"] - 1) / 12.0)
    out["dow_sin"] = np.sin(2.0 * np.pi * out["day_of_week"] / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * out["day_of_week"] / 7.0)

    return out


def build_feature_matrix(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Build supervised feature + future-target dataset for training and evaluation.

    Drops the first 24h warmup window per station where lags are NaN, and rows missing targets.
    """
    out = engineer_features_only(df)
    g = out.groupby("location_code", sort=False)

    # Next-hour (+1h) targets
    out["target_temp_1h"] = g["temperature_c"].shift(-1)
    out["target_temp_3h"] = g["temperature_c"].shift(-3)
    out["target_temp_6h"] = g["temperature_c"].shift(-6)
    out["target_temp_24h"] = g["temperature_c"].shift(-24)

    # Next 24h Tmax / Tmin targets: rolling forward over (t+1 .. t+24)
    out["target_tmax_24h"] = g["temperature_c"].transform(
        lambda s: s.shift(-1).iloc[::-1].rolling(24, min_periods=24).max().iloc[::-1]
    )
    out["target_tmin_24h"] = g["temperature_c"].transform(
        lambda s: s.shift(-1).iloc[::-1].rolling(24, min_periods=24).min().iloc[::-1]
    )

    out["target_rainfall_1h"] = g["rainfall_mm"].shift(-1)
    out["target_rain_event_1h"] = (out["target_rainfall_1h"] >= METEOROLOGICAL_THRESHOLDS["rain_event_mm_1h"]).astype(float)
    out.loc[out["target_rainfall_1h"].isna(), "target_rain_event_1h"] = np.nan

    out["target_humidity_1h"] = g["humidity_pct"].shift(-1)
    out["target_wind_speed_1h"] = g["wind_speed_kmh"].shift(-1)
    next_wd = np.deg2rad(g["wind_direction_deg"].shift(-1))
    out["target_wind_dir_sin_1h"] = np.sin(next_wd)
    out["target_wind_dir_cos_1h"] = np.cos(next_wd)
    out["target_pressure_1h"] = g["pressure_hpa"].shift(-1)

    # Next-24h extreme weather targets
    fut_rain_24h = g["rainfall_mm"].transform(
        lambda s: s.shift(-1).iloc[::-1].rolling(24, min_periods=24).sum().iloc[::-1]
    )
    fut_rain_max_1h = g["rainfall_mm"].transform(
        lambda s: s.shift(-1).iloc[::-1].rolling(24, min_periods=24).max().iloc[::-1]
    )
    out["target_heavy_rain_24h"] = (
        (fut_rain_24h >= METEOROLOGICAL_THRESHOLDS["heavy_rain_mm_24h"])
        | (fut_rain_max_1h >= METEOROLOGICAL_THRESHOLDS["heavy_rain_mm_1h"])
    ).astype(int)
    out["target_extreme_rain_24h"] = (
        (fut_rain_24h >= METEOROLOGICAL_THRESHOLDS["extreme_rain_mm_24h"])
        | (fut_rain_max_1h >= METEOROLOGICAL_THRESHOLDS["extreme_rain_mm_1h"])
    ).astype(int)

    heat_thresh = out["location_code"].map(lambda c: STATION_BY_CODE[c].heatwave_threshold_c if c in STATION_BY_CODE else 40.0)
    out["target_heatwave_24h"] = (out["target_tmax_24h"] >= heat_thresh).astype(int)
    out["target_unusual_temp_1h"] = g["label_unusual_temp"].shift(-1) if "label_unusual_temp" in out.columns else 0
    out["target_unusual_wind_1h"] = g["label_unusual_wind"].shift(-1) if "label_unusual_wind" in out.columns else 0

    req_cols = FEATURE_COLUMNS + [
        "target_temp_1h",
        "target_tmax_24h",
        "target_tmin_24h",
        "target_rainfall_1h",
        "target_rain_event_1h",
        "target_humidity_1h",
        "target_wind_speed_1h",
        "target_pressure_1h",
    ]
    clean_df = out.dropna(subset=req_cols).reset_index(drop=True)
    return clean_df, list(FEATURE_COLUMNS)


def build_inference_row_from_history(history_df: pd.DataFrame) -> pd.DataFrame:
    """Given recent hourly history ending at the latest observation t, return the single-row feature vector."""
    fe = engineer_features_only(history_df)
    last = fe.iloc[[-1]].copy()
    # Fill any short-history lag NaNs gracefully from nearest available window (without altering training behavior)
    for col in FEATURE_COLUMNS:
        if last[col].isna().any():
            if col.startswith("temp_"):
                last[col] = last[col].fillna(last["temperature_c"])
            elif col.startswith("humidity_"):
                last[col] = last[col].fillna(last["humidity_pct"])
            elif col.startswith("pressure_"):
                last[col] = last[col].fillna(last["pressure_hpa"])
            elif col.startswith("wind_"):
                last[col] = last[col].fillna(last["wind_speed_kmh"])
            elif col.startswith("rain_"):
                last[col] = last[col].fillna(last["rainfall_mm"])
            else:
                last[col] = last[col].fillna(0.0)
    return last[FEATURE_COLUMNS]
