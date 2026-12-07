"""Tests for Stage 2 data cleaning, physical range validation, and gap preservation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.ml.preprocessing.cleaner import clean_and_validate


def test_cleaner_removes_duplicates_flags_ranges_and_preserves_missing_gaps(tmp_path, sample_weather_df):
    raw_dir = tmp_path / "raw"
    inter_dir = tmp_path / "intermediate"
    proc_dir = tmp_path / "processed"
    raw_dir.mkdir(parents=True)

    df = sample_weather_df.copy()
    # Inject duplicate row
    df = pd.concat([df, df.iloc[[10]]], ignore_index=True)
    # Inject physical range violation (temperature = 999 C, rainfall = -5 mm)
    df.loc[5, "temperature_c"] = 999.0
    df.loc[6, "rainfall_mm"] = -5.0
    # Drop one timestamp for TN-CHN to create a gap
    chn_idx = df[df["location_code"] == "TN-CHN"].index[20]
    df = df.drop(index=chn_idx).reset_index(drop=True)

    raw_path = raw_dir / "observations_raw.parquet"
    df.to_parquet(raw_path, index=False)

    report = clean_and_validate(raw_path=raw_path, intermediate_dir=inter_dir, processed_dir=proc_dir)
    assert report["duplicate_rows_removed"] == 1
    assert report["range_violations"]["temperature_c"] == 1
    assert report["range_violations"]["rainfall_mm"] == 1
    assert report["missing_timestamp_gaps"]["TN-CHN"] == 1

    inter_df = pd.read_parquet(inter_dir / "observations_intermediate.parquet")
    # Verify missing timestamp was preserved as NaN, NOT fabricated!
    missing_rows = inter_df[inter_df["is_missing_timestamp"] == True]  # noqa: E712
    assert len(missing_rows) == 1
    assert pd.isna(missing_rows["temperature_c"].iloc[0])

    # Verify processed dataset dropped rows with missing core measurements
    proc_df = pd.read_parquet(proc_dir / "observations_processed.parquet")
    assert proc_df["temperature_c"].notna().all()
    assert proc_df["rainfall_mm"].notna().all()
