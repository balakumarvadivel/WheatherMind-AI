"""Tests for Stage 3 leak-free feature engineering."""
from __future__ import annotations

import numpy as np

from app.ml.feature_engineering.features import FEATURE_COLUMNS, build_feature_matrix, engineer_features_only


def test_no_target_columns_in_feature_list():
    assert all(not c.startswith("target_") for c in FEATURE_COLUMNS)
    assert len(FEATURE_COLUMNS) == len(set(FEATURE_COLUMNS))


def test_strict_no_future_data_leakage(sample_weather_df):
    """Perturbing observations strictly AFTER timestamp t must NEVER alter features at <= t."""
    df_base = sample_weather_df[sample_weather_df["location_code"] == "TN-CHN"].copy().reset_index(drop=True)
    df_pert = df_base.copy()

    cutoff = 150
    df_pert.loc[cutoff + 1 :, "temperature_c"] += 18.0
    df_pert.loc[cutoff + 1 :, "rainfall_mm"] += 50.0
    df_pert.loc[cutoff + 1 :, "pressure_hpa"] -= 25.0

    fe_base = engineer_features_only(df_base)
    fe_pert = engineer_features_only(df_pert)

    np.testing.assert_allclose(
        fe_base.loc[:cutoff, FEATURE_COLUMNS].to_numpy(dtype=float),
        fe_pert.loc[:cutoff, FEATURE_COLUMNS].to_numpy(dtype=float),
        equal_nan=True,
    )


def test_build_feature_matrix_produces_valid_targets(sample_weather_df):
    fe_df, cols = build_feature_matrix(sample_weather_df)
    assert cols == FEATURE_COLUMNS
    assert not fe_df.empty
    assert (fe_df["target_tmax_24h"] >= fe_df["target_tmin_24h"]).all()
