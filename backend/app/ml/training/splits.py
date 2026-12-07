"""Chronological splitting, TimeSeriesSplit, and Walk-Forward validation utilities."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit


@dataclass
class ChronologicalSplit:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    train_end_ts: str
    val_end_ts: str


def chronological_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> ChronologicalSplit:
    """Split strictly by global timestamp cutoffs so future test observations are completely untouched."""
    ordered = df.sort_values("timestamp").reset_index(drop=True)
    ts_unique = np.sort(ordered["timestamp"].unique())
    n = len(ts_unique)
    if n < 20:
        raise ValueError(f"Need at least 20 distinct timestamps for chronological split, got {n}")
    t_idx = int(n * train_frac)
    v_idx = int(n * (train_frac + val_frac))
    train_cutoff = pd.Timestamp(ts_unique[t_idx], tz="UTC") if pd.Timestamp(ts_unique[t_idx]).tzinfo is None else pd.Timestamp(ts_unique[t_idx])
    val_cutoff = pd.Timestamp(ts_unique[v_idx], tz="UTC") if pd.Timestamp(ts_unique[v_idx]).tzinfo is None else pd.Timestamp(ts_unique[v_idx])

    ts = pd.to_datetime(ordered["timestamp"], utc=True)
    train_df = ordered[ts <= train_cutoff].reset_index(drop=True)
    val_df = ordered[(ts > train_cutoff) & (ts <= val_cutoff)].reset_index(drop=True)
    test_df = ordered[ts > val_cutoff].reset_index(drop=True)
    return ChronologicalSplit(
        train=train_df,
        val=val_df,
        test=test_df,
        train_end_ts=train_cutoff.isoformat(),
        val_end_ts=val_cutoff.isoformat(),
    )


def walk_forward_time_splits(
    df: pd.DataFrame,
    n_splits: int = 3,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Chronological walk-forward splits over unique timestamps for CV without temporal leakage."""
    ordered = df.sort_values("timestamp").reset_index(drop=True)
    ts_unique = np.sort(ordered["timestamp"].unique())
    tscv = TimeSeriesSplit(n_splits=n_splits)
    ts_series = ordered["timestamp"].to_numpy()
    for tr_ts_idx, va_ts_idx in tscv.split(ts_unique):
        tr_end = ts_unique[tr_ts_idx[-1]]
        va_start = ts_unique[va_ts_idx[0]]
        va_end = ts_unique[va_ts_idx[-1]]
        tr_mask = np.where(ts_series <= tr_end)[0]
        va_mask = np.where((ts_series >= va_start) & (ts_series <= va_end))[0]
        if len(tr_mask) > 0 and len(va_mask) > 0:
            yield tr_mask, va_mask
