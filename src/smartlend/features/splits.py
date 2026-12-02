"""Time-based splitting for temporal lending data."""
from __future__ import annotations

import pandas as pd


def time_split(df: pd.DataFrame, time_col: str, train_end: str, valid_end: str,
               purge_months: int = 0) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """train: t <= train_end | valid: (train_end + purge, valid_end] | test: > valid_end + purge."""
    t = pd.to_datetime(df[time_col])
    train_end_ts, valid_end_ts = pd.Timestamp(train_end), pd.Timestamp(valid_end)
    if not train_end_ts < valid_end_ts:
        raise ValueError("train_end must be before valid_end")
    purge = pd.DateOffset(months=purge_months)
    train = df[t <= train_end_ts]
    valid = df[(t > train_end_ts + purge) & (t <= valid_end_ts)]
    test = df[t > valid_end_ts + purge]
    return train, valid, test