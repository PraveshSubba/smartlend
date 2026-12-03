"""Capacity-based metrics for Module B: collections can contact a fixed share of accounts each month."""
from __future__ import annotations

import numpy as np
import pandas as pd


def monthly_capacity_table(df: pd.DataFrame, score_col: str, label_col: str, date_col: str,
                           shares=(0.02, 0.05, 0.10)) -> pd.DataFrame:
    """Each month, flag the top `share` of eligible accounts by score; pool results across months."""
    d = df[[date_col, score_col, label_col]].copy()
    d["rank"] = d.groupby(date_col)[score_col].rank(method="first", ascending=False)
    d["n_month"] = d.groupby(date_col)[date_col].transform("size")
    total_pos, base_rate = float(d[label_col].sum()), float(d[label_col].mean())
    rows = []
    for s in shares:
        k = np.maximum(1, np.rint(s * d["n_month"]))
        flag = d["rank"] <= k
        tp, n_flag = float(d.loc[flag, label_col].sum()), int(flag.sum())
        rows.append({"capacity_share": s, "flagged": n_flag, "recall": tp / total_pos,
                     "precision": tp / n_flag, "lift": (tp / n_flag) / base_rate})
    return pd.DataFrame(rows)