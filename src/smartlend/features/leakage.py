"""Automated leakage checks, run every time datasets are built."""
from __future__ import annotations

import pandas as pd


def audit_split(train: pd.DataFrame, valid: pd.DataFrame, test: pd.DataFrame, *, id_col: str,
                time_col: str, features: list[str], forbidden: list[str]) -> list[str]:
    """Return a list of problems (empty list = pass)."""
    problems: list[str] = []
    parts = {"train": train, "valid": valid, "test": test}
    names = list(parts)
    for i, a in enumerate(names):
        if parts[a].empty:
            problems.append(f"{a} split is empty")
        for b in names[i + 1:]:
            if set(parts[a][id_col]) & set(parts[b][id_col]):
                problems.append(f"loan ids overlap between {a} and {b}")
    if not (train.empty or valid.empty) and train[time_col].max() >= valid[time_col].min():
        problems.append("train period overlaps validation period")
    if not (valid.empty or test.empty) and valid[time_col].max() >= test[time_col].min():
        problems.append("validation period overlaps test period")
    bad = sorted(set(features) & set(forbidden))
    if bad:
        problems.append(f"forbidden columns used as features: {bad}")
    if len(features) != len(set(features)):
        problems.append("duplicate feature names")
    return problems