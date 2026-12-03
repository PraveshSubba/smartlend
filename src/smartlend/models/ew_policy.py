"""Collections prioritisation: monthly rank-based tiers and recommended follow-up actions."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from smartlend.config import PROJECT_ROOT


def load_ew_policy(path: Path | None = None) -> dict:
    path = path or PROJECT_ROOT / "configs" / "ew_policy.yaml"
    policy = yaml.safe_load(path.read_text(encoding="utf-8"))
    shares = [t["top_share"] for t in policy["tiers"]]
    if any(not 0 < s < 1 for s in shares) or any(b <= a for a, b in zip(shares, shares[1:])):
        raise ValueError("tier top_share values must be in (0, 1) and strictly increasing")
    return policy


def assign_tiers(df: pd.DataFrame, score_col: str, date_col: str, tiers: list[dict]) -> np.ndarray:
    """Within each month, the top `top_share` of accounts by score gets the tier (narrowest tier wins)."""
    rank = df.groupby(date_col)[score_col].rank(method="first", ascending=False).to_numpy()
    n = df.groupby(date_col)[date_col].transform("size").to_numpy()
    out = np.full(len(df), "none", dtype=object)
    for t in reversed(tiers):                      # widest first, so narrower tiers overwrite it
        k = np.maximum(1, np.rint(t["top_share"] * n))
        out[rank <= k] = t["name"]
    return out


def actions_for(tiers, dpd, policy: dict) -> tuple[list[str], list[bool]]:
    """Recommended action per account, plus a flag for human review of a field visit."""
    amap = {t["name"]: t["action"] for t in policy["tiers"]}
    fv = policy["field_visit_review"]
    actions = [amap.get(t, policy["default_action"]) for t in tiers]
    review = [bool(t == fv["min_tier"] and d >= fv["min_dpd"]) for t, d in zip(tiers, dpd)]
    return actions, review

def assign_tiers_by_cutoffs(scores, tiers: list[dict], cutoffs: dict[str, float]) -> np.ndarray:
    """Tier from fixed score cutoffs (single-account scoring). Narrowest tier overwrites wider ones."""
    s = np.asarray(scores, dtype=float)
    out = np.full(len(s), "none", dtype=object)
    for t in reversed(tiers):
        out[s >= cutoffs[t["name"]]] = t["name"]
    return out