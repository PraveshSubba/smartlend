"""Module B data access."""
from __future__ import annotations

import pandas as pd

from smartlend.config import PROJECT_ROOT

PROCESSED = PROJECT_ROOT / "data" / "processed"


def load_ew_split(name: str) -> pd.DataFrame:
    """name in {'train', 'valid', 'test'}."""
    return pd.read_parquet(PROCESSED / f"ew_{name}.parquet")