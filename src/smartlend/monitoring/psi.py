"""Population Stability Index (PSI), with bins fitted on a REFERENCE sample and reused for every window.

PSI = sum_i (a_i - e_i) * ln(a_i / e_i), where e_i and a_i are the reference and current share in bin i.
Reading (industry convention, not a statistical test): < 0.10 stable, 0.10-0.25 moderate, > 0.25 large.
PSI has a small positive bias for small samples, roughly (bins - 1) * (1/n_ref + 1/n_cur).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-4            # floor for empty-bin shares (avoids log(0)); a documented simplification
MISSING = "__missing__"


def psi_from_counts(expected: pd.Series, actual: pd.Series) -> float:
    idx = expected.index.union(actual.index)
    e = expected.reindex(idx, fill_value=0).to_numpy(dtype=float)
    a = actual.reindex(idx, fill_value=0).to_numpy(dtype=float)
    if e.sum() == 0 or a.sum() == 0:
        return float("nan")
    e = np.clip(e / e.sum(), EPS, None)
    a = np.clip(a / a.sum(), EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


class PsiBinner:
    """Quantile bins for continuous features; category shares for text or low-cardinality features.
    Missing values form their own bin, so a jump in missingness shows up as drift."""

    def __init__(self, n_bins: int = 10, max_categories: int = 10):
        self.n_bins, self.max_categories = n_bins, max_categories

    def fit(self, ref: pd.Series) -> "PsiBinner":
        x = ref.dropna()
        numeric = pd.api.types.is_numeric_dtype(x)
        self.categorical_ = (not numeric) or x.nunique() <= self.max_categories
        if not self.categorical_:
            edges = np.unique(np.quantile(x.to_numpy(dtype=float), np.linspace(0, 1, self.n_bins + 1)))
            if len(edges) < 3:
                self.categorical_ = True
            else:
                edges[0], edges[-1] = -np.inf, np.inf
                self.edges_ = edges
        self.expected_ = self._labels(ref).value_counts()
        return self

    def _labels(self, s: pd.Series) -> pd.Series:
        if self.categorical_:
            return s.astype(object).where(s.notna(), MISSING).astype(str)
        codes = pd.cut(pd.to_numeric(s, errors="coerce"), self.edges_, labels=False, include_lowest=True)
        return pd.Series(codes, index=s.index).fillna(-1).astype(int).astype(str)

    def psi(self, cur: pd.Series) -> float:
        return psi_from_counts(self.expected_, self._labels(cur).value_counts())


def fit_binners(ref: pd.DataFrame, features: list[str], n_bins: int = 10,
                max_categories: int = 10) -> dict[str, PsiBinner]:
    return {f: PsiBinner(n_bins, max_categories).fit(ref[f]) for f in features}


def psi_table(binners: dict[str, PsiBinner], cur: pd.DataFrame) -> pd.Series:
    return pd.Series({f: b.psi(cur[f]) for f, b in binners.items()})


def psi_status(value: float, warn: float, alert: float) -> str:
    if value is None or np.isnan(value):
        return "n/a"
    return "red" if value > alert else ("amber" if value > warn else "green")