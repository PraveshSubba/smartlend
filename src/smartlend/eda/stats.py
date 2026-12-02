"""Statistical helpers for default-rate analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint, proportions_ztest


def wilson_ci(successes: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for a proportion (better than Wald for small n / rare events)."""
    lo, hi = proportion_confint(successes, n, alpha=alpha, method="wilson")
    return float(lo), float(hi)


def rate_table(df: pd.DataFrame, by: str, label: str = "defaulted_12m",
               order: list[str] | None = None) -> pd.DataFrame:
    """Default rate per group with Wilson 95% CI."""
    d = df[[by, label]].copy()
    if order is not None:
        d[by] = pd.Categorical(d[by], categories=order, ordered=True)
    g = d.groupby(by, observed=True)[label].agg(n="size", defaults="sum").reset_index()
    g["rate"] = g["defaults"] / g["n"]
    ci = [wilson_ci(int(k), int(n)) for k, n in zip(g["defaults"], g["n"])]
    g["ci_low"] = [c[0] for c in ci]
    g["ci_high"] = [c[1] for c in ci]
    return g


def chi2_independence(df: pd.DataFrame, by: str, label: str = "defaulted_12m") -> dict:
    """Chi-square test of independence + Cramer's V (effect size, 0..1)."""
    tab = pd.crosstab(df[by], df[label])
    chi2, p, dof, _ = stats.chi2_contingency(tab, correction=False)
    n = tab.to_numpy().sum()
    v = float(np.sqrt(chi2 / (n * (min(tab.shape) - 1))))
    return {"variable": by, "levels": tab.shape[0], "chi2": float(chi2), "dof": int(dof),
            "p_value": float(p), "cramers_v": v}


def branch_vs_rest(df: pd.DataFrame, by: str = "branch_id", label: str = "defaulted_12m") -> pd.DataFrame:
    """Two-proportion z-test of each group vs everyone else, with Benjamini-Hochberg FDR correction."""
    total_d, total_n = int(df[label].sum()), len(df)
    rows = []
    for key, g in df.groupby(by):
        d1, n1 = int(g[label].sum()), len(g)
        d2, n2 = total_d - d1, total_n - n1
        _, p = proportions_ztest([d1, d2], [n1, n2])
        rows.append({by: key, "n": n1, "rate": d1 / n1, "rest_rate": d2 / n2,
                     "diff_pp": 100 * (d1 / n1 - d2 / n2), "p_value": float(p)})
    out = pd.DataFrame(rows)
    out["p_adj_bh"] = multipletests(out["p_value"], method="fdr_bh")[1]
    out["significant_fdr_5pct"] = out["p_adj_bh"] < 0.05
    return out


def clt_demo(values: np.ndarray, sample_sizes=(5, 30, 100, 500), reps: int = 2000,
             seed: int = 42) -> pd.DataFrame:
    """Central Limit Theorem demo: sampling distribution of the mean of a skewed variable."""
    rng = np.random.default_rng(seed)
    sigma = float(np.std(values, ddof=0))
    rows = []
    for n in sample_sizes:
        means = rng.choice(values, size=(reps, n), replace=True).mean(axis=1)
        rows.append({"n": n, "std_of_means": float(means.std(ddof=1)),
                     "theoretical_se": sigma / np.sqrt(n), "skew_of_means": float(stats.skew(means))})
    return pd.DataFrame(rows)