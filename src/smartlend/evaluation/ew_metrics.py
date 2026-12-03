"""Capacity-based metrics for Module B: collections can contact a fixed share of accounts each month."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from smartlend.evaluation.metrics import evaluate_scores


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


def summarise_scores(df: pd.DataFrame, score, target: str, time_col: str,
                     shares=(0.02, 0.05, 0.10)) -> dict:
    """Ranking, capacity and within-group metrics for one score vector aligned with the rows of df."""
    y, s, dpd = df[target].to_numpy(), np.asarray(score, dtype=float), df["dpd"].to_numpy()
    ev = evaluate_scores(y, s)
    cur, late = dpd == 0, dpd > 0
    out = {"roc_auc": ev["roc_auc"], "pr_auc": ev["pr_auc"], "ks": ev["ks"], "brier": ev["brier"],
           "auc_current_only": float(roc_auc_score(y[cur], s[cur])),
           "auc_already_late": float(roc_auc_score(y[late], s[late]))}
    cap = monthly_capacity_table(df.assign(_s=s), "_s", target, time_col, shares)
    for _, r in cap.iterrows():
        tag = f"{int(round(r['capacity_share'] * 100))}pct"
        out[f"recall@{tag}"] = r["recall"]
        out[f"precision@{tag}"] = r["precision"]
    return out


def cluster_bootstrap(y_true, score_a, loan_ids, score_b=None, metric: str = "pr_auc",
                      n_boot: int = 200, seed: int = 42, alpha: float = 0.05) -> dict:
    """Bootstrap by LOAN (all snapshots of a sampled loan move together) via integer sample weights.

    Returns the estimate and percentile interval of metric(a), or of metric(a) - metric(b) if score_b is given.
    """
    y, a = np.asarray(y_true), np.asarray(score_a)
    b = None if score_b is None else np.asarray(score_b)
    fn = {"roc_auc": roc_auc_score, "pr_auc": average_precision_score}[metric]
    codes, uniques = pd.factorize(np.asarray(loan_ids))
    n_loans = len(uniques)

    def stat(w=None) -> float:
        value = fn(y, a, sample_weight=w)
        return float(value if b is None else value - fn(y, b, sample_weight=w))

    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, n_loans, n_loans), minlength=n_loans)
        reps.append(stat(counts[codes].astype(float)))
    return {"estimate": stat(), "ci_low": float(np.quantile(reps, alpha / 2)),
            "ci_high": float(np.quantile(reps, 1 - alpha / 2))}