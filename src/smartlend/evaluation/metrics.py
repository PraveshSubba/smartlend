"""Classification metrics for credit-risk scoring. Accuracy is deliberately not a headline metric."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

def ks_statistic(y_true, y_score) -> float:
    """Max gap between the score distributions of defaulters and non-defaulters."""
    y, s = np.asarray(y_true), np.asarray(y_score)
    return float(ks_2samp(s[y == 1], s[y == 0]).statistic)


def capture_at_top(y_true, y_score, frac: float) -> dict:
    """Review the top `frac` highest-scored loans: how many defaulters do we catch?"""
    y, s = np.asarray(y_true), np.asarray(y_score)
    k = max(1, int(round(frac * len(y))))
    order = np.argsort(-s, kind="mergesort")        # stable: ties keep input order
    top = y[order[:k]]
    return {"reviewed": k, "recall": float(top.sum() / y.sum()), "precision": float(top.mean()),
            "lift": float(top.mean() / y.mean())}


def evaluate_scores(y_true, y_score, review_fracs=(0.05, 0.10, 0.20)) -> dict:
    """Ranking metrics always; probability metrics (Brier, log-loss) only when scores lie in [0, 1]."""
    y, p = np.asarray(y_true), np.asarray(y_score)
    prevalence = float(y.mean())
    out = {
        "n": int(len(y)), "prevalence": prevalence,
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "ks": ks_statistic(y, p),
    }
    if p.min() >= 0.0 and p.max() <= 1.0:
        brier = float(brier_score_loss(y, p))
        out["brier"] = brier
        out["brier_skill"] = 1 - brier / (prevalence * (1 - prevalence))   # vs constant-prevalence forecast
        out["log_loss"] = float(log_loss(y, np.clip(p, 1e-9, 1 - 1e-9)))
    else:
        out["brier"] = out["brier_skill"] = out["log_loss"] = float("nan")   # scores are not probabilities
    out["gini"] = 2 * out["roc_auc"] - 1
    for f in review_fracs:
        c = capture_at_top(y, p, f)
        tag = f"{int(round(f * 100))}pct"
        out[f"recall_top_{tag}"] = c["recall"]
        out[f"precision_top_{tag}"] = c["precision"]
        out[f"lift_top_{tag}"] = c["lift"]
    return out

def threshold_report(y_true, y_score, threshold: float) -> dict:
    """Confusion-matrix metrics at one decision threshold."""
    y = np.asarray(y_true)
    pred = (np.asarray(y_score) >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    div = lambda a, b: float(a / b) if b else 0.0
    precision, recall = div(tp, tp + fp), div(tp, tp + fn)
    return {"threshold": float(threshold), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "accuracy": div(tp + tn, len(y)), "precision": precision, "recall": recall,
            "specificity": div(tn, tn + fp), "f1": div(2 * precision * recall, precision + recall)}


def decile_table(y_true, y_score, n_bins: int = 10) -> pd.DataFrame:
    """Decile 1 = highest predicted risk. Compare observed_rate with mean_predicted for calibration."""
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(y_score)})
    df["rank"] = df["p"].rank(method="first", ascending=False)
    df["decile"] = pd.qcut(df["rank"], n_bins, labels=range(1, n_bins + 1)).astype(int)
    t = df.groupby("decile").agg(n=("y", "size"), defaults=("y", "sum"),
                                 observed_rate=("y", "mean"), mean_predicted=("p", "mean")).reset_index()
    t["cum_recall"] = t["defaults"].cumsum() / t["defaults"].sum()
    return t

def paired_bootstrap_diff(y_true, p_a, p_b, metric: str = "roc_auc", n_boot: int = 500,
                          seed: int = 42, alpha: float = 0.05) -> dict:
    """Paired bootstrap of metric(A) - metric(B) on the same loans (95% interval by default)."""
    y, a, b = np.asarray(y_true), np.asarray(p_a), np.asarray(p_b)
    fn = {"roc_auc": roc_auc_score, "pr_auc": average_precision_score}[metric]
    rng = np.random.default_rng(seed)
    n, diffs = len(y), []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        diffs.append(fn(y[idx], a[idx]) - fn(y[idx], b[idx]))
    diffs = np.asarray(diffs)
    return {"diff": float(fn(y, a) - fn(y, b)),
            "ci_low": float(np.quantile(diffs, alpha / 2)),
            "ci_high": float(np.quantile(diffs, 1 - alpha / 2))}

def bootstrap_metric_ci(y_true, y_score, metric: str = "roc_auc", n_boot: int = 500,
                        seed: int = 42, alpha: float = 0.05) -> dict:
    """Bootstrap percentile interval for a single metric."""
    y, s = np.asarray(y_true), np.asarray(y_score)
    fn = {"roc_auc": roc_auc_score, "pr_auc": average_precision_score}[metric]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        vals.append(fn(y[idx], s[idx]))
    return {"estimate": float(fn(y, s)), "ci_low": float(np.quantile(vals, alpha / 2)),
            "ci_high": float(np.quantile(vals, 1 - alpha / 2))}