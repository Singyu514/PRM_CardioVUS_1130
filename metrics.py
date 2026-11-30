"""Evaluation metrics for the CardioVUS Challenge.

Official leaderboard score:
    S = 0.60 * nDCG@50 + 0.40 * Average Precision (AP)
with positive class = 1 (provisional P/LP).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, ndcg_score, roc_auc_score


def compute_ndcg_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int = 50) -> float:
    """Compute nDCG@k using scikit-learn's standard definition."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_score_arr = np.asarray(y_score, dtype=float)
    if y_true_arr.sum() == 0:
        return 0.0
    k_eff = min(k, len(y_true_arr))
    return float(ndcg_score(y_true_arr.reshape(1, -1), y_score_arr.reshape(1, -1), k=k_eff))


def compute_ap(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute Average Precision (area under precision-recall step curve)."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_score_arr = np.asarray(y_score, dtype=float)
    if y_true_arr.sum() == 0:
        return 0.0
    return float(average_precision_score(y_true_arr, y_score_arr))


def compute_competition_score(y_true: np.ndarray, y_score: np.ndarray, k: int = 50) -> dict[str, float]:
    """Compute official S = 0.60 * nDCG@50 + 0.40 * AP plus diagnostics."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_score_arr = np.asarray(y_score, dtype=float)

    ndcg50 = compute_ndcg_at_k(y_true_arr, y_score_arr, k=k)
    ap = compute_ap(y_true_arr, y_score_arr)
    score = 0.60 * ndcg50 + 0.40 * ap

    # Recall@k and Precision@k
    k_eff = min(k, len(y_true_arr))
    top_idx = np.argsort(-y_score_arr, kind="mergesort")[:k_eff]
    tp_at_k = int(y_true_arr[top_idx].sum())
    n_pos = int(y_true_arr.sum())
    recall_at_k = float(tp_at_k / n_pos) if n_pos > 0 else 0.0
    precision_at_k = float(tp_at_k / k_eff) if k_eff > 0 else 0.0

    roc_auc = (
        float(roc_auc_score(y_true_arr, y_score_arr))
        if len(np.unique(y_true_arr)) == 2
        else float("nan")
    )

    return {
        "score": float(score),
        "ndcg50": float(ndcg50),
        "ap": float(ap),
        "recall50": float(recall_at_k),
        "precision50": float(precision_at_k),
        "roc_auc": roc_auc,
    }


def bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_bootstrap: int = 2000,
    seed: int = 42,
    k: int = 50,
) -> dict[str, tuple[float, float]]:
    """Compute 95% percentile bootstrap CIs over resamples containing both classes."""
    rng = np.random.default_rng(seed)
    y_true_arr = np.asarray(y_true, dtype=int)
    y_score_arr = np.asarray(y_score, dtype=float)
    n = len(y_true_arr)

    scores, ndcgs, aps = [], [], []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt = y_true_arr[idx]
        if yt.sum() == 0 or yt.sum() == n:
            continue
        ys = y_score_arr[idx]
        m = compute_competition_score(yt, ys, k=k)
        scores.append(m["score"])
        ndcgs.append(m["ndcg50"])
        aps.append(m["ap"])

    def _ci(vals: list[float]) -> tuple[float, float]:
        if not vals:
            return (float("nan"), float("nan"))
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return (float(lo), float(hi))

    return {
        "score_ci95": _ci(scores),
        "ndcg50_ci95": _ci(ndcgs),
        "ap_ci95": _ci(aps),
    }


def per_gene_diagnostics(df: pd.DataFrame, y_score: np.ndarray) -> pd.DataFrame:
    """Summarize AP, ROC-AUC and positive rate by gene (only where defined)."""
    rows = []
    tmp = df[["gene", "label"]].copy()
    tmp["score"] = np.asarray(y_score, dtype=float)
    for gene, grp in tmp.groupby("gene"):
        n = len(grp)
        n_pos = int(grp["label"].sum())
        n_neg = n - n_pos
        ap = compute_ap(grp["label"].values, grp["score"].values) if n_pos > 0 else float("nan")
        roc = (
            float(roc_auc_score(grp["label"].values, grp["score"].values))
            if (n_pos > 0 and n_neg > 0)
            else float("nan")
        )
        rows.append(
            {
                "gene": gene,
                "n": n,
                "n_pos": n_pos,
                "pos_rate": n_pos / n,
                "mean_score": float(grp["score"].mean()),
                "ap": ap,
                "roc_auc": roc,
            }
        )
    return pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)
