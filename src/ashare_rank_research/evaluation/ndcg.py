"""NDCG@K computation for cross-sectional ranking evaluation.

For each trade_date, computes NDCG comparing predicted ranking to the ideal
ranking (by forward_return_1o_5c).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)


def _dcg_at_k(relevance: np.ndarray, k: int) -> float:
    """Compute DCG@K."""
    relevance = relevance[:k]
    if len(relevance) == 0:
        return 0.0
    positions = np.arange(1, len(relevance) + 1)
    return float(np.sum(relevance / np.log2(positions + 1)))


def _ndcg_at_k(relevance: np.ndarray, k: int) -> float:
    """Compute NDCG@K."""
    dcg = _dcg_at_k(relevance, k)
    ideal = _dcg_at_k(np.sort(relevance)[::-1], k)
    if ideal == 0:
        return 0.0
    return dcg / ideal


def daily_ndcg(
    predictions: pd.DataFrame,
    labels: pd.DataFrame,
    k: int = 10,
    score_col: str = "score",
    return_col: str = "forward_return_1o_5c",
    date_col: str = "trade_date",
) -> pd.DataFrame:
    """Compute daily NDCG@K.

    Relevance is defined as the quantile rank of forward_return within the day
    (higher = better).

    Returns DataFrame with (trade_date, ndcg_at_k, k, n_samples).
    """
    merged = predictions.merge(
        labels[[date_col, "ts_code", return_col]],
        on=[date_col, "ts_code"],
        how="inner",
    )

    results = []
    for dt, grp in merged.groupby(date_col):
        valid = grp[[score_col, return_col]].dropna()
        n = len(valid)
        if n < 2:
            results.append({date_col: dt, "ndcg_at_k": np.nan, "k": k, "n_samples": n})
            continue

        # Sort by predicted score descending
        sorted_by_pred = valid.sort_values(score_col, ascending=False)

        # Use return rank as relevance (higher return → higher relevance)
        # Map returns to 0..num_quantiles-1 range
        relevance = sorted_by_pred[return_col].rank(pct=True).values
        effective_k = min(k, n)

        ndcg = _ndcg_at_k(relevance, effective_k)
        results.append({date_col: dt, "ndcg_at_k": ndcg, "k": k, "n_samples": n})

    return pd.DataFrame(results)


def ndcg_summary(ndcg_df: pd.DataFrame) -> dict[str, float]:
    """Summarize daily NDCG values."""
    valid = ndcg_df["ndcg_at_k"].dropna()
    if len(valid) == 0:
        return {"ndcg_mean": np.nan, "ndcg_std": np.nan, "n_days": 0}
    return {
        "ndcg_mean": float(valid.mean()),
        "ndcg_std": float(valid.std()),
        "n_days": int(len(valid)),
    }
