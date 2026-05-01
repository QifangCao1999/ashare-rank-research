"""Evaluation metrics: group returns, Precision@TopK, per-year breakdown.

All metrics operate on per-trade_date cross-sections.
forward_return_1o_5c is used here ONLY for evaluation, NEVER as a model target.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)


def group_returns(
    predictions: pd.DataFrame,
    labels: pd.DataFrame,
    num_quantiles: int = 5,
    score_col: str = "score",
    return_col: str = "forward_return_1o_5c",
    date_col: str = "trade_date",
) -> dict[str, Any]:
    """Compute average return by predicted quantile group.

    For each trade_date:
      1. Rank stocks by predicted score.
      2. Assign to quantile groups (0=bottom, num_quantiles-1=top).
      3. Compute average forward return per group.

    Returns dict with per-group stats and top-bottom spread.
    """
    merged = predictions.merge(
        labels[[date_col, "ts_code", return_col]],
        on=[date_col, "ts_code"],
        how="inner",
    )

    # Assign predicted quantile within each trade_date
    merged["pred_quantile"] = merged.groupby(date_col)[score_col].transform(
        lambda x: pd.qcut(x.rank(method="first"), q=num_quantiles, labels=False, duplicates="drop")
    )

    # Daily group returns
    daily_group = (
        merged.groupby([date_col, "pred_quantile"])[return_col]
        .mean()
        .reset_index()
    )

    # Average across dates
    group_avg = daily_group.groupby("pred_quantile")[return_col].mean()

    result: dict[str, Any] = {
        "group_returns": {int(q): float(r) for q, r in group_avg.items()},
        "num_quantiles": num_quantiles,
    }

    top_q = num_quantiles - 1
    bottom_q = 0
    top_ret = group_avg.get(top_q, np.nan)
    bottom_ret = group_avg.get(bottom_q, np.nan)

    result["top_quantile_return"] = float(top_ret) if not pd.isna(top_ret) else np.nan
    result["bottom_quantile_return"] = float(bottom_ret) if not pd.isna(bottom_ret) else np.nan

    if not pd.isna(top_ret) and not pd.isna(bottom_ret):
        result["top_bottom_spread"] = float(top_ret - bottom_ret)
    else:
        result["top_bottom_spread"] = np.nan

    return result


def precision_at_top_k(
    predictions: pd.DataFrame,
    labels: pd.DataFrame,
    k: int | None = None,
    top_pct: float = 0.1,
    score_col: str = "score",
    label_col: str = "label_quantile",
    num_quantiles: int = 5,
    date_col: str = "trade_date",
) -> dict[str, Any]:
    """Compute Precision@TopK — fraction of predicted top-K that are truly in top quantile.

    For each trade_date:
      1. Select top-K by predicted score (K = k or top_pct * n_stocks).
      2. Check how many are in the highest actual label_quantile.
      3. Precision = count(correct) / K.
    """
    merged = predictions.merge(
        labels[[date_col, "ts_code", label_col]],
        on=[date_col, "ts_code"],
        how="inner",
    )

    top_quantile = num_quantiles - 1
    precisions = []

    for dt, grp in merged.groupby(date_col):
        valid = grp.dropna(subset=[score_col, label_col])
        n = len(valid)
        if n < 2:
            continue

        effective_k = k if k is not None else max(1, int(n * top_pct))
        effective_k = min(effective_k, n)

        # Top K by predicted score
        top_predicted = valid.nlargest(effective_k, score_col)
        # How many are truly in top quantile
        truly_top = (top_predicted[label_col] == top_quantile).sum()
        precisions.append(truly_top / effective_k)

    if not precisions:
        return {"precision_at_top": np.nan, "k": k, "top_pct": top_pct, "n_days": 0}

    return {
        "precision_at_top": float(np.mean(precisions)),
        "precision_std": float(np.std(precisions)),
        "k": k,
        "top_pct": top_pct,
        "n_days": len(precisions),
    }


def per_year_metrics(
    ic_df: pd.DataFrame,
    predictions: pd.DataFrame,
    labels: pd.DataFrame,
    num_quantiles: int = 5,
    score_col: str = "score",
    return_col: str = "forward_return_1o_5c",
    date_col: str = "trade_date",
) -> list[dict[str, Any]]:
    """Break down IC and group returns by year.

    Returns list of dicts, one per year.
    """
    merged = predictions.merge(
        labels[[date_col, "ts_code", return_col]],
        on=[date_col, "ts_code"],
        how="inner",
    )

    # Add year column
    ic_year = ic_df.copy()
    ic_year["year"] = ic_year[date_col].astype(str).str[:4]

    merged["year"] = merged[date_col].astype(str).str[:4]

    results = []
    for year in sorted(ic_year["year"].unique()):
        year_ic = ic_year[ic_year["year"] == year]["rank_ic"].dropna()

        year_data = merged[merged["year"] == year]
        # Compute group returns for this year
        year_data = year_data.copy()
        top_q = num_quantiles - 1

        # Simple top/bottom
        year_data["pred_quantile"] = year_data.groupby(date_col)[score_col].transform(
            lambda x: pd.qcut(x.rank(method="first"), q=min(num_quantiles, len(x)),
                              labels=False, duplicates="drop")
            if len(x) >= num_quantiles
            else pd.Series(0, index=x.index)
        )

        top_ret = year_data[year_data["pred_quantile"] == top_q][return_col].mean()
        bottom_ret = year_data[year_data["pred_quantile"] == 0][return_col].mean()

        entry = {
            "year": year,
            "ic_mean": float(year_ic.mean()) if len(year_ic) > 0 else np.nan,
            "ic_std": float(year_ic.std()) if len(year_ic) > 0 else np.nan,
            "n_days": int(len(year_ic)),
            "top_quantile_return": float(top_ret) if not pd.isna(top_ret) else np.nan,
            "bottom_quantile_return": float(bottom_ret) if not pd.isna(bottom_ret) else np.nan,
        }
        if not pd.isna(top_ret) and not pd.isna(bottom_ret):
            entry["top_bottom_spread"] = float(top_ret - bottom_ret)
        else:
            entry["top_bottom_spread"] = np.nan

        results.append(entry)

    return results
