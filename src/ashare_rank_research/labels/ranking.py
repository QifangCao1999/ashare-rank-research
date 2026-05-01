"""Ranking label generation.

Converts raw forward returns into cross-sectional ranking labels:
  - label_rank_pct   : percentile rank within trade_date (0–1, higher = better)
  - label_quantile   : integer bucket 0 .. num_quantiles-1 (higher = better)
  - group_id         : trade_date (for LGBMRanker grouping)
  - group_size       : number of valid samples on that trade_date
  - forward_return_1o_5c : preserved for evaluation (NOT for MSE/MAE training)

P0: label_quantile MUST be non-negative integer, higher = better future return.
P0: Bucketing MUST be per trade_date cross-section.
"""

from __future__ import annotations

import pandas as pd

from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)


def build_ranking_labels(
    forward_returns: pd.DataFrame,
    num_quantiles: int = 5,
    min_samples_per_day: int = 5,
) -> pd.DataFrame:
    """Build cross-sectional ranking labels from forward returns.

    Parameters
    ----------
    forward_returns : DataFrame
        Must contain: ts_code, trade_date, forward_return_1o_5c.
    num_quantiles : int
        Number of quantile buckets (default 5).
    min_samples_per_day : int
        Skip days with fewer valid samples.

    Returns
    -------
    DataFrame with columns:
        ts_code, trade_date, forward_return_1o_5c,
        label_rank_pct, label_quantile, group_id, group_size
    """
    if "forward_return_1o_5c" not in forward_returns.columns:
        raise ValueError("forward_returns must contain 'forward_return_1o_5c'")

    df = forward_returns[["ts_code", "trade_date", "forward_return_1o_5c"]].copy()

    # Drop rows with missing forward return
    valid = df.dropna(subset=["forward_return_1o_5c"]).copy()

    results = []
    skipped_days = 0

    for td, group in valid.groupby("trade_date"):
        n = len(group)
        if n < min_samples_per_day:
            skipped_days += 1
            logger.debug(f"Skipping {td}: only {n} valid samples (min={min_samples_per_day})")
            continue

        g = group.copy()

        # Percentile rank (0–1, higher = better)
        g["label_rank_pct"] = g["forward_return_1o_5c"].rank(pct=True, method="average")

        # Quantile bucket: 0 = worst, num_quantiles-1 = best
        effective_q = min(num_quantiles, n)
        g["label_quantile"] = pd.qcut(
            g["forward_return_1o_5c"],
            q=effective_q,
            labels=False,
            duplicates="drop",
        )
        # Ensure integer type
        g["label_quantile"] = g["label_quantile"].astype(int)

        g["group_id"] = td
        g["group_size"] = n

        results.append(g)

    if skipped_days > 0:
        logger.warning(f"Skipped {skipped_days} trade dates due to insufficient samples.")

    if not results:
        logger.warning("No valid ranking labels generated!")
        return pd.DataFrame(
            columns=[
                "ts_code", "trade_date", "forward_return_1o_5c",
                "label_rank_pct", "label_quantile", "group_id", "group_size",
            ]
        )

    result_df = pd.concat(results, ignore_index=True)
    n_dates = result_df["trade_date"].nunique()
    logger.info(
        f"Ranking labels: {len(result_df)} samples across {n_dates} trade dates, "
        f"num_quantiles={num_quantiles}, skipped_days={skipped_days}"
    )
    return result_df
