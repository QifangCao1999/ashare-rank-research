"""Information Coefficient (IC) computation.

Daily RankIC = Spearman correlation of predicted score vs. forward_return_1o_5c
within each trade_date cross-section.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)


def daily_rank_ic(
    predictions: pd.DataFrame,
    labels: pd.DataFrame,
    score_col: str = "score",
    return_col: str = "forward_return_1o_5c",
    date_col: str = "trade_date",
) -> pd.DataFrame:
    """Compute daily RankIC (Spearman corr) between score and forward return.

    Returns DataFrame with (trade_date, rank_ic, p_value, n_samples).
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
        if n < 3:
            results.append({date_col: dt, "rank_ic": np.nan, "p_value": np.nan, "n_samples": n})
            continue

        corr, p_val = stats.spearmanr(valid[score_col], valid[return_col])
        results.append({date_col: dt, "rank_ic": corr, "p_value": p_val, "n_samples": n})

    return pd.DataFrame(results)


def ic_summary(ic_df: pd.DataFrame) -> dict[str, float]:
    """Compute IC summary statistics.

    Returns dict with ic_mean, ic_std, icir, ic_positive_ratio.
    """
    valid_ic = ic_df["rank_ic"].dropna()
    if len(valid_ic) == 0:
        return {
            "ic_mean": np.nan,
            "ic_std": np.nan,
            "icir": np.nan,
            "ic_positive_ratio": np.nan,
            "n_days": 0,
        }

    ic_mean = valid_ic.mean()
    ic_std = valid_ic.std()
    icir = ic_mean / ic_std if ic_std > 0 else np.nan
    ic_pos_ratio = (valid_ic > 0).mean()

    return {
        "ic_mean": float(ic_mean),
        "ic_std": float(ic_std),
        "icir": float(icir),
        "ic_positive_ratio": float(ic_pos_ratio),
        "n_days": int(len(valid_ic)),
    }
