"""Cross-sectional feature transforms.

These transforms operate WITHIN a single trade_date's stock pool.
They do NOT look across future dates.

Allowed: per-date rank, z-score, percentile within the pool on T.
Forbidden: using any data from T+1 or later.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)


def cross_sectional_rank(
    df: pd.DataFrame,
    feature_cols: list[str],
    date_col: str = "trade_date",
    suffix: str = "_csrank",
) -> pd.DataFrame:
    """Compute cross-sectional rank percentile within each trade_date.

    For each date, rank each feature within that day's pool (0 to 1).
    """
    result = df.copy()
    for col in feature_cols:
        rank_col = f"{col}{suffix}"
        result[rank_col] = result.groupby(date_col)[col].rank(pct=True, method="average")
    return result


def cross_sectional_zscore(
    df: pd.DataFrame,
    feature_cols: list[str],
    date_col: str = "trade_date",
    suffix: str = "_csz",
) -> pd.DataFrame:
    """Compute cross-sectional z-score within each trade_date.

    z = (x - mean_date) / std_date.
    Does NOT use future date data.
    """
    result = df.copy()
    for col in feature_cols:
        z_col = f"{col}{suffix}"
        grp = result.groupby(date_col)[col]
        mean = grp.transform("mean")
        std = grp.transform("std")
        result[z_col] = (result[col] - mean) / std.replace(0, np.nan)
    return result
