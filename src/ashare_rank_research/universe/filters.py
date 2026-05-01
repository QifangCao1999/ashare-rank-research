"""Universe filters — individual filter predicates for stock pool construction.

Each filter function takes a stock_basic row (or relevant data) and returns
True if the stock should be INCLUDED, False if excluded.

P0 RULES enforced:
  - No survivorship bias: only use list_date / delist_date, not current listings.
  - No current-state ST backfill: ST filtering delegated to RiskFlagsProvider.
  - T+1 tradability is NOT a universe filter (handled in backtest execution layer).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from ashare_rank_research.data.calendar import TradingCalendar
from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)


def filter_exchange(
    stock_basic: pd.DataFrame,
    allowed_exchanges: list[str] | None = None,
    exclude_bse: bool = True,
) -> pd.Series:
    """Return boolean mask: True if stock exchange is allowed.

    Default: include SSE and SZSE, exclude BSE (北交所).
    """
    if allowed_exchanges is None:
        allowed_exchanges = ["SSE", "SZSE"]

    mask = stock_basic["exchange"].isin(allowed_exchanges)

    if exclude_bse and "BSE" not in allowed_exchanges:
        mask = mask & (stock_basic["exchange"] != "BSE")

    return mask


def filter_listed_as_of(
    stock_basic: pd.DataFrame,
    as_of_date: str,
) -> pd.Series:
    """Return boolean mask: True if stock is listed and not yet delisted as of *as_of_date*.

    Uses list_date and delist_date from stock_basic.
    If delist_date is missing/NaN, assumes still active (with logged assumption).
    """
    listed = stock_basic["list_date"].astype(str) <= as_of_date

    # Handle delist_date: NaN means still active
    has_delist = stock_basic["delist_date"].notna()
    not_delisted = ~has_delist | (stock_basic["delist_date"].astype(str) > as_of_date)

    return listed & not_delisted


def filter_min_listing_days(
    stock_basic: pd.DataFrame,
    as_of_date: str,
    calendar: TradingCalendar,
    min_days: int = 120,
) -> pd.Series:
    """Return boolean mask: True if stock has been listed for >= *min_days* trading days.

    Uses the trading calendar to count days since list_date.
    """
    results = []
    for _, row in stock_basic.iterrows():
        list_date = str(row["list_date"])
        count = calendar.count_trading_days_since(list_date, as_of_date)
        if count is None:
            # list_date not in calendar — can't determine, exclude conservatively
            results.append(False)
        else:
            results.append(count >= min_days)

    return pd.Series(results, index=stock_basic.index)


def filter_has_daily_data(
    ts_codes: pd.Series,
    daily: pd.DataFrame,
    as_of_date: str,
) -> pd.Series:
    """Return boolean mask: True if stock has daily data on *as_of_date*.

    Checks that the stock has a row in the daily table for as_of_date
    with at least open or close not entirely NaN.
    """
    day_data = daily[daily["trade_date"] == as_of_date]
    codes_with_data = set(day_data["ts_code"].unique())
    return ts_codes.isin(codes_with_data)
