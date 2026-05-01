"""Universe builder — construct as-of stock pools per trading day.

The builder applies all configured filters to produce a per-date stock
universe that is free of survivorship bias.

P0 invariants enforced:
  - Only stocks listed AND not-yet-delisted as of T enter the pool.
  - New stocks listed < min_listing_days are excluded.
  - BSE stocks excluded by default.
  - ST filtering only with reliable historical data; NEVER backfill from current names.
  - T+1 tradability is NOT used as a T-day filter (execution layer handles that).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from ashare_rank_research.data.calendar import TradingCalendar
from ashare_rank_research.universe.filters import (
    filter_exchange,
    filter_has_daily_data,
    filter_listed_as_of,
    filter_min_listing_days,
)
from ashare_rank_research.universe.risk_flags import RiskFlagsProvider
from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)


class UniverseBuilder:
    """Build daily stock universes applying configurable filters.

    Parameters
    ----------
    stock_basic : pd.DataFrame
        Full stock_basic table (all stocks, all statuses).
    calendar : TradingCalendar
        Trading calendar for date math.
    daily : pd.DataFrame
        Daily OHLCV data (used for has-data filter).
    risk_flags_provider : RiskFlagsProvider
        Provider for as-of ST/risk status.
    config : dict
        Universe configuration from resolved config YAML:
          - exchanges: list[str]
          - exclude_bse: bool
          - min_listing_days: int
          - enable_st_filter: bool
          - ...
    """

    def __init__(
        self,
        stock_basic: pd.DataFrame,
        calendar: TradingCalendar,
        daily: pd.DataFrame,
        risk_flags_provider: RiskFlagsProvider,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.stock_basic = stock_basic.copy()
        self.calendar = calendar
        self.daily = daily
        self.risk_provider = risk_flags_provider
        self.config = config or {}

    def build_universe_for_date(self, as_of_date: str) -> pd.DataFrame:
        """Return stock_basic rows that pass all filters for *as_of_date*.

        Returns a DataFrame with the same columns as stock_basic, filtered
        to stocks in the universe on this date.
        """
        sb = self.stock_basic

        # 1. Exchange filter
        mask = filter_exchange(
            sb,
            allowed_exchanges=self.config.get("exchanges", ["SSE", "SZSE"]),
            exclude_bse=self.config.get("exclude_bse", True),
        )

        # 2. Listed as-of filter (no survivorship bias)
        mask = mask & filter_listed_as_of(sb, as_of_date)

        # 3. Min listing days (IPO filter)
        min_days = self.config.get("min_listing_days", 120)
        mask = mask & filter_min_listing_days(sb, as_of_date, self.calendar, min_days)

        # 4. Has daily data on this date
        mask = mask & filter_has_daily_data(sb["ts_code"], self.daily, as_of_date)

        # 5. Risk/ST filter (only if effectively enabled)
        if self.risk_provider.is_effectively_enabled:
            flagged = self.risk_provider.get_flagged_stocks(as_of_date)
            if flagged:
                mask = mask & ~sb["ts_code"].isin(flagged)
                logger.debug(f"{as_of_date}: excluded {len(flagged)} ST/risk stocks")

        result = sb[mask].copy()
        logger.debug(f"{as_of_date}: universe size = {len(result)}")
        return result

    def build_universe_for_range(
        self,
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        """Build universes for all trading days in [start_date, end_date].

        Returns a DataFrame with columns: trade_date, ts_code, plus all
        stock_basic columns for each (date, stock) pair in the universe.
        """
        trading_days = self.calendar.trading_days_between(start_date, end_date)
        if not trading_days:
            logger.warning(f"No trading days in [{start_date}, {end_date}]")
            return pd.DataFrame()

        frames: list[pd.DataFrame] = []
        skipped_days = 0

        for td in trading_days:
            uni = self.build_universe_for_date(td)
            if len(uni) == 0:
                skipped_days += 1
                continue
            uni = uni.copy()
            uni.insert(0, "trade_date", td)
            frames.append(uni)

        if not frames:
            logger.warning("Universe is empty for the entire date range.")
            return pd.DataFrame()

        result = pd.concat(frames, ignore_index=True)

        logger.info(
            f"Universe built: {len(trading_days)} trading days, "
            f"{result['ts_code'].nunique()} unique stocks, "
            f"{len(result)} total entries, "
            f"{skipped_days} empty days skipped."
        )

        # Log risk_flags status
        status = self.risk_provider.get_status_summary()
        if not status["effectively_enabled"]:
            logger.warning(
                "⚠️ ST filter was NOT applied. "
                "Reports must note this limitation."
            )

        return result

    def get_universe_summary(
        self,
        universe_df: pd.DataFrame,
    ) -> dict[str, Any]:
        """Generate summary statistics for a built universe."""
        if len(universe_df) == 0:
            return {"total_entries": 0}

        daily_sizes = universe_df.groupby("trade_date")["ts_code"].nunique()

        return {
            "total_entries": len(universe_df),
            "unique_stocks": int(universe_df["ts_code"].nunique()),
            "trading_days": int(universe_df["trade_date"].nunique()),
            "daily_size_mean": round(float(daily_sizes.mean()), 1),
            "daily_size_min": int(daily_sizes.min()),
            "daily_size_max": int(daily_sizes.max()),
            "daily_size_median": round(float(daily_sizes.median()), 1),
            "risk_flags_status": self.risk_provider.get_status_summary(),
            "config": {
                "exchanges": self.config.get("exchanges", ["SSE", "SZSE"]),
                "exclude_bse": self.config.get("exclude_bse", True),
                "min_listing_days": self.config.get("min_listing_days", 120),
            },
        }
