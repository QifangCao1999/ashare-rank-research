"""Trading calendar utilities.

All date offsets MUST use the trading calendar (trade_cal with is_open==1).
Natural day offsets are NEVER used for label or universe computation.
"""

from __future__ import annotations

import pandas as pd

from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)


class TradingCalendar:
    """Provides trading-day-aware date lookups.

    Parameters
    ----------
    trade_cal : pd.DataFrame
        Must have columns ``cal_date`` (str YYYYMMDD) and ``is_open`` (int 0/1).
    """

    def __init__(self, trade_cal: pd.DataFrame) -> None:
        required = {"cal_date", "is_open"}
        if not required.issubset(trade_cal.columns):
            raise ValueError(f"trade_cal must contain columns {required}")

        # Normalise to str if not already
        df = trade_cal.copy()
        df["cal_date"] = df["cal_date"].astype(str)
        df["is_open"] = df["is_open"].astype(int)

        self._all_dates = df.sort_values("cal_date").reset_index(drop=True)
        self._trading_days: list[str] = (
            df.loc[df["is_open"] == 1, "cal_date"]
            .sort_values()
            .tolist()
        )
        # Fast lookup: date -> index in _trading_days
        self._td_index: dict[str, int] = {d: i for i, d in enumerate(self._trading_days)}

    # ------------------------------------------------------------------
    @property
    def trading_days(self) -> list[str]:
        """Sorted list of trading day strings (YYYYMMDD)."""
        return list(self._trading_days)

    def is_trading_day(self, date: str) -> bool:
        return date in self._td_index

    # ------------------------------------------------------------------
    def offset_trading_day(self, date: str, offset: int) -> str | None:
        """Return the trading day that is *offset* trading days after *date*.

        *date* itself must be a trading day (T).
        offset=1 → T+1, offset=5 → T+5, all in trading-calendar terms.

        Returns None if the target falls outside the calendar range.
        """
        idx = self._td_index.get(date)
        if idx is None:
            return None
        target = idx + offset
        if 0 <= target < len(self._trading_days):
            return self._trading_days[target]
        return None

    def trading_days_between(self, start: str, end: str) -> list[str]:
        """Return trading days in [start, end] inclusive."""
        return [d for d in self._trading_days if start <= d <= end]

    def count_trading_days_since(self, ref_date: str, as_of: str) -> int | None:
        """Count trading days from ref_date to as_of (inclusive of as_of, exclusive of ref_date).

        Useful for checking if a stock has been listed for >= N trading days.

        If ref_date is before the earliest trading day in the calendar,
        counts from the earliest trading day (conservative lower bound:
        the actual count would be even higher).

        If as_of is not a trading day but within calendar range, uses the
        most recent trading day on or before as_of.

        Returns None only if as_of is completely outside the calendar range.
        """
        # Resolve start index
        start_idx = self._td_index.get(ref_date)
        if start_idx is None:
            if len(self._trading_days) == 0:
                return None
            if ref_date < self._trading_days[0]:
                # ref_date is before calendar start → use index 0 as lower bound
                start_idx = 0
            elif ref_date > self._trading_days[-1]:
                # ref_date is after calendar end
                return 0
            else:
                # ref_date is within range but not a trading day;
                # find the next trading day after ref_date
                for i, d in enumerate(self._trading_days):
                    if d >= ref_date:
                        start_idx = i
                        break
                if start_idx is None:
                    return None

        # Resolve end index
        end_idx = self._td_index.get(as_of)
        if end_idx is None:
            if len(self._trading_days) == 0:
                return None
            if as_of < self._trading_days[0]:
                return 0
            elif as_of > self._trading_days[-1]:
                end_idx = len(self._trading_days) - 1
            else:
                # Find the most recent trading day on or before as_of
                for i in range(len(self._trading_days) - 1, -1, -1):
                    if self._trading_days[i] <= as_of:
                        end_idx = i
                        break
                if end_idx is None:
                    return None

        return max(0, end_idx - start_idx)
