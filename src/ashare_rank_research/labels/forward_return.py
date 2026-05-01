"""Forward return label generation.

P0 rules enforced:
  - entry_date = T+1 (trading calendar), exit_date = T+5 (trading calendar)
  - MUST use trade_cal trading days, NEVER natural-day offsets
  - forward_return_1o_5c = close_exit * adj_exit / (open_entry * adj_entry) - 1
  - If entry open OR entry adj_factor is missing → label = NaN
  - If exit close OR exit adj_factor is missing → label = NaN
  - forward_return_1o_5c is ONLY for labels/evaluation, NEVER as MSE/MAE regression target
"""

from __future__ import annotations

import pandas as pd

from ashare_rank_research.data.calendar import TradingCalendar
from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)


def compute_forward_returns(
    daily: pd.DataFrame,
    adj_factor: pd.DataFrame,
    calendar: TradingCalendar,
    entry_offset: int = 1,
    exit_offset: int = 5,
) -> pd.DataFrame:
    """Compute forward returns for every (ts_code, trade_date) pair.

    Parameters
    ----------
    daily : DataFrame
        Must contain: ts_code, trade_date, open, close.
    adj_factor : DataFrame
        Must contain: ts_code, trade_date, adj_factor.
    calendar : TradingCalendar
        Trading calendar instance.
    entry_offset : int
        Number of trading days after T for entry (default 1 = T+1).
    exit_offset : int
        Number of trading days after T for exit (default 5 = T+5).

    Returns
    -------
    DataFrame with columns:
        ts_code, trade_date, entry_date, exit_date,
        entry_open, entry_adj_factor, exit_close, exit_adj_factor,
        forward_return_1o_5c
    """
    # Validate inputs
    for col in ("ts_code", "trade_date", "open", "close"):
        if col not in daily.columns:
            raise ValueError(f"daily must contain column '{col}'")
    for col in ("ts_code", "trade_date", "adj_factor"):
        if col not in adj_factor.columns:
            raise ValueError(f"adj_factor must contain column '{col}'")

    daily = daily.copy()
    adj_factor = adj_factor.copy()

    # Ensure string dates
    daily["trade_date"] = daily["trade_date"].astype(str)
    adj_factor["trade_date"] = adj_factor["trade_date"].astype(str)

    # Get list of trading days within our data range
    all_trade_dates = sorted(daily["trade_date"].unique())
    trading_days_in_range = [d for d in all_trade_dates if calendar.is_trading_day(d)]

    # Build date offset mapping: T → (entry_date, exit_date)
    date_offsets: dict[str, tuple[str | None, str | None]] = {}
    for td in trading_days_in_range:
        entry = calendar.offset_trading_day(td, entry_offset)
        exit_ = calendar.offset_trading_day(td, exit_offset)
        date_offsets[td] = (entry, exit_)

    # Merge daily with adj_factor
    daily_adj = daily.merge(
        adj_factor[["ts_code", "trade_date", "adj_factor"]],
        on=["ts_code", "trade_date"],
        how="left",
    )

    # Create lookup: (ts_code, trade_date) → (open, close, adj_factor)
    daily_adj = daily_adj.set_index(["ts_code", "trade_date"])

    results = []
    for td in trading_days_in_range:
        entry_date, exit_date = date_offsets[td]
        if entry_date is None or exit_date is None:
            continue  # offset falls outside calendar range

        # Get all stocks that have data on T
        stocks_on_t = [
            idx[0] for idx in daily_adj.index if idx[1] == td
        ]

        for ts_code in stocks_on_t:
            # Entry: open and adj_factor on entry_date
            entry_open = None
            entry_adj = None
            if (ts_code, entry_date) in daily_adj.index:
                row_entry = daily_adj.loc[(ts_code, entry_date)]
                entry_open = row_entry.get("open")
                entry_adj = row_entry.get("adj_factor")

            # Exit: close and adj_factor on exit_date
            exit_close = None
            exit_adj = None
            if (ts_code, exit_date) in daily_adj.index:
                row_exit = daily_adj.loc[(ts_code, exit_date)]
                exit_close = row_exit.get("close")
                exit_adj = row_exit.get("adj_factor")

            # Compute forward return (NaN if any component missing)
            fwd_ret = None
            if (
                entry_open is not None
                and entry_adj is not None
                and exit_close is not None
                and exit_adj is not None
                and pd.notna(entry_open)
                and pd.notna(entry_adj)
                and pd.notna(exit_close)
                and pd.notna(exit_adj)
                and float(entry_open) * float(entry_adj) != 0
            ):
                fwd_ret = (
                    float(exit_close) * float(exit_adj)
                    / (float(entry_open) * float(entry_adj))
                    - 1.0
                )

            results.append({
                "ts_code": ts_code,
                "trade_date": td,
                "entry_date": entry_date,
                "exit_date": exit_date,
                "entry_open": entry_open if entry_open is not None and pd.notna(entry_open) else None,
                "entry_adj_factor": entry_adj if entry_adj is not None and pd.notna(entry_adj) else None,
                "exit_close": exit_close if exit_close is not None and pd.notna(exit_close) else None,
                "exit_adj_factor": exit_adj if exit_adj is not None and pd.notna(exit_adj) else None,
                "forward_return_1o_5c": fwd_ret,
            })

    result_df = pd.DataFrame(results)
    n_total = len(result_df)
    n_valid = result_df["forward_return_1o_5c"].notna().sum()
    n_missing = n_total - n_valid
    logger.info(
        f"Forward returns: {n_total} samples, {n_valid} valid, {n_missing} missing "
        f"(entry_offset={entry_offset}, exit_offset={exit_offset})"
    )
    return result_df
