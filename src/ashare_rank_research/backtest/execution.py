"""Execution rules — tradability checks for A-share research backtester.

Rules:
  1. Suspension: if T+1 open is NaN → cannot buy.
  2. Limit-up (一字涨停): open == high == low == close == pre_close * (1+limit)
     → cannot buy (when enforce_price_limit=true).
  3. Limit-down (一字跌停): open == high == low == close == pre_close * (1-limit)
     → cannot sell (when enforce_price_limit=true).
  4. Sell delay: if exit close missing → defer to next trading day with valid close,
     up to max_sell_delay_days.

⚠️ Price limit rules are SIMPLIFIED research assumptions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ExecutionConfig:
    """Execution rule configuration."""

    enforce_price_limit: bool = False
    price_limit_threshold: float = 0.098  # 9.8% — A-share main board ~10%
    skip_untradable_buy: bool = True
    use_next_candidate: bool = False
    max_sell_delay_days: int = 3  # trading days

    @classmethod
    def from_config(cls, cfg: dict) -> "ExecutionConfig":
        bt = cfg.get("backtest", {})
        return cls(
            enforce_price_limit=bt.get("enforce_price_limit", False),
            price_limit_threshold=bt.get("price_limit_threshold", 0.098),
            skip_untradable_buy=bt.get("skip_untradable_buy", True),
            use_next_candidate=bt.get("use_next_candidate", False),
            max_sell_delay_days=bt.get("max_sell_delay_days", 3),
        )


def is_limit_up(row: pd.Series, threshold: float = 0.098) -> bool:
    """Check if a daily bar is a limit-up (一字涨停) day.

    Heuristic: pct_chg >= threshold * 100 AND open == close (one-tick pattern).
    """
    if pd.isna(row.get("open")) or pd.isna(row.get("close")):
        return False
    pct = row.get("pct_chg", 0)
    if pd.isna(pct):
        return False
    if pct < threshold * 100:
        return False
    # one-tick pattern: open ≈ close ≈ high ≈ low
    o, h, l, c = row["open"], row["high"], row["low"], row["close"]
    if any(pd.isna(x) for x in [o, h, l, c]):
        return False
    return (abs(o - c) < 0.015) and (abs(h - l) < 0.015)


def is_limit_down(row: pd.Series, threshold: float = 0.098) -> bool:
    """Check if a daily bar is a limit-down (一字跌停) day.

    Heuristic: pct_chg <= -threshold * 100 AND open == close (one-tick pattern).
    """
    if pd.isna(row.get("open")) or pd.isna(row.get("close")):
        return False
    pct = row.get("pct_chg", 0)
    if pd.isna(pct):
        return False
    if pct > -threshold * 100:
        return False
    o, h, l, c = row["open"], row["high"], row["low"], row["close"]
    if any(pd.isna(x) for x in [o, h, l, c]):
        return False
    return (abs(o - c) < 0.015) and (abs(h - l) < 0.015)


def check_buy_feasibility(
    ts_code: str,
    entry_date: str,
    daily: pd.DataFrame,
    exec_cfg: ExecutionConfig,
) -> dict[str, Any]:
    """Check whether a BUY is feasible for *ts_code* on *entry_date*.

    Returns
    -------
    dict with keys:
      feasible: bool
      reason: str | None
      entry_open: float | None
      adj_factor: float | None
    """
    mask = (daily["ts_code"] == ts_code) & (daily["trade_date"] == entry_date)
    rows = daily.loc[mask]

    if rows.empty:
        return {"feasible": False, "reason": "no_data", "entry_open": None, "adj_factor": None}

    row = rows.iloc[0]

    # Check open exists
    if pd.isna(row.get("open")):
        return {"feasible": False, "reason": "open_missing", "entry_open": None, "adj_factor": None}

    # Check limit-up if enforced
    if exec_cfg.enforce_price_limit and is_limit_up(row, exec_cfg.price_limit_threshold):
        return {"feasible": False, "reason": "limit_up", "entry_open": None, "adj_factor": None}

    adj = row.get("adj_factor", 1.0)
    if pd.isna(adj):
        adj = 1.0
    return {
        "feasible": True,
        "reason": None,
        "entry_open": float(row["open"]),
        "adj_factor": float(adj),
    }


def resolve_sell(
    ts_code: str,
    planned_exit_date: str,
    daily: pd.DataFrame,
    calendar,  # TradingCalendar
    exec_cfg: ExecutionConfig,
) -> dict[str, Any]:
    """Resolve a SELL for *ts_code* from *planned_exit_date*.

    If T+5 close is missing or limit-down, try successive trading days up to
    max_sell_delay_days.

    Returns
    -------
    dict with keys:
      resolved: bool
      actual_exit_date: str | None
      exit_close: float | None
      adj_factor: float | None
      delay_days: int
      reason: str | None   (if unresolved)
    """
    max_delay = exec_cfg.max_sell_delay_days

    for delay in range(max_delay + 1):
        if delay == 0:
            check_date = planned_exit_date
        else:
            check_date = calendar.offset_trading_day(planned_exit_date, delay)
        if check_date is None:
            break

        mask = (daily["ts_code"] == ts_code) & (daily["trade_date"] == check_date)
        rows = daily.loc[mask]

        if rows.empty:
            continue

        row = rows.iloc[0]

        if pd.isna(row.get("close")):
            continue

        # Check limit-down if enforced
        if exec_cfg.enforce_price_limit and is_limit_down(row, exec_cfg.price_limit_threshold):
            continue

        adj = row.get("adj_factor", 1.0)
        if pd.isna(adj):
            adj = 1.0
        return {
            "resolved": True,
            "actual_exit_date": check_date,
            "exit_close": float(row["close"]),
            "adj_factor": float(adj),
            "delay_days": delay,
            "reason": None,
        }

    return {
        "resolved": False,
        "actual_exit_date": None,
        "exit_close": None,
        "adj_factor": None,
        "delay_days": max_delay,
        "reason": "max_delay_exceeded",
    }
