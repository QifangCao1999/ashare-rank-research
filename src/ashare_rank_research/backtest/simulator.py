"""Lightweight research backtester — main simulation loop.

Flow for each signal date T:
  1. Rank stocks by score (descending) → pick top N.
  2. entry_date = T+1 open.
  3. planned_exit_date = T+5 close.
  4. Check buy feasibility (suspension, limit-up).
  5. Resolve sell (missing close, limit-down → delay).
  6. Compute gross & net returns.

5 overlapping batches: each day opens a new batch, closes 5 days later.

⚠️ RESEARCH-only backtester — NOT suitable for live trading.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ashare_rank_research.backtest.costs import TransactionCosts
from ashare_rank_research.backtest.execution import (
    ExecutionConfig,
    check_buy_feasibility,
    resolve_sell,
)
from ashare_rank_research.backtest.portfolio import (
    BacktestResult,
    Batch,
    Position,
    build_equity_curve,
    build_position_log,
    compute_summary,
)
from ashare_rank_research.data.calendar import TradingCalendar
from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)


def _prepare_daily_with_adj(daily: pd.DataFrame, adj_factor: pd.DataFrame) -> pd.DataFrame:
    """Merge daily with adj_factor for fast lookups."""
    df = daily.copy()
    df["trade_date"] = df["trade_date"].astype(str)
    # Drop existing adj_factor column if present to avoid _x/_y suffixes
    if "adj_factor" in df.columns:
        df = df.drop(columns=["adj_factor"])
    af = adj_factor[["ts_code", "trade_date", "adj_factor"]].copy()
    af["trade_date"] = af["trade_date"].astype(str)
    merged = df.merge(af, on=["ts_code", "trade_date"], how="left")
    merged["adj_factor"] = merged["adj_factor"].fillna(1.0)
    return merged


def run_backtest(
    predictions: pd.DataFrame,
    daily: pd.DataFrame,
    adj_factor: pd.DataFrame,
    calendar: TradingCalendar,
    cfg: dict[str, Any],
) -> BacktestResult:
    """Run a lightweight research backtest.

    Parameters
    ----------
    predictions : DataFrame
        Must have columns: trade_date, ts_code, score.
        trade_date is the signal date T.
    daily : DataFrame
        Raw daily OHLCV with columns: ts_code, trade_date, open, close, high, low, pct_chg, …
    adj_factor : DataFrame
        ts_code, trade_date, adj_factor.
    calendar : TradingCalendar
    cfg : dict
        Full resolved config.
    """
    bt_cfg = cfg.get("backtest", {})
    top_k = bt_cfg.get("top_k", 10)
    holding_period = bt_cfg.get("holding_period", 5)

    costs = TransactionCosts.from_config(cfg)
    exec_cfg = ExecutionConfig.from_config(cfg)

    # Merge daily + adj_factor for fast row lookups
    daily_merged = _prepare_daily_with_adj(daily, adj_factor)

    # Ensure string dates in predictions
    preds = predictions.copy()
    preds["trade_date"] = preds["trade_date"].astype(str)

    signal_dates = sorted(preds["trade_date"].unique())
    logger.info(
        f"Backtest: {len(signal_dates)} signal dates, top_k={top_k}, "
        f"holding={holding_period}, enforce_price_limit={exec_cfg.enforce_price_limit}"
    )

    batches: list[Batch] = []

    for signal_date in signal_dates:
        # 1. Get top-K candidates by score (descending)
        day_preds = preds.loc[preds["trade_date"] == signal_date].sort_values("score", ascending=False)
        candidates = day_preds["ts_code"].tolist()

        # 2. Determine entry / exit dates
        entry_date = calendar.offset_trading_day(signal_date, 1)
        planned_exit_date = calendar.offset_trading_day(signal_date, holding_period)

        if entry_date is None or planned_exit_date is None:
            logger.warning(f"Signal {signal_date}: cannot determine entry/exit dates (calendar boundary)")
            continue

        batch = Batch(
            signal_date=signal_date,
            entry_date=entry_date,
            planned_exit_date=planned_exit_date,
        )

        filled = 0
        candidate_idx = 0

        while filled < top_k and candidate_idx < len(candidates):
            ts_code = candidates[candidate_idx]
            candidate_idx += 1

            # 3. Check buy feasibility on entry_date
            buy_check = check_buy_feasibility(ts_code, entry_date, daily_merged, exec_cfg)

            if not buy_check["feasible"]:
                pos = Position(
                    ts_code=ts_code,
                    signal_date=signal_date,
                    entry_date=entry_date,
                    planned_exit_date=planned_exit_date,
                    entry_open=0.0,
                    entry_adj=1.0,
                    status="skip_buy",
                    skip_reason=buy_check["reason"],
                )
                batch.positions.append(pos)
                batch.skipped_buys += 1

                # If use_next_candidate, try more candidates
                if exec_cfg.use_next_candidate:
                    continue
                else:
                    # Count as a slot consumed (but skipped)
                    filled += 1
                    continue

            # 4. Resolve sell
            sell_result = resolve_sell(
                ts_code, planned_exit_date, daily_merged, calendar, exec_cfg,
            )

            entry_open = buy_check["entry_open"]
            entry_adj = buy_check["adj_factor"]

            if not sell_result["resolved"]:
                pos = Position(
                    ts_code=ts_code,
                    signal_date=signal_date,
                    entry_date=entry_date,
                    planned_exit_date=planned_exit_date,
                    entry_open=entry_open,
                    entry_adj=entry_adj,
                    status="unresolved",
                    skip_reason=sell_result["reason"],
                    sell_delay_days=sell_result["delay_days"],
                )
                batch.positions.append(pos)
                batch.unresolved_count += 1
                filled += 1
                continue

            exit_close = sell_result["exit_close"]
            exit_adj = sell_result["adj_factor"]
            actual_exit = sell_result["actual_exit_date"]
            delay = sell_result["delay_days"]

            # 5. Compute returns
            entry_adj_price = entry_open * entry_adj
            exit_adj_price = exit_close * exit_adj
            gross_ret = (exit_adj_price / entry_adj_price - 1) if entry_adj_price > 0 else 0.0
            net_ret = costs.net_return(gross_ret)

            pos = Position(
                ts_code=ts_code,
                signal_date=signal_date,
                entry_date=entry_date,
                planned_exit_date=planned_exit_date,
                entry_open=entry_open,
                entry_adj=entry_adj,
                actual_exit_date=actual_exit,
                exit_close=exit_close,
                exit_adj=exit_adj,
                gross_return=gross_ret,
                net_return=net_ret,
                status="closed",
                sell_delay_days=delay,
            )
            batch.positions.append(pos)
            filled += 1

            if delay > 0:
                batch.delayed_sells += 1

        batches.append(batch)

    # Build outputs
    equity_curve = build_equity_curve(batches, holding_period=holding_period)
    position_log = build_position_log(batches)
    summary = compute_summary(equity_curve, batches, position_log)

    logger.info(f"Backtest complete: {len(batches)} batches, cum_return={summary.get('cumulative_return', 0):.4f}")

    return BacktestResult(
        batches=batches,
        equity_curve=equity_curve,
        summary=summary,
        position_log=position_log,
    )
