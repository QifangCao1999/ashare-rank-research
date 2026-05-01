"""Portfolio management — overlapping holding batches.

Design:
  - Each signal date T opens a NEW batch of top-N positions.
  - Each batch is held for *holding_period* trading days (default 5).
  - Multiple batches coexist (up to *holding_period* overlapping).
  - Equal-weight within each batch.
  - Daily portfolio return = mean of returns across all active batches.

⚠️ RESEARCH-only portfolio model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class Position:
    """One stock position within a batch."""

    ts_code: str
    signal_date: str       # T — the date the signal was generated
    entry_date: str        # T+1
    planned_exit_date: str  # T+5
    entry_open: float      # raw open on entry_date
    entry_adj: float       # adj_factor on entry_date
    # filled after sell resolution
    actual_exit_date: str | None = None
    exit_close: float | None = None
    exit_adj: float | None = None
    gross_return: float | None = None
    net_return: float | None = None
    # status
    status: str = "open"   # open | closed | skip_buy | unresolved
    skip_reason: str | None = None
    sell_delay_days: int = 0


@dataclass
class Batch:
    """One batch of positions opened on a single signal date."""

    signal_date: str
    entry_date: str
    planned_exit_date: str
    positions: list[Position] = field(default_factory=list)
    skipped_buys: int = 0
    delayed_sells: int = 0
    unresolved_count: int = 0

    @property
    def gross_return(self) -> float | None:
        """Equal-weight average gross return of closed positions."""
        rets = [p.gross_return for p in self.positions if p.gross_return is not None]
        if not rets:
            return None
        return float(np.mean(rets))

    @property
    def net_return(self) -> float | None:
        """Equal-weight average net return of closed positions."""
        rets = [p.net_return for p in self.positions if p.net_return is not None]
        if not rets:
            return None
        return float(np.mean(rets))


@dataclass
class BacktestResult:
    """Aggregated backtest output."""

    batches: list[Batch]
    equity_curve: pd.DataFrame      # columns: signal_date, batch_net_return, cumulative_return
    summary: dict[str, Any]
    position_log: pd.DataFrame      # all positions detail

    @classmethod
    def empty(cls) -> "BacktestResult":
        return cls(
            batches=[],
            equity_curve=pd.DataFrame(
                columns=["signal_date", "batch_net_return", "weighted_batch_return", "cumulative_return"]
            ),
            summary={},
            position_log=pd.DataFrame(),
        )


def build_equity_curve(
    batches: list[Batch],
    holding_period: int = 5,
) -> pd.DataFrame:
    """Build an equity curve from batch-level net returns.

    Each batch is assigned weight = 1 / holding_period so that when
    *holding_period* batches overlap, gross capital exposure ≈ 100%.
    Daily portfolio return = Σ (batch_weight × batch_net_return) for all
    batches whose holding window covers that calendar day.

    To keep the implementation simple (batches do NOT have per-day
    mark-to-market), we attribute each batch's flat net_return to its
    *signal_date* and weight it by 1 / holding_period.  This removes the
    previous hidden leverage where each batch implicitly assumed 100%
    capital.

    Cumulative return = product of (1 + weighted_daily_return).

    The returned DataFrame keeps the ``batch_net_return`` column (raw,
    un-weighted) for diagnostics alongside the new
    ``weighted_batch_return`` column used for compounding.
    """
    records = []
    batch_weight = 1.0 / max(holding_period, 1)
    for b in batches:
        nr = b.net_return
        if nr is None:
            nr = 0.0
        records.append({
            "signal_date": b.signal_date,
            "batch_net_return": nr,
            "weighted_batch_return": nr * batch_weight,
        })

    if not records:
        return pd.DataFrame(
            columns=["signal_date", "batch_net_return", "weighted_batch_return", "cumulative_return"]
        )

    df = pd.DataFrame(records).sort_values("signal_date").reset_index(drop=True)
    df["cumulative_return"] = (1 + df["weighted_batch_return"]).cumprod()
    return df


def build_position_log(batches: list[Batch]) -> pd.DataFrame:
    """Flatten all positions into a single DataFrame."""
    rows = []
    for b in batches:
        for p in b.positions:
            rows.append({
                "signal_date": p.signal_date,
                "ts_code": p.ts_code,
                "entry_date": p.entry_date,
                "planned_exit_date": p.planned_exit_date,
                "actual_exit_date": p.actual_exit_date,
                "entry_open": p.entry_open,
                "entry_adj": p.entry_adj,
                "exit_close": p.exit_close,
                "exit_adj": p.exit_adj,
                "gross_return": p.gross_return,
                "net_return": p.net_return,
                "status": p.status,
                "skip_reason": p.skip_reason,
                "sell_delay_days": p.sell_delay_days,
            })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def compute_summary(
    equity_curve: pd.DataFrame,
    batches: list[Batch],
    position_log: pd.DataFrame,
) -> dict[str, Any]:
    """Compute aggregated backtest summary statistics.

    ⚠️ All metrics are research estimates using synthetic data assumptions.
    """
    total_batches = len(batches)
    total_positions = len(position_log) if not position_log.empty else 0
    skipped = sum(b.skipped_buys for b in batches)
    delayed = sum(b.delayed_sells for b in batches)
    unresolved = sum(b.unresolved_count for b in batches)

    summary: dict[str, Any] = {
        "total_batches": total_batches,
        "total_positions_attempted": total_positions,
        "total_skipped_buys": skipped,
        "total_delayed_sells": delayed,
        "total_unresolved": unresolved,
    }

    if equity_curve.empty or total_batches == 0:
        summary.update({
            "cumulative_return": 0.0,
            "annual_return": 0.0,
            "volatility": 0.0,
            "max_drawdown": 0.0,
            "win_rate": 0.0,
            "average_holding_return": 0.0,
            "turnover_batches": 0,
            "batch_weight": 0.0,
        })
        return summary

    ec = equity_curve
    cum_ret = float(ec["cumulative_return"].iloc[-1]) - 1.0

    # Use weighted_batch_return for volatility / annualisation
    ret_col = "weighted_batch_return" if "weighted_batch_return" in ec.columns else "batch_net_return"

    # Annualise: assume each batch ≈ 1 week → ~50 batches / year
    n_batches = len(ec)
    batches_per_year = 50.0  # approximately 250 trading days / 5 per batch
    annual_factor = batches_per_year / max(n_batches, 1)
    annual_return = (1 + cum_ret) ** annual_factor - 1 if n_batches > 0 else 0.0

    # Volatility of *weighted* batch returns
    vol = float(ec[ret_col].std()) if n_batches > 1 else 0.0
    annual_vol = vol * np.sqrt(batches_per_year)

    # Max drawdown
    cum_vals = ec["cumulative_return"].values
    peak = np.maximum.accumulate(cum_vals)
    drawdown = (cum_vals - peak) / np.where(peak > 0, peak, 1.0)
    max_dd = float(drawdown.min())

    # Win rate (batch level — based on raw batch return, not weighted)
    wins = int((ec["batch_net_return"] > 0).sum())
    win_rate = wins / n_batches if n_batches > 0 else 0.0

    # Average holding return
    closed = position_log.loc[position_log["status"] == "closed"] if not position_log.empty else pd.DataFrame()
    avg_holding = float(closed["net_return"].mean()) if not closed.empty else 0.0

    # Exposure metrics
    # Infer batch_weight from equity_curve if present
    if "weighted_batch_return" in ec.columns and "batch_net_return" in ec.columns:
        # batch_weight = weighted / raw (where raw != 0)
        nonzero = ec.loc[ec["batch_net_return"] != 0]
        if not nonzero.empty:
            inferred_weight = float(
                (nonzero["weighted_batch_return"] / nonzero["batch_net_return"]).median()
            )
        else:
            inferred_weight = 0.0
    else:
        inferred_weight = 1.0

    summary.update({
        "cumulative_return": round(cum_ret, 6),
        "annual_return": round(annual_return, 6),
        "volatility": round(annual_vol, 6),
        "max_drawdown": round(max_dd, 6),
        "win_rate": round(win_rate, 4),
        "average_holding_return": round(avg_holding, 6),
        "turnover_batches": n_batches,
        "batch_weight": round(inferred_weight, 4),
        "benchmark": "N/A (no benchmark data loaded)",
    })

    return summary
