"""Backtest workflow — orchestrate loading data, running simulation, saving results.

⚠️ RESEARCH-only backtester. NOT suitable for live trading.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ashare_rank_research.backtest.simulator import run_backtest
from ashare_rank_research.data.calendar import TradingCalendar
from ashare_rank_research.recorder.recorder import load_registry
from ashare_rank_research.utils.io import load_parquet, save_parquet
from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)


def _find_latest_predictions(project_root: Path, run_id: str | None = None) -> tuple[str, pd.DataFrame]:
    """Locate predictions_test.parquet from the latest (or specified) experiment run.

    Returns (run_id, predictions_df).
    """
    if run_id:
        run_dir = project_root / "experiments" / "runs" / run_id
    else:
        reg = load_registry(project_root)
        if reg.empty:
            raise FileNotFoundError("No experiment runs found. Run 'train' first.")
        run_id = reg.iloc[-1]["run_id"]
        run_dir = project_root / "experiments" / "runs" / run_id

    pred_path = run_dir / "predictions_test.parquet"
    if not pred_path.exists():
        raise FileNotFoundError(f"predictions_test.parquet not found in {run_dir}")

    preds = load_parquet(pred_path)
    logger.info(f"Loaded predictions from {run_id}: {len(preds)} rows")
    return run_id, preds


def run_backtest_workflow(
    cfg: dict[str, Any],
    project_root: Path,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Run full backtest workflow.

    1. Load predictions from latest experiment run.
    2. Load daily + adj_factor + trade_cal.
    3. Run simulation.
    4. Return results for saving / reporting.
    """
    # Load predictions
    source_run_id, predictions = _find_latest_predictions(project_root, run_id)

    # Load market data
    from ashare_rank_research.config import resolve_data_dir
    data_dir = resolve_data_dir(cfg, project_root)
    trade_cal = load_parquet(data_dir / "trade_cal.parquet")
    daily = load_parquet(data_dir / "daily.parquet")
    adj_factor = load_parquet(data_dir / "adj_factor.parquet")

    calendar = TradingCalendar(trade_cal)

    # Run backtest
    result = run_backtest(
        predictions=predictions,
        daily=daily,
        adj_factor=adj_factor,
        calendar=calendar,
        cfg=cfg,
    )

    return {
        "source_run_id": source_run_id,
        "backtest_result": result,
        "summary": result.summary,
        "equity_curve": result.equity_curve,
        "position_log": result.position_log,
    }
