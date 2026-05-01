"""Data snapshot generator — Batch 1B enhanced version.

Creates a data_snapshot.json conforming to the spec in Chapter 8:
  - run_id, generated_at, data_source, mode, date range
  - stock count, trading day count, is_synthetic, data quality warnings
  - Per-parquet file: path, row_count, column_count, min/max trade_date,
    unique_ts_code_count
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ashare_rank_research.utils.io import ensure_dir
from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)


def build_snapshot(
    data_dir: Path,
    *,
    mode: str = "smoke",
    data_source: str = "synthetic",
    start_date: str | None = None,
    end_date: str | None = None,
    run_id: str | None = None,
    extra_warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Build a data_snapshot dict from parquet files in *data_dir*.

    Parameters
    ----------
    data_dir : Path
        Directory containing parquet files.
    mode : str
        "smoke" or "full".
    data_source : str
        "synthetic", "tushare", "mixed", "fallback".
    start_date, end_date : str, optional
        Overall data range (YYYYMMDD or YYYY-MM-DD).
    run_id : str, optional
        Unique run identifier. Auto-generated if not provided.
    extra_warnings : list[str], optional
        Additional data quality warnings.

    Returns
    -------
    dict — the snapshot structure.
    """
    if run_id is None:
        run_id = f"snap_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"

    warnings: list[str] = []
    if data_source in ("synthetic", "mock"):
        warnings.append(
            "This is synthetic data — NOT suitable for real trading or investment advice."
        )
    if extra_warnings:
        warnings.extend(extra_warnings)

    # Scan parquet files
    files_info: dict[str, dict[str, Any]] = {}
    stock_count = 0
    trading_day_count = 0

    for pq_path in sorted(data_dir.glob("*.parquet")):
        table_name = pq_path.stem
        try:
            df = pd.read_parquet(pq_path)
        except Exception as e:
            files_info[table_name] = {"path": str(pq_path), "error": str(e)}
            continue

        info: dict[str, Any] = {
            "path": str(pq_path),
            "row_count": len(df),
            "column_count": len(df.columns),
        }

        # Date stats
        date_col = "trade_date" if "trade_date" in df.columns else ("cal_date" if "cal_date" in df.columns else None)
        if date_col:
            dates = df[date_col].dropna().astype(str)
            if len(dates) > 0:
                info["min_trade_date"] = dates.min()
                info["max_trade_date"] = dates.max()

        # ts_code stats
        if "ts_code" in df.columns:
            info["unique_ts_code_count"] = int(df["ts_code"].nunique())

        files_info[table_name] = info

        # Aggregate stock / trading day count from key tables
        if table_name == "stock_basic" and "ts_code" in df.columns:
            stock_count = int(df["ts_code"].nunique())
        if table_name == "trade_cal" and "is_open" in df.columns:
            # Count within requested date range if available
            if start_date and end_date:
                s = start_date.replace("-", "")
                e = end_date.replace("-", "")
                mask = (df["cal_date"].astype(str) >= s) & (df["cal_date"].astype(str) <= e)
                trading_day_count = int(df.loc[mask & (df["is_open"] == 1)].shape[0])
            else:
                trading_day_count = int(df["is_open"].sum())

    snapshot = {
        "run_id": run_id,
        "generated_at": datetime.now().isoformat(),
        "data_source": data_source,
        "mode": mode,
        "start_date": start_date,
        "end_date": end_date,
        "stock_count": stock_count,
        "trading_day_count": trading_day_count,
        "is_synthetic": data_source in ("synthetic", "mock"),
        "data_quality_warnings": warnings,
        "files": files_info,
    }

    return snapshot


def save_snapshot(
    snapshot: dict[str, Any],
    output_dir: Path,
    filename: str = "data_snapshot.json",
) -> Path:
    """Write snapshot dict to JSON file."""
    ensure_dir(output_dir)
    out_path = output_dir / filename
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved data snapshot: {out_path}")
    return out_path
