"""QA audit report generator for real/mock data pipelines.

Generates a comprehensive Markdown report covering:
  - Table row counts & date ranges
  - Missing-value ratios per table
  - Valid label date range
  - Universe & dataset composition
  - Risk flags / ST filter status
  - Known data quality flags
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ashare_rank_research.config import resolve_data_dir, resolve_data_source
from ashare_rank_research.utils.io import load_parquet
from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)


def _missing_pct(df: pd.DataFrame, col: str) -> str:
    if col not in df.columns:
        return "N/A"
    n = len(df)
    if n == 0:
        return "N/A"
    missing = df[col].isna().sum()
    return f"{missing}/{n} ({missing / n * 100:.1f}%)"


def _date_range(df: pd.DataFrame, col: str = "trade_date") -> str:
    if col not in df.columns or len(df) == 0:
        return "N/A"
    dates = df[col].astype(str)
    return f"{dates.min()} \u2013 {dates.max()}"


def generate_qa_audit(
    cfg: dict[str, Any],
    project_root: Path,
    run_id: str | None = None,
) -> str:
    """Generate a QA audit report in Markdown.

    Parameters
    ----------
    cfg : Resolved config dict.
    project_root : Project root path.
    run_id : Optional run_id to include run-specific info.

    Returns
    -------
    Markdown string.
    """
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    data_source = resolve_data_source(cfg)
    data_dir = resolve_data_dir(cfg, project_root)

    lines: list[str] = []
    lines.append("# Data QA Audit Report\n")
    lines.append(f"**Generated**: {now}  ")
    lines.append(f"**Data source**: {data_source}  ")
    lines.append(f"**Data dir**: `{data_dir}`  ")
    if run_id:
        lines.append(f"**Run ID**: {run_id}  ")
    lines.append(f"**Config**: start={cfg.get('start_date')}, end={cfg.get('end_date')}  ")
    lines.append("")

    # ── 1. Raw Table Summary ──────────────────────────────────────
    lines.append("## 1. Raw Data Tables\n")
    lines.append("| Table | Rows | Stocks | Date Range | File Size |")
    lines.append("|-------|------|--------|------------|-----------|")

    table_names = ["trade_cal", "stock_basic", "daily", "adj_factor", "daily_basic", "risk_flags"]
    tables: dict[str, pd.DataFrame] = {}

    for tname in table_names:
        pq = data_dir / f"{tname}.parquet"
        if not pq.exists():
            lines.append(f"| {tname} | **MISSING** | - | - | - |")
            continue
        df = load_parquet(pq)
        tables[tname] = df
        n = len(df)
        n_stocks = df["ts_code"].nunique() if "ts_code" in df.columns else "-"
        date_col = "cal_date" if tname == "trade_cal" else "trade_date"
        dr = _date_range(df, date_col) if date_col in df.columns else "-"
        if tname == "trade_cal":
            dr = _date_range(df, "cal_date")
        size_kb = pq.stat().st_size / 1024
        lines.append(f"| {tname} | {n} | {n_stocks} | {dr} | {size_kb:.1f} KB |")

    lines.append("")

    # ── 2. Missing Values ─────────────────────────────────────────
    lines.append("## 2. Missing Value Ratios (key columns)\n")
    lines.append("| Table | Column | Missing |")
    lines.append("|-------|--------|---------|")

    if "daily" in tables:
        daily = tables["daily"]
        for col in ["open", "close", "high", "low", "pct_chg", "vol", "amount"]:
            lines.append(f"| daily | {col} | {_missing_pct(daily, col)} |")

    if "adj_factor" in tables:
        af = tables["adj_factor"]
        lines.append(f"| adj_factor | adj_factor | {_missing_pct(af, 'adj_factor')} |")

    if "daily_basic" in tables:
        db = tables["daily_basic"]
        for col in ["turnover_rate", "pe_ttm", "pb", "ps_ttm", "total_mv", "circ_mv"]:
            lines.append(f"| daily_basic | {col} | {_missing_pct(db, col)} |")

    lines.append("")

    # ── 3. Trade Calendar ─────────────────────────────────────────
    if "trade_cal" in tables:
        tc = tables["trade_cal"]
        n_open = int(tc["is_open"].sum()) if "is_open" in tc.columns else 0
        n_closed = len(tc) - n_open
        lines.append("## 3. Trade Calendar\n")
        lines.append(f"- Total calendar days: {len(tc)}")
        lines.append(f"- Trading days: {n_open}")
        lines.append(f"- Non-trading days: {n_closed}")
        lines.append("")

    # ── 4. Stock Basic ────────────────────────────────────────────
    if "stock_basic" in tables:
        sb = tables["stock_basic"]
        lines.append("## 4. Stock Basic\n")
        lines.append(f"- Total stocks: {len(sb)}")
        if "exchange" in sb.columns:
            exch_counts = sb["exchange"].value_counts().to_dict()
            lines.append(f"- By exchange: {exch_counts}")
        if "list_status" in sb.columns:
            status_counts = sb["list_status"].value_counts().to_dict()
            lines.append(f"- By status: {status_counts}")
        n_delisted = sb["delist_date"].notna().sum() if "delist_date" in sb.columns else 0
        lines.append(f"- With delist_date: {n_delisted}")
        lines.append("")

    # ── 5. Risk Flags / ST ────────────────────────────────────────
    lines.append("## 5. Risk Flags / ST Filter Status\n")
    if "risk_flags" in tables:
        rf = tables["risk_flags"]
        if len(rf) == 0:
            lines.append("- risk_flags table: **EMPTY** (0 intervals)")
            lines.append("- ST filter status: **INACTIVE** (no historical data)")
            lines.append(
                "- \u26a0\ufe0f An empty risk_flags table does NOT mean \"no stocks are ST\". "
                "It means historical ST data is unavailable."
            )
        else:
            lines.append(f"- risk_flags intervals: {len(rf)}")
            lines.append(f"- Unique stocks flagged: {rf['ts_code'].nunique()}")
            if "risk_type" in rf.columns:
                lines.append(f"- Risk types: {rf['risk_type'].value_counts().to_dict()}")
            lines.append("- ST filter status: **ACTIVE**")
    else:
        lines.append("- risk_flags file: **MISSING**")
        lines.append("- ST filter status: **INACTIVE**")
    lines.append("")

    # ── 6. Universe ───────────────────────────────────────────────
    uni_path = project_root / "data" / "processed" / "universe.parquet"
    if uni_path.exists():
        uni = load_parquet(uni_path)
        lines.append("## 6. Universe\n")
        lines.append(f"- Total entries: {len(uni)}")
        lines.append(f"- Unique stocks: {uni['ts_code'].nunique()}")
        lines.append(f"- Trading days: {uni['trade_date'].nunique()}")
        lines.append(f"- Date range: {_date_range(uni)}")
        # Stocks per day stats
        spd = uni.groupby("trade_date").size()
        lines.append(f"- Stocks per day: min={spd.min()}, max={spd.max()}, mean={spd.mean():.1f}")
        lines.append("")

    # ── 7. Labels ─────────────────────────────────────────────────
    fwd_path = project_root / "data" / "labels" / "forward_returns.parquet"
    ranked_path = project_root / "data" / "labels" / "ranking_labels.parquet"
    if fwd_path.exists():
        fwd = load_parquet(fwd_path)
        lines.append("## 7. Labels\n")
        lines.append(f"- Forward returns: {len(fwd)} total, {fwd['forward_return_1o_5c'].notna().sum()} valid")
        lines.append(f"- Missing forward_return: {_missing_pct(fwd, 'forward_return_1o_5c')}")
        lines.append(f"- Date range: {_date_range(fwd)}")
        # Valid label date
        valid_fwd = fwd.loc[fwd["forward_return_1o_5c"].notna()]
        if not valid_fwd.empty:
            lvld = str(valid_fwd["trade_date"].astype(str).max())
            lines.append(f"- **latest_valid_label_date**: {lvld}")
            # Tail rows after lvld
            tail = fwd.loc[fwd["trade_date"].astype(str) > lvld]
            if len(tail) > 0:
                lines.append(f"- Tail rows after lvld (NaN labels): {len(tail)}")
        lines.append("")

    if ranked_path.exists():
        ranked = load_parquet(ranked_path)
        lines.append(f"- Ranking labels: {len(ranked)} rows")
        if "label_quantile" in ranked.columns:
            vc = ranked["label_quantile"].value_counts().sort_index().to_dict()
            lines.append(f"- Quantile distribution: {vc}")
        lines.append("")

    # ── 8. Dataset Splits ─────────────────────────────────────────
    ds_dir = project_root / "data" / "processed" / "dataset"
    if ds_dir.exists():
        lines.append("## 8. Dataset Splits\n")
        lines.append("| Split | Rows | Dates | Date Range | Labels Present |")
        lines.append("|-------|------|-------|------------|----------------|")
        for split_name in ["train", "valid", "test"]:
            sp = ds_dir / f"{split_name}.parquet"
            if sp.exists():
                sdf = load_parquet(sp)
                n_dates = sdf["trade_date"].nunique() if "trade_date" in sdf.columns else "-"
                dr = _date_range(sdf)
                lbl_present = int(sdf["label_quantile"].notna().sum()) if "label_quantile" in sdf.columns else "-"
                lbl_pct = f"{lbl_present}/{len(sdf)}" if isinstance(lbl_present, int) else "-"
                lines.append(f"| {split_name} | {len(sdf)} | {n_dates} | {dr} | {lbl_pct} |")
        lines.append("")

    # ── 9. Known Issues & Recommendations ─────────────────────────
    lines.append("## 9. Known Issues & Recommendations\n")

    issues_found = False

    # Check risk_flags
    if "risk_flags" in tables and len(tables["risk_flags"]) == 0:
        lines.append(
            "- \u26a0\ufe0f **No historical ST data**: risk_flags is empty. "
            "ST/\\*ST stocks may be included in the universe. "
            "Consider sourcing historical ST intervals from Tushare `namechange` or third-party."
        )
        issues_found = True

    # Check label tail
    if fwd_path.exists():
        fwd = load_parquet(fwd_path)
        valid_fwd = fwd.loc[fwd["forward_return_1o_5c"].notna()]
        if not valid_fwd.empty:
            lvld = str(valid_fwd["trade_date"].astype(str).max())
            tail = fwd.loc[fwd["trade_date"].astype(str) > lvld]
            if len(tail) > 0:
                lines.append(
                    f"- \u2705 Label tail truncation handled: {len(tail)} tail rows exist in raw labels "
                    f"(after {lvld}), but dataset builder truncates them before splitting."
                )
                issues_found = True

    # Check daily_basic coverage
    if "daily" in tables and "daily_basic" in tables:
        daily_keys = set(zip(tables["daily"]["ts_code"], tables["daily"]["trade_date"].astype(str)))
        db_keys = set(zip(tables["daily_basic"]["ts_code"], tables["daily_basic"]["trade_date"].astype(str)))
        missing_db = len(daily_keys - db_keys)
        if missing_db > 0:
            lines.append(
                f"- \u26a0\ufe0f **daily_basic coverage gap**: {missing_db} (ts_code, trade_date) pairs "
                f"in daily but not in daily_basic. Valuation features may have NaN."
            )
            issues_found = True

    if not issues_found:
        lines.append("- No significant issues detected.")

    lines.append("")
    lines.append("---\n")
    lines.append(f"*Generated by ashare_rank_research QA audit at {now}*")

    return "\n".join(lines)


def save_qa_audit(
    cfg: dict[str, Any],
    project_root: Path,
    run_id: str | None = None,
    output_path: Path | None = None,
) -> Path:
    """Generate and save QA audit report.

    Returns the path to the saved report.
    """
    report_md = generate_qa_audit(cfg, project_root, run_id)
    if output_path is None:
        output_path = project_root / "docs" / "qa_audit_report.md"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write(report_md)
    logger.info(f"QA audit report saved: {output_path}")
    return output_path
