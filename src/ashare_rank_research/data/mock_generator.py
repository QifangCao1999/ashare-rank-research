"""Mock / Synthetic data generator.

All data generated here is SYNTHETIC — it must NEVER be disguised as real data.
Every output must be tagged with data_source='synthetic'.

Batch 1A boundary cases covered:
  ✓ Normal continuous trading stocks
  ✓ Stock listed after data start_date
  ✓ Stock delisted within sample period
  ✓ At least one adj_factor change
  ✓ At least one entry open missing (T+1)
  ✓ At least one exit close missing (T+5)
  ✓ At least one weekend/non-trading-day skip
  ✓ daily_basic missing case

Batch 1B boundary cases covered:
  ✓ IPO < 120 trading days stock (600600.SH, listed 2024-03-01)
  ✓ BSE (北交所) stock for exclusion testing (830001.BJ)
  ✓ ST/risk_flags interval data (600700.SH, ST period 2024-02-01~2024-04-30)
  ✓ Very few stocks on some trading days (controlled via late listing)

Batch 4 boundary cases covered:
  ✓ Limit-up (一字涨停) stock (600800.SH, specific dates)
  ✓ Limit-down (一字跌停) stock (600900.SH, specific dates)
  ✓ Sell delay scenario (600500.SH, exit close missing → delay)
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ashare_rank_research.utils.io import ensure_dir, save_parquet
from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)

# ── Default mock stock definitions ──────────────────────────────────────

_STOCK_DEFS: list[dict[str, Any]] = [
    # 15 normal continuous stocks (SSE + SZSE)
    *[
        {
            "ts_code": f"{600000 + i:06d}.SH",
            "symbol": f"{600000 + i:06d}",
            "name": f"模拟沪市{i:02d}",
            "area": "上海",
            "industry": "制造业",
            "market": "主板",
            "exchange": "SSE",
            "list_status": "L",
            "list_date": "20200101",
            "delist_date": None,
        }
        for i in range(10)
    ],
    *[
        {
            "ts_code": f"{i:06d}.SZ",
            "symbol": f"{i:06d}",
            "name": f"模拟深市{i:02d}",
            "area": "深圳",
            "industry": "信息技术",
            "market": "主板",
            "exchange": "SZSE",
            "list_status": "L",
            "list_date": "20200101",
            "delist_date": None,
        }
        for i in range(1, 6)
    ],
    # Late-listed stock (listed after start_date 2024-03-15)
    {
        "ts_code": "600100.SH",
        "symbol": "600100",
        "name": "模拟晚上市",
        "area": "北京",
        "industry": "金融",
        "market": "主板",
        "exchange": "SSE",
        "list_status": "L",
        "list_date": "20240315",
        "delist_date": None,
    },
    # Delisted stock (delisted 2024-04-30)
    {
        "ts_code": "600200.SH",
        "symbol": "600200",
        "name": "模拟退市股",
        "area": "广州",
        "industry": "房地产",
        "market": "主板",
        "exchange": "SSE",
        "list_status": "D",
        "list_date": "20180601",
        "delist_date": "20240430",
    },
    # Stock with adj_factor change mid-period
    {
        "ts_code": "600300.SH",
        "symbol": "600300",
        "name": "模拟除权股",
        "area": "杭州",
        "industry": "消费",
        "market": "主板",
        "exchange": "SSE",
        "list_status": "L",
        "list_date": "20190101",
        "delist_date": None,
    },
    # Stock with some missing open/close (suspension proxy)
    {
        "ts_code": "600400.SH",
        "symbol": "600400",
        "name": "模拟停牌股",
        "area": "成都",
        "industry": "医药",
        "market": "主板",
        "exchange": "SSE",
        "list_status": "L",
        "list_date": "20200101",
        "delist_date": None,
    },
    # Stock missing daily_basic for some dates
    {
        "ts_code": "600500.SH",
        "symbol": "600500",
        "name": "模拟缺基本面",
        "area": "武汉",
        "industry": "材料",
        "market": "主板",
        "exchange": "SSE",
        "list_status": "L",
        "list_date": "20200101",
        "delist_date": None,
    },
    # ── Batch 1B boundary stocks ──────────────────────────────────────
    # IPO < 120 trading days (listed 2024-03-01, so at most ~80 trading days by 2024-06-30)
    {
        "ts_code": "600600.SH",
        "symbol": "600600",
        "name": "模拟新股IPO",
        "area": "南京",
        "industry": "新能源",
        "market": "主板",
        "exchange": "SSE",
        "list_status": "L",
        "list_date": "20240301",
        "delist_date": None,
    },
    # BSE (北交所) stock — should be excluded by default
    {
        "ts_code": "830001.BJ",
        "symbol": "830001",
        "name": "模拟北交所",
        "area": "北京",
        "industry": "科技",
        "market": "北交所",
        "exchange": "BSE",
        "list_status": "L",
        "list_date": "20200101",
        "delist_date": None,
    },
    # ST stock — has a risk_flags interval
    {
        "ts_code": "600700.SH",
        "symbol": "600700",
        "name": "模拟ST股",
        "area": "重庆",
        "industry": "农业",
        "market": "主板",
        "exchange": "SSE",
        "list_status": "L",
        "list_date": "20190601",
        "delist_date": None,
    },
    # ── Batch 4 boundary stocks ──────────────────────────────────────
    # Limit-up (一字涨停) stock — injected limit-up bars
    {
        "ts_code": "600800.SH",
        "symbol": "600800",
        "name": "模拟涨停股",
        "area": "深圳",
        "industry": "电子",
        "market": "主板",
        "exchange": "SSE",
        "list_status": "L",
        "list_date": "20200101",
        "delist_date": None,
    },
    # Limit-down (一字跌停) stock — injected limit-down bars
    {
        "ts_code": "600900.SH",
        "symbol": "600900",
        "name": "模拟跌停股",
        "area": "上海",
        "industry": "化工",
        "market": "主板",
        "exchange": "SSE",
        "list_status": "L",
        "list_date": "20200101",
        "delist_date": None,
    },
]


def _generate_trade_cal(start_date: str, end_date: str) -> pd.DataFrame:
    """Generate a realistic SSE trading calendar.

    Weekends (Sat/Sun) are non-trading.  A few national holidays are also
    marked non-trading for realism.
    """
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    # Extend calendar 30 days before and after for label offset headroom
    ext_start = start - timedelta(days=60)
    ext_end = end + timedelta(days=60)

    dates = pd.date_range(ext_start, ext_end, freq="D")
    cal = pd.DataFrame({"cal_date": dates.strftime("%Y%m%d")})
    cal["exchange"] = "SSE"

    # Mark weekdays as open
    cal["is_open"] = (dates.weekday < 5).astype(int)

    # Mark some well-known Chinese holidays as closed (simplified)
    known_holidays = {
        # 2024 holidays (simplified)
        "20240101", "20240210", "20240211", "20240212", "20240213",
        "20240214", "20240215", "20240216", "20240217",
        "20240404", "20240405", "20240406",
        "20240501", "20240502", "20240503", "20240504", "20240505",
        "20241001", "20241002", "20241003", "20241004", "20241005",
        "20241006", "20241007",
        # 2023 snippets
        "20230101", "20230102",
        "20230121", "20230122", "20230123", "20230124", "20230125",
        "20230126", "20230127",
    }
    cal.loc[cal["cal_date"].isin(known_holidays), "is_open"] = 0

    # Build pretrade_date
    trading_days = cal.loc[cal["is_open"] == 1, "cal_date"].tolist()
    pretrade_map: dict[str, str | None] = {}
    prev: str | None = None
    for d in sorted(cal["cal_date"]):
        if d in set(trading_days):
            pretrade_map[d] = prev
            prev = d
        else:
            pretrade_map[d] = prev
    cal["pretrade_date"] = cal["cal_date"].map(pretrade_map)

    return cal


def _generate_daily(
    stock_defs: list[dict],
    trade_cal: pd.DataFrame,
    start_date: str,
    end_date: str,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate synthetic daily OHLCV data."""
    trading_days = sorted(
        trade_cal.loc[trade_cal["is_open"] == 1, "cal_date"].tolist()
    )
    # Filter to requested range (with some padding for label offsets)
    pad_start = pd.Timestamp(start_date) - timedelta(days=90)
    pad_end = pd.Timestamp(end_date) + timedelta(days=30)
    trading_days = [
        d for d in trading_days
        if pad_start.strftime("%Y%m%d") <= d <= pad_end.strftime("%Y%m%d")
    ]

    rows = []
    for stock in stock_defs:
        ts_code = stock["ts_code"]
        list_date = stock["list_date"]
        delist_date = stock.get("delist_date")
        price = rng.uniform(8, 50)  # starting price

        for td in trading_days:
            # Respect listing / delisting
            if td < list_date:
                continue
            if delist_date and td > delist_date:
                continue

            # Suspension proxy for 600400.SH on specific dates
            if ts_code == "600400.SH" and td in {
                "20240311", "20240312", "20240313",  # suspension block
            }:
                continue

            # Simulate price movement
            ret = rng.normal(0, 0.03)
            close = round(price * (1 + ret), 2)
            open_ = round(price * (1 + rng.normal(0, 0.01)), 2)
            high = round(max(open_, close) * (1 + abs(rng.normal(0, 0.005))), 2)
            low = round(min(open_, close) * (1 - abs(rng.normal(0, 0.005))), 2)
            pre_close = round(price, 2)
            change = round(close - pre_close, 2)
            pct_chg = round(change / pre_close * 100, 4) if pre_close > 0 else 0

            row = {
                "ts_code": ts_code,
                "trade_date": td,
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "pre_close": pre_close,
                "change": change,
                "pct_chg": pct_chg,
                "vol": round(rng.uniform(5000, 500000), 2),
                "amount": round(rng.uniform(50000, 5000000), 2),
            }
            rows.append(row)
            price = close

    df = pd.DataFrame(rows)

    # Inject missing entry open: set open=NaN for 600400.SH on 20240315 (first day back after suspension)
    mask_open = (df["ts_code"] == "600400.SH") & (df["trade_date"] == "20240315")
    df.loc[mask_open, "open"] = np.nan

    # Inject missing exit close: set close=NaN for 600500.SH on 20240318
    mask_close = (df["ts_code"] == "600500.SH") & (df["trade_date"] == "20240318")
    df.loc[mask_close, "close"] = np.nan

    # ── Batch 4: inject limit-up bars for 600800.SH ──
    # On 20240401 & 20240402: one-tick limit-up (+10%)
    for lu_date in ["20240401", "20240402"]:
        mask_lu = (df["ts_code"] == "600800.SH") & (df["trade_date"] == lu_date)
        if mask_lu.any():
            pre = df.loc[mask_lu, "pre_close"].iloc[0]
            if not pd.isna(pre) and pre > 0:
                limit_price = round(pre * 1.1, 2)
                df.loc[mask_lu, "open"] = limit_price
                df.loc[mask_lu, "high"] = limit_price
                df.loc[mask_lu, "low"] = limit_price
                df.loc[mask_lu, "close"] = limit_price
                df.loc[mask_lu, "pct_chg"] = 10.0
                df.loc[mask_lu, "change"] = round(limit_price - pre, 2)

    # ── Batch 4: inject limit-down bars for 600900.SH ──
    # On 20240401 & 20240402: one-tick limit-down (-10%)
    for ld_date in ["20240401", "20240402"]:
        mask_ld = (df["ts_code"] == "600900.SH") & (df["trade_date"] == ld_date)
        if mask_ld.any():
            pre = df.loc[mask_ld, "pre_close"].iloc[0]
            if not pd.isna(pre) and pre > 0:
                limit_price = round(pre * 0.9, 2)
                df.loc[mask_ld, "open"] = limit_price
                df.loc[mask_ld, "high"] = limit_price
                df.loc[mask_ld, "low"] = limit_price
                df.loc[mask_ld, "close"] = limit_price
                df.loc[mask_ld, "pct_chg"] = -10.0
                df.loc[mask_ld, "change"] = round(limit_price - pre, 2)

    return df


def _generate_adj_factor(
    stock_defs: list[dict],
    trade_cal: pd.DataFrame,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Generate synthetic adj_factor data.

    Stock 600300.SH gets an adj_factor change mid-period (simulates ex-rights).
    """
    trading_days = sorted(
        trade_cal.loc[trade_cal["is_open"] == 1, "cal_date"].tolist()
    )
    pad_start = pd.Timestamp(start_date) - timedelta(days=90)
    pad_end = pd.Timestamp(end_date) + timedelta(days=30)
    trading_days = [
        d for d in trading_days
        if pad_start.strftime("%Y%m%d") <= d <= pad_end.strftime("%Y%m%d")
    ]

    rows = []
    for stock in stock_defs:
        ts_code = stock["ts_code"]
        list_date = stock["list_date"]
        delist_date = stock.get("delist_date")

        for td in trading_days:
            if td < list_date:
                continue
            if delist_date and td > delist_date:
                continue

            # Default adj_factor = 1.0
            af = 1.0
            if ts_code == "600300.SH" and td >= "20240401":
                af = 1.5  # ex-rights event on 2024-04-01
            rows.append({"ts_code": ts_code, "trade_date": td, "adj_factor": af})

    return pd.DataFrame(rows)


def _generate_daily_basic(
    stock_defs: list[dict],
    trade_cal: pd.DataFrame,
    start_date: str,
    end_date: str,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate synthetic daily_basic fundamentals."""
    trading_days = sorted(
        trade_cal.loc[trade_cal["is_open"] == 1, "cal_date"].tolist()
    )
    pad_start = pd.Timestamp(start_date) - timedelta(days=90)
    pad_end = pd.Timestamp(end_date) + timedelta(days=30)
    trading_days = [
        d for d in trading_days
        if pad_start.strftime("%Y%m%d") <= d <= pad_end.strftime("%Y%m%d")
    ]

    rows = []
    for stock in stock_defs:
        ts_code = stock["ts_code"]
        list_date = stock["list_date"]
        delist_date = stock.get("delist_date")

        for td in trading_days:
            if td < list_date:
                continue
            if delist_date and td > delist_date:
                continue

            # Inject daily_basic missing for 600500.SH in March 2024
            if ts_code == "600500.SH" and "20240301" <= td <= "20240310":
                continue

            total_share = round(rng.uniform(1e8, 1e10), 2)
            float_share = round(total_share * rng.uniform(0.3, 0.9), 2)
            free_share = round(float_share * rng.uniform(0.5, 1.0), 2)
            close_approx = rng.uniform(8, 50)
            total_mv = round(close_approx * total_share / 1e4, 2)
            circ_mv = round(close_approx * float_share / 1e4, 2)

            rows.append({
                "ts_code": ts_code,
                "trade_date": td,
                "turnover_rate": round(rng.uniform(0.1, 15), 4),
                "turnover_rate_f": round(rng.uniform(0.1, 15), 4),
                "volume_ratio": round(rng.uniform(0.3, 3.0), 4),
                "pe": round(rng.uniform(-50, 200), 4),
                "pe_ttm": round(rng.uniform(-50, 200), 4),
                "pb": round(rng.uniform(0.5, 20), 4),
                "ps": round(rng.uniform(0.5, 50), 4),
                "ps_ttm": round(rng.uniform(0.5, 50), 4),
                "total_share": total_share,
                "float_share": float_share,
                "free_share": free_share,
                "total_mv": total_mv,
                "circ_mv": circ_mv,
            })

    return pd.DataFrame(rows)


def _generate_risk_flags(stock_defs: list[dict]) -> pd.DataFrame:
    """Generate synthetic risk_flags (ST / *ST interval data).

    Currently generates one ST interval for 600700.SH.
    """
    rows = []
    for stock in stock_defs:
        if stock["ts_code"] == "600700.SH":
            rows.append({
                "ts_code": "600700.SH",
                "start_date": "20240201",
                "end_date": "20240430",
                "risk_type": "ST",
                "source": "synthetic",
            })
    return pd.DataFrame(rows)


def _generate_stock_basic(stock_defs: list[dict]) -> pd.DataFrame:
    """Build stock_basic DataFrame from definitions."""
    return pd.DataFrame(stock_defs)


# ── Public API ──────────────────────────────────────────────────────────


def generate_mock_data(
    output_dir: str | Path,
    start_date: str = "20240101",
    end_date: str = "20240630",
    seed: int = 42,
    stock_defs: list[dict] | None = None,
) -> dict[str, Path]:
    """Generate all mock/synthetic data files and save as parquet.

    Returns a dict mapping table name → parquet path.
    """
    rng = np.random.default_rng(seed)
    out = Path(output_dir)
    ensure_dir(out)

    defs = stock_defs if stock_defs is not None else _STOCK_DEFS

    logger.info(f"Generating synthetic data: {len(defs)} stocks, {start_date}–{end_date}, seed={seed}")
    logger.info("⚠️  data_source=synthetic — NOT real market data")

    # trade_cal
    trade_cal = _generate_trade_cal(start_date, end_date)
    tc_path = save_parquet(trade_cal, out / "trade_cal.parquet", source_label="synthetic")

    # stock_basic
    stock_basic = _generate_stock_basic(defs)
    sb_path = save_parquet(stock_basic, out / "stock_basic.parquet", source_label="synthetic")

    # daily
    daily = _generate_daily(defs, trade_cal, start_date, end_date, rng)
    d_path = save_parquet(daily, out / "daily.parquet", source_label="synthetic")

    # adj_factor
    adj = _generate_adj_factor(defs, trade_cal, start_date, end_date)
    a_path = save_parquet(adj, out / "adj_factor.parquet", source_label="synthetic")

    # daily_basic
    db = _generate_daily_basic(defs, trade_cal, start_date, end_date, rng)
    db_path = save_parquet(db, out / "daily_basic.parquet", source_label="synthetic")

    # risk_flags (Batch 1B)
    risk_flags = _generate_risk_flags(defs)
    rf_path = save_parquet(risk_flags, out / "risk_flags.parquet", source_label="synthetic")

    paths = {
        "trade_cal": tc_path,
        "stock_basic": sb_path,
        "daily": d_path,
        "adj_factor": a_path,
        "daily_basic": db_path,
        "risk_flags": rf_path,
    }

    # Write minimal data_snapshot.json
    _write_snapshot(out, paths, start_date, end_date, defs, trade_cal, daily)

    return paths


def _write_snapshot(
    out: Path,
    paths: dict[str, Path],
    start_date: str,
    end_date: str,
    defs: list[dict],
    trade_cal: pd.DataFrame,
    daily: pd.DataFrame,
) -> None:
    """Write a minimal data_snapshot.json."""
    trading_day_count = int(trade_cal["is_open"].sum())
    snapshot = {
        "generated_at": datetime.now().isoformat(),
        "data_source": "synthetic",
        "mode": "smoke",
        "start_date": start_date,
        "end_date": end_date,
        "stock_count": len(defs),
        "trading_day_count": trading_day_count,
        "is_synthetic": True,
        "data_quality_warnings": [
            "This is synthetic data — not suitable for real trading or investment advice.",
        ],
        "files": {
            name: {
                "path": str(p),
                "row_count": len(pd.read_parquet(p)),
            }
            for name, p in paths.items()
        },
    }
    snapshot_dir = out / "snapshots"
    ensure_dir(snapshot_dir)
    snap_path = snapshot_dir / "data_snapshot.json"
    with open(snap_path, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved data snapshot: {snap_path}")
