"""Tushare data downloader — small-sample smoke download for real data.

Downloads core tables from Tushare Pro API and saves as parquet.
Supports rate limiting, retries, and error recording.

Token is read ONLY from TUSHARE_TOKEN environment variable.
Token MUST NOT appear in logs, reports, tests, or git.

Tables downloaded:
  - trade_cal      (SSE exchange calendar)
  - stock_basic    (all A-share stocks)
  - daily          (daily OHLCV for selected stocks)
  - adj_factor     (adjustment factors)
  - daily_basic    (PE/PB/MV etc.)

⚠️ No risk_flags table from Tushare in this version.
    risk_flags will be empty — ST filter will warn_and_disable.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ashare_rank_research.data.tushare_client import get_tushare_token
from ashare_rank_research.utils.io import ensure_dir, save_parquet
from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)

# Rate limit: conservative 1 request per 300ms (covers 200/min Tushare limit)
_RATE_LIMIT_SLEEP = 0.35
# Max retries per API call
_MAX_RETRIES = 3


class TushareDownloadError(Exception):
    """Raised when Tushare download fails after retries."""


def _init_tushare_api(token: str):
    """Initialize Tushare pro API. Token is NOT logged."""
    import tushare as ts
    pro = ts.pro_api(token)
    return pro


def _call_api(pro, api_name: str, **kwargs) -> pd.DataFrame:
    """Call a Tushare API with retries and rate limiting.

    Token is never printed. Only api_name and params are logged.
    """
    safe_kwargs = {k: v for k, v in kwargs.items()}
    logger.info(f"Tushare API call: {api_name}({safe_kwargs})")

    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            time.sleep(_RATE_LIMIT_SLEEP)
            func = getattr(pro, api_name)
            df = func(**kwargs)
            if df is not None and len(df) > 0:
                logger.info(f"  → {api_name}: {len(df)} rows")
                return df
            elif df is not None and len(df) == 0:
                logger.warning(f"  → {api_name}: 0 rows (empty result)")
                return df
            else:
                logger.warning(f"  → {api_name}: None result, attempt {attempt}/{_MAX_RETRIES}")
        except Exception as e:
            logger.warning(f"  → {api_name} failed (attempt {attempt}/{_MAX_RETRIES}): {e}")
            if attempt < _MAX_RETRIES:
                time.sleep(1.0 * attempt)  # backoff

    raise TushareDownloadError(f"API {api_name} failed after {_MAX_RETRIES} retries")


def _download_trade_cal(
    pro, start_date: str, end_date: str,
) -> pd.DataFrame:
    """Download trading calendar for SSE."""
    df = _call_api(
        pro, "trade_cal",
        exchange="SSE",
        start_date=start_date,
        end_date=end_date,
        fields="exchange,cal_date,is_open,pretrade_date",
    )
    return df


def _download_stock_basic(pro) -> pd.DataFrame:
    """Download stock basic info (all A-shares, L/D/P status)."""
    frames = []
    for status in ["L", "D", "P"]:
        df = _call_api(
            pro, "stock_basic",
            exchange="",
            list_status=status,
            fields="ts_code,symbol,name,area,industry,market,exchange,list_status,list_date,delist_date",
        )
        if df is not None and len(df) > 0:
            frames.append(df)

    if not frames:
        raise TushareDownloadError("stock_basic returned no data for any status")

    result = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["ts_code"])
    logger.info(f"stock_basic total: {len(result)} stocks")
    return result


def _download_daily_for_stocks(
    pro,
    ts_codes: list[str],
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Download daily OHLCV for a list of stocks."""
    frames = []
    for i, code in enumerate(ts_codes):
        try:
            df = _call_api(
                pro, "daily",
                ts_code=code,
                start_date=start_date,
                end_date=end_date,
            )
            if df is not None and len(df) > 0:
                frames.append(df)
        except TushareDownloadError:
            logger.error(f"Failed to download daily for {code}, skipping")

        # Log progress every 10 stocks
        if (i + 1) % 10 == 0:
            logger.info(f"  daily progress: {i+1}/{len(ts_codes)} stocks")

    if not frames:
        raise TushareDownloadError("daily download returned no data")

    result = pd.concat(frames, ignore_index=True)
    logger.info(f"daily total: {len(result)} rows for {result['ts_code'].nunique()} stocks")
    return result


def _download_adj_factor_for_stocks(
    pro,
    ts_codes: list[str],
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Download adj_factor for a list of stocks."""
    frames = []
    for i, code in enumerate(ts_codes):
        try:
            df = _call_api(
                pro, "adj_factor",
                ts_code=code,
                start_date=start_date,
                end_date=end_date,
            )
            if df is not None and len(df) > 0:
                frames.append(df)
        except TushareDownloadError:
            logger.error(f"Failed to download adj_factor for {code}, skipping")

        if (i + 1) % 10 == 0:
            logger.info(f"  adj_factor progress: {i+1}/{len(ts_codes)} stocks")

    if not frames:
        raise TushareDownloadError("adj_factor download returned no data")

    result = pd.concat(frames, ignore_index=True)
    logger.info(f"adj_factor total: {len(result)} rows")
    return result


def _download_daily_basic_for_stocks(
    pro,
    ts_codes: list[str],
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Download daily_basic for a list of stocks."""
    frames = []
    for i, code in enumerate(ts_codes):
        try:
            df = _call_api(
                pro, "daily_basic",
                ts_code=code,
                start_date=start_date,
                end_date=end_date,
                fields=(
                    "ts_code,trade_date,turnover_rate,turnover_rate_f,volume_ratio,"
                    "pe,pe_ttm,pb,ps,ps_ttm,total_share,float_share,free_share,total_mv,circ_mv"
                ),
            )
            if df is not None and len(df) > 0:
                frames.append(df)
        except TushareDownloadError:
            logger.error(f"Failed to download daily_basic for {code}, skipping")

        if (i + 1) % 10 == 0:
            logger.info(f"  daily_basic progress: {i+1}/{len(ts_codes)} stocks")

    if not frames:
        raise TushareDownloadError("daily_basic download returned no data")

    result = pd.concat(frames, ignore_index=True)
    logger.info(f"daily_basic total: {len(result)} rows")
    return result


def _select_smoke_stocks(
    stock_basic: pd.DataFrame,
    cfg: dict[str, Any],
) -> list[str]:
    """Select a small set of stocks for real_smoke mode.

    Strategy: pick from SSE/SZSE, listed, non-BSE, diverse industries.
    Configurable via cfg['real_smoke']['num_stocks'] (default 30).
    """
    num = cfg.get("real_smoke", {}).get("num_stocks", 30)
    seed = cfg.get("real_smoke", {}).get("random_seed", 42)

    # Filter: SSE/SZSE, currently listed (L)
    mask = (
        stock_basic["exchange"].isin(["SSE", "SZSE"]) &
        (stock_basic["list_status"] == "L")
    )
    candidates = stock_basic[mask].copy()

    if len(candidates) == 0:
        raise ValueError("No SSE/SZSE listed stocks found in stock_basic")

    # Prefer stocks with industry info for diversity
    if "industry" in candidates.columns and candidates["industry"].notna().any():
        # Sample from each industry to get diversity
        candidates = candidates.sort_values("ts_code")
        with_industry = candidates.dropna(subset=["industry"])
        n_industries = with_industry["industry"].nunique()
        per_industry = max(1, num // max(n_industries, 1))
        sampled = with_industry.groupby("industry", group_keys=False).apply(
            lambda g: g.sample(min(len(g), per_industry), random_state=seed),
            include_groups=False,
        )
        # Re-attach the groupby columns
        sampled = with_industry.loc[sampled.index]
        if len(sampled) >= num:
            result = sampled.sample(num, random_state=seed)["ts_code"].tolist()
        else:
            # Not enough from diversity sampling, top up
            remaining = candidates[~candidates["ts_code"].isin(sampled["ts_code"])]
            extra = remaining.sample(min(len(remaining), num - len(sampled)), random_state=seed)
            result = pd.concat([sampled, extra])["ts_code"].tolist()[:num]
    else:
        result = candidates.sample(min(len(candidates), num), random_state=seed)["ts_code"].tolist()

    logger.info(f"Selected {len(result)} stocks for real_smoke")
    return result


def download_real_data(
    cfg: dict[str, Any],
    output_dir: Path,
) -> dict[str, Path]:
    """Download real Tushare data for smoke testing.

    Steps:
      1. Check TUSHARE_TOKEN.
      2. Download trade_cal.
      3. Download stock_basic.
      4. Select smoke stocks.
      5. Download daily, adj_factor, daily_basic.
      6. Create empty risk_flags (no reliable Tushare source).
      7. Save all as parquet.

    Returns dict of table_name → parquet_path.

    Raises TushareDownloadError if token missing or download fails.
    """
    token = get_tushare_token()
    allow_fallback = cfg.get("data_source", {}).get("allow_synthetic_fallback", True)

    if token is None:
        if not allow_fallback:
            raise TushareDownloadError(
                "TUSHARE_TOKEN not set and allow_synthetic_fallback=false. "
                "Cannot proceed without real data. Set TUSHARE_TOKEN or enable fallback."
            )
        else:
            raise TushareDownloadError(
                "TUSHARE_TOKEN not set. Set the environment variable or use mock data."
            )

    pro = _init_tushare_api(token)
    ensure_dir(output_dir)

    start_date = cfg["start_date"].replace("-", "")
    end_date = cfg["end_date"].replace("-", "")

    paths: dict[str, Path] = {}
    download_log: list[dict] = []

    try:
        # 1. Trade calendar
        logger.info("Downloading trade_cal...")
        trade_cal = _download_trade_cal(pro, start_date, end_date)
        paths["trade_cal"] = save_parquet(trade_cal, output_dir / "trade_cal.parquet", source_label="tushare")
        download_log.append({"table": "trade_cal", "rows": len(trade_cal), "status": "ok"})

        # 2. Stock basic
        logger.info("Downloading stock_basic...")
        stock_basic = _download_stock_basic(pro)
        paths["stock_basic"] = save_parquet(stock_basic, output_dir / "stock_basic.parquet", source_label="tushare")
        download_log.append({"table": "stock_basic", "rows": len(stock_basic), "status": "ok"})

        # 3. Select stocks
        ts_codes = _select_smoke_stocks(stock_basic, cfg)
        logger.info(f"Smoke stock pool: {len(ts_codes)} stocks")

        # 4. Daily
        logger.info("Downloading daily...")
        daily = _download_daily_for_stocks(pro, ts_codes, start_date, end_date)
        paths["daily"] = save_parquet(daily, output_dir / "daily.parquet", source_label="tushare")
        download_log.append({"table": "daily", "rows": len(daily), "status": "ok"})

        # 5. Adj factor
        logger.info("Downloading adj_factor...")
        adj_factor = _download_adj_factor_for_stocks(pro, ts_codes, start_date, end_date)
        paths["adj_factor"] = save_parquet(adj_factor, output_dir / "adj_factor.parquet", source_label="tushare")
        download_log.append({"table": "adj_factor", "rows": len(adj_factor), "status": "ok"})

        # 6. Daily basic
        logger.info("Downloading daily_basic...")
        daily_basic = _download_daily_basic_for_stocks(pro, ts_codes, start_date, end_date)
        paths["daily_basic"] = save_parquet(daily_basic, output_dir / "daily_basic.parquet", source_label="tushare")
        download_log.append({"table": "daily_basic", "rows": len(daily_basic), "status": "ok"})

        # 7. Empty risk_flags (no reliable Tushare source for historical ST intervals)
        risk_flags = pd.DataFrame(columns=["ts_code", "start_date", "end_date", "risk_type", "source"])
        paths["risk_flags"] = save_parquet(risk_flags, output_dir / "risk_flags.parquet", source_label="tushare")
        download_log.append({"table": "risk_flags", "rows": 0, "status": "empty_no_source"})
        logger.warning("risk_flags: empty — no reliable Tushare source for historical ST intervals. "
                       "ST filter will warn_and_disable.")

    except TushareDownloadError:
        raise
    except Exception as e:
        raise TushareDownloadError(f"Unexpected error during download: {e}") from e

    # Save download manifest
    import json
    manifest = {
        "download_time": datetime.now(timezone.utc).isoformat(),
        "data_source": "tushare",
        "start_date": start_date,
        "end_date": end_date,
        "num_stocks_requested": len(ts_codes),
        "ts_codes": ts_codes,
        "tables": download_log,
    }
    manifest_path = output_dir / "download_manifest.json"
    ensure_dir(manifest_path.parent)
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    logger.info(f"Download manifest saved: {manifest_path}")

    return paths
