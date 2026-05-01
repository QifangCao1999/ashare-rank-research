"""Price & volume features — daily cross-sectional.

Features implemented (Prompt Ch.14):
  1. Momentum: ret_1d, ret_3d, ret_5d, ret_10d, ret_20d, ret_60d
  2. Reversal: short_reversal_1d, short_reversal_5d
  3. Volatility: realized_vol_5d, realized_vol_10d, realized_vol_20d
  4. Volume/Liquidity: volume_z_20d, amount_z_20d, turnover_rate,
     turnover_rate_5d_mean, turnover_rate_20d_mean, log_amount,
     log_total_mv, log_circ_mv
  5. Price shape: close_to_open, high_low_range, close_to_high,
     close_to_low, ma5_ratio, ma10_ratio, ma20_ratio, ma60_ratio
  6. Valuation: pb, pe_ttm, ps_ttm

ALL rolling uses center=False, lookback-only data (≤ T).
forward_return_1o_5c NEVER appears here.

Adjusted prices are used for momentum, reversal, volatility, and MA ratios.
Volume/amount/turnover/valuation use original caliber from daily/daily_basic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ashare_rank_research.features.base import FeatureMeta, safe_rolling
from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)


def compute_price_volume_features(
    merged: pd.DataFrame,
    daily_basic: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, list[FeatureMeta]]:
    """Compute all price/volume features for each (ts_code, trade_date).

    Parameters
    ----------
    merged : pd.DataFrame
        Output of ``prepare_adjusted_prices``: must have columns
        ts_code, trade_date, adjusted_close, adjusted_open, adjusted_high,
        adjusted_low, open, high, low, close, vol, amount, adj_factor.
    daily_basic : pd.DataFrame, optional
        Daily basic fundamentals with turnover_rate, pe_ttm, pb, ps_ttm,
        total_mv, circ_mv. If None, valuation and some liquidity features
        will be NaN.

    Returns
    -------
    (features_df, metadata)
        features_df has columns: ts_code, trade_date, + all feature columns.
        metadata is a list of FeatureMeta.
    """
    metadata: list[FeatureMeta] = []

    # Sort for rolling
    df = merged.sort_values(["ts_code", "trade_date"]).copy()

    # Merge daily_basic if available
    if daily_basic is not None:
        basic_cols = ["ts_code", "trade_date"]
        for col in ["turnover_rate", "pe_ttm", "pb", "ps_ttm", "total_mv", "circ_mv", "turnover_rate_f"]:
            if col in daily_basic.columns:
                basic_cols.append(col)
        db = daily_basic[basic_cols].copy()
        df = df.merge(db, on=["ts_code", "trade_date"], how="left")

    # ── Per-stock rolling features ──────────────────────────────────
    # Group by ts_code for time-series rolling
    grouped = df.groupby("ts_code", sort=False)

    # --- 1. Momentum (adjusted close returns) ---
    adj_close = df["adjusted_close"]
    for w in [1, 3, 5, 10, 20, 60]:
        col = f"ret_{w}d"
        df[col] = grouped["adjusted_close"].pct_change(periods=w)
        metadata.append(FeatureMeta(
            feature_name=col, source_table="daily+adj_factor",
            lookback_window=w, max_required_date_relative_to_T=0,
            requires_fit=False, historical_caliber_risk=False,
        ))

    # --- 2. Reversal ---
    # short_reversal_1d = -ret_1d (negative recent return → reversal signal)
    df["short_reversal_1d"] = -df["ret_1d"]
    metadata.append(FeatureMeta(
        feature_name="short_reversal_1d", source_table="daily+adj_factor",
        lookback_window=1, max_required_date_relative_to_T=0,
        requires_fit=False, historical_caliber_risk=False,
    ))
    df["short_reversal_5d"] = -df["ret_5d"]
    metadata.append(FeatureMeta(
        feature_name="short_reversal_5d", source_table="daily+adj_factor",
        lookback_window=5, max_required_date_relative_to_T=0,
        requires_fit=False, historical_caliber_risk=False,
    ))

    # --- 3. Volatility (realized vol = std of daily adjusted returns) ---
    daily_ret = grouped["adjusted_close"].pct_change(periods=1)
    for w in [5, 10, 20]:
        col = f"realized_vol_{w}d"
        df[col] = daily_ret.groupby(df["ts_code"]).transform(
            lambda x: safe_rolling(x, window=w, func="std")
        )
        metadata.append(FeatureMeta(
            feature_name=col, source_table="daily+adj_factor",
            lookback_window=w, max_required_date_relative_to_T=0,
            requires_fit=False, historical_caliber_risk=False,
        ))

    # --- 4. Volume and liquidity ---
    # volume_z_20d: volume z-score over 20d window
    for raw_col, feat_prefix in [("vol", "volume"), ("amount", "amount")]:
        z_col = f"{feat_prefix}_z_20d"
        mean_20 = grouped[raw_col].transform(lambda x: safe_rolling(x, 20, "mean"))
        std_20 = grouped[raw_col].transform(lambda x: safe_rolling(x, 20, "std"))
        df[z_col] = (df[raw_col] - mean_20) / std_20.replace(0, np.nan)
        metadata.append(FeatureMeta(
            feature_name=z_col, source_table="daily",
            lookback_window=20, max_required_date_relative_to_T=0,
            requires_fit=False, historical_caliber_risk=False,
        ))

    # turnover_rate (point-in-time from daily_basic)
    if "turnover_rate" in df.columns:
        metadata.append(FeatureMeta(
            feature_name="turnover_rate", source_table="daily_basic",
            lookback_window=0, max_required_date_relative_to_T=0,
            requires_fit=False, historical_caliber_risk=False,
        ))
        # turnover_rate rolling means
        for w, suffix in [(5, "5d_mean"), (20, "20d_mean")]:
            col = f"turnover_rate_{suffix}"
            df[col] = grouped["turnover_rate"].transform(
                lambda x: safe_rolling(x, w, "mean")
            )
            metadata.append(FeatureMeta(
                feature_name=col, source_table="daily_basic",
                lookback_window=w, max_required_date_relative_to_T=0,
                requires_fit=False, historical_caliber_risk=False,
            ))
    else:
        for col in ["turnover_rate", "turnover_rate_5d_mean", "turnover_rate_20d_mean"]:
            df[col] = np.nan

    # log_amount
    df["log_amount"] = np.log1p(df["amount"].clip(lower=0))
    metadata.append(FeatureMeta(
        feature_name="log_amount", source_table="daily",
        lookback_window=0, max_required_date_relative_to_T=0,
        requires_fit=False, historical_caliber_risk=False,
    ))

    # log_total_mv, log_circ_mv
    for mv_col in ["total_mv", "circ_mv"]:
        log_col = f"log_{mv_col}"
        if mv_col in df.columns:
            df[log_col] = np.log1p(df[mv_col].clip(lower=0))
        else:
            df[log_col] = np.nan
        metadata.append(FeatureMeta(
            feature_name=log_col, source_table="daily_basic",
            lookback_window=0, max_required_date_relative_to_T=0,
            requires_fit=False, historical_caliber_risk=False,
        ))

    # --- 5. Price shape ---
    # close_to_open = (close - open) / open
    df["close_to_open"] = (df["close"] - df["open"]) / df["open"].replace(0, np.nan)
    metadata.append(FeatureMeta(
        feature_name="close_to_open", source_table="daily",
        lookback_window=0, max_required_date_relative_to_T=0,
        requires_fit=False, historical_caliber_risk=False,
    ))

    # high_low_range = (high - low) / low
    df["high_low_range"] = (df["high"] - df["low"]) / df["low"].replace(0, np.nan)
    metadata.append(FeatureMeta(
        feature_name="high_low_range", source_table="daily",
        lookback_window=0, max_required_date_relative_to_T=0,
        requires_fit=False, historical_caliber_risk=False,
    ))

    # close_to_high = (close - high) / high
    df["close_to_high"] = (df["close"] - df["high"]) / df["high"].replace(0, np.nan)
    metadata.append(FeatureMeta(
        feature_name="close_to_high", source_table="daily",
        lookback_window=0, max_required_date_relative_to_T=0,
        requires_fit=False, historical_caliber_risk=False,
    ))

    # close_to_low = (close - low) / low
    df["close_to_low"] = (df["close"] - df["low"]) / df["low"].replace(0, np.nan)
    metadata.append(FeatureMeta(
        feature_name="close_to_low", source_table="daily",
        lookback_window=0, max_required_date_relative_to_T=0,
        requires_fit=False, historical_caliber_risk=False,
    ))

    # MA ratios: adjusted_close / MA_N - 1
    for w in [5, 10, 20, 60]:
        col = f"ma{w}_ratio"
        ma = grouped["adjusted_close"].transform(
            lambda x: safe_rolling(x, w, "mean")
        )
        df[col] = df["adjusted_close"] / ma.replace(0, np.nan) - 1
        metadata.append(FeatureMeta(
            feature_name=col, source_table="daily+adj_factor",
            lookback_window=w, max_required_date_relative_to_T=0,
            requires_fit=False, historical_caliber_risk=False,
        ))

    # --- 6. Valuation (from daily_basic, original caliber) ---
    for val_col in ["pb", "pe_ttm", "ps_ttm"]:
        if val_col not in df.columns:
            df[val_col] = np.nan
        metadata.append(FeatureMeta(
            feature_name=val_col, source_table="daily_basic",
            lookback_window=0, max_required_date_relative_to_T=0,
            requires_fit=False, historical_caliber_risk=False,
        ))

    # ── Collect feature columns ─────────────────────────────────────
    feature_names = [m.feature_name for m in metadata]
    out_cols = ["ts_code", "trade_date"] + feature_names
    result = df[out_cols].copy()

    logger.info(f"Computed {len(feature_names)} price/volume features for "
                f"{result['ts_code'].nunique()} stocks, "
                f"{result['trade_date'].nunique()} dates.")

    return result, metadata
