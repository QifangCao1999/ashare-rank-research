"""Feature pipeline — orchestrates feature computation and saves results.

Outputs:
  - features.parquet (ts_code, trade_date, feature_1, ..., feature_N)
  - feature_metadata.json
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from ashare_rank_research.features.base import FeatureMeta, prepare_adjusted_prices
from ashare_rank_research.features.price_volume import compute_price_volume_features
from ashare_rank_research.utils.io import ensure_dir, load_parquet, save_parquet
from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)


def run_feature_pipeline(
    daily: pd.DataFrame,
    adj_factor: pd.DataFrame,
    daily_basic: pd.DataFrame | None = None,
    stock_basic: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, list[FeatureMeta]]:
    """Run the full feature computation pipeline.

    Parameters
    ----------
    daily : DataFrame with OHLCV data.
    adj_factor : DataFrame with adj_factor.
    daily_basic : optional DataFrame with fundamentals.
    stock_basic : optional DataFrame for industry field.

    Returns
    -------
    (features_df, metadata_list)
    """
    # Step 1: Prepare adjusted prices
    merged = prepare_adjusted_prices(daily, adj_factor)

    # Step 2: Compute price/volume features
    features, metadata = compute_price_volume_features(merged, daily_basic)

    # Step 3: Optionally add industry from stock_basic (static, current caliber)
    if stock_basic is not None and "industry" in stock_basic.columns:
        industry_map = stock_basic.set_index("ts_code")["industry"]
        features["industry"] = features["ts_code"].map(industry_map)
        metadata.append(FeatureMeta(
            feature_name="industry",
            source_table="stock_basic",
            lookback_window=0,
            max_required_date_relative_to_T=0,
            requires_fit=False,
            historical_caliber_risk=True,  # ⚠️ Current caliber only
        ))
        logger.warning(
            "⚠️ 'industry' feature uses current caliber from stock_basic. "
            "Historical caliber risk — must be noted in reports."
        )

    # Verify no forward_return leaked in
    forbidden = {"forward_return_1o_5c", "label_quantile", "label_rank_pct"}
    leaked = forbidden & set(features.columns)
    if leaked:
        raise ValueError(
            f"P0 VIOLATION: Forward return / label columns found in features: {leaked}"
        )

    return features, metadata


def save_feature_metadata(
    metadata: list[FeatureMeta],
    output_dir: Path,
    filename: str = "feature_metadata.json",
) -> Path:
    """Save feature metadata to JSON."""
    ensure_dir(output_dir)
    out_path = output_dir / filename
    data = [asdict(m) for m in metadata]
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved feature metadata: {len(data)} features → {out_path}")
    return out_path


def get_feature_columns(metadata: list[FeatureMeta]) -> list[str]:
    """Extract numeric feature column names (exclude 'industry' category)."""
    return [m.feature_name for m in metadata if m.feature_name != "industry"]
