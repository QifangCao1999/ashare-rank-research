"""Training workflow — load dataset, select model, fit, predict, save.

Orchestrates:
  1. Load train/valid/test splits.
  2. Determine model type (lgbm_ranker, classifier_fallback, baselines).
  3. Fit on train, validate on valid.
  4. Predict on all splits.
  5. Return predictions and model object.

forward_return_1o_5c is EXCLUDED from feature columns.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from ashare_rank_research.utils.io import load_parquet
from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)


def _get_feature_cols(dataset_dir: Path) -> list[str]:
    """Load feature column names from feature_metadata.json."""
    meta_path = dataset_dir.parent.parent / "features" / "feature_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"feature_metadata.json not found: {meta_path}")
    with open(meta_path) as f:
        meta = json.load(f)
    if isinstance(meta, list):
        return [m["feature_name"] if isinstance(m, dict) else m.feature_name for m in meta]
    elif isinstance(meta, dict) and "features" in meta:
        return [m["feature_name"] if isinstance(m, dict) else m for m in meta["features"]]
    raise ValueError(f"Unknown feature_metadata format: {type(meta)}")


def _select_model(model_cfg: dict[str, Any]) -> Any:
    """Instantiate the configured model.

    Priority:
      1. lgbm_ranker if LightGBM is available.
      2. classifier_fallback if LightGBM unavailable.
      3. naive_baseline / factor_baseline for sanity check.
    """
    model_name = model_cfg.get("name", "lgbm_ranker")

    if model_name == "lgbm_ranker":
        try:
            importlib.import_module("lightgbm")
            from ashare_rank_research.models.lgbm_ranker import LGBMRankerModel
            params = model_cfg.get("lgbm_params", {})
            return LGBMRankerModel(
                params=params,
                min_group_size=model_cfg.get("min_group_size", 3),
                label_col=model_cfg.get("label_col", "label_quantile"),
            )
        except ImportError:
            logger.warning("LightGBM not available. Falling back to classifier.")
            model_name = "classifier_fallback"

    if model_name == "classifier_fallback":
        from ashare_rank_research.models.classifier import ClassifierFallback
        params = model_cfg.get("classifier_params", {})
        return ClassifierFallback(
            params=params,
            label_col=model_cfg.get("label_col", "label_quantile"),
            num_quantiles=model_cfg.get("num_quantiles", 5),
        )

    if model_name == "factor_baseline":
        from ashare_rank_research.models.baseline import FactorBaseline
        weights = model_cfg.get("factor_weights", None)
        return FactorBaseline(weights=weights)

    if model_name == "naive_baseline":
        from ashare_rank_research.models.baseline import NaiveBaseline
        return NaiveBaseline(
            mode=model_cfg.get("naive_mode", "random"),
            seed=model_cfg.get("random_seed", 42),
        )

    raise ValueError(f"Unknown model name: {model_name}")


def run_training(
    cfg: dict[str, Any],
    project_root: Path,
) -> dict[str, Any]:
    """Execute training workflow.

    Returns dict with:
      - model: fitted model object
      - predictions: {train, valid, test} DataFrames
      - feature_cols: list of feature column names
      - model_name: str
    """
    dataset_dir = project_root / "data" / "processed" / "dataset"

    # 1. Load splits
    train_df = load_parquet(dataset_dir / "train.parquet")
    valid_df = load_parquet(dataset_dir / "valid.parquet")
    test_df = load_parquet(dataset_dir / "test.parquet")

    logger.info(f"Loaded splits: train={len(train_df)}, valid={len(valid_df)}, test={len(test_df)}")

    # 2. Get feature columns
    feature_cols = _get_feature_cols(dataset_dir)
    # Filter to columns that actually exist in the data
    feature_cols = [c for c in feature_cols if c in train_df.columns]
    logger.info(f"Using {len(feature_cols)} feature columns.")

    # 3. Select and fit model
    model_cfg = cfg.get("model", {})
    model = _select_model(model_cfg)
    model_name = model.MODEL_NAME

    logger.info(f"Training model: {model_name}")
    model.fit(train_df, feature_cols, valid_df=valid_df)

    # 4. Predict on all splits
    predictions = {}
    for split_name, df in [("train", train_df), ("valid", valid_df), ("test", test_df)]:
        preds = model.predict(df, feature_cols)
        predictions[split_name] = preds
        logger.info(f"Predicted {split_name}: {len(preds)} rows.")

    return {
        "model": model,
        "predictions": predictions,
        "feature_cols": feature_cols,
        "model_name": model_name,
        "train_df": train_df,
        "valid_df": valid_df,
        "test_df": test_df,
    }
