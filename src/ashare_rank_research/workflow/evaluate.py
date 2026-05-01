"""Evaluate workflow — run full evaluation on all splits and compile results."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ashare_rank_research.evaluation.rank_report import evaluate_split
from ashare_rank_research.utils.io import load_parquet
from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)


def run_evaluation(
    train_result: dict[str, Any],
    cfg: dict[str, Any],
    project_root: Path,
) -> dict[str, Any]:
    """Run evaluation on train, valid, test predictions.

    Parameters
    ----------
    train_result : dict from workflow.train.run_training()
    cfg : merged config dict
    project_root : project root Path

    Returns
    -------
    Dict with {train,valid,test}_metrics, model_params, feature_importance.
    """
    model = train_result["model"]
    predictions = train_result["predictions"]
    feature_cols = train_result["feature_cols"]

    labels_dir = project_root / "data" / "labels"
    labels_df = load_parquet(labels_dir / "ranking_labels.parquet")

    num_quantiles = cfg.get("labels", {}).get("num_quantiles", 5)
    ndcg_k = cfg.get("evaluation", {}).get("ndcg_k", 10)
    precision_top_pct = cfg.get("evaluation", {}).get("precision_top_pct", 0.1)

    results: dict[str, Any] = {}

    for split_name in ["train", "valid", "test"]:
        preds = predictions.get(split_name)
        if preds is None or len(preds) == 0:
            logger.warning(f"No predictions for {split_name}, skipping.")
            results[f"{split_name}_metrics"] = None
            continue

        split_labels = labels_df[
            labels_df["trade_date"].isin(preds["trade_date"].unique())
        ]

        metrics = evaluate_split(
            preds, split_labels, split_name,
            num_quantiles=num_quantiles,
            ndcg_k=ndcg_k,
            precision_top_pct=precision_top_pct,
        )
        results[f"{split_name}_metrics"] = metrics

    # Model params and feature importance
    results["model_params"] = model.get_params()

    fi = model.get_feature_importance()
    if fi is not None:
        results["feature_importance"] = fi.to_dict(orient="records")
    else:
        results["feature_importance"] = None

    return results
