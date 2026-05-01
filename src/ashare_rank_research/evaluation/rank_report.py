"""Generate a complete evaluation report for a ranking experiment.

Collects all evaluation metrics into a structured dict suitable for
metrics.json and report.md generation.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from ashare_rank_research.evaluation.ic import daily_rank_ic, ic_summary
from ashare_rank_research.evaluation.metrics import (
    group_returns,
    per_year_metrics,
    precision_at_top_k,
)
from ashare_rank_research.evaluation.ndcg import daily_ndcg, ndcg_summary
from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)


def evaluate_split(
    predictions: pd.DataFrame,
    labels: pd.DataFrame,
    split_name: str,
    num_quantiles: int = 5,
    ndcg_k: int = 10,
    precision_top_pct: float = 0.1,
) -> dict[str, Any]:
    """Run full evaluation on a single split (train/valid/test).

    Parameters
    ----------
    predictions : DataFrame with (trade_date, ts_code, score, model_name).
    labels : DataFrame with label_quantile, forward_return_1o_5c, etc.
    split_name : "train", "valid", or "test".

    Returns
    -------
    Dict with all metric results for this split.
    """
    logger.info(f"Evaluating split: {split_name} ({len(predictions)} predictions)")

    # 1. Daily RankIC
    ic_df = daily_rank_ic(predictions, labels)
    ic_stats = ic_summary(ic_df)

    # 2. NDCG@K
    ndcg_df = daily_ndcg(predictions, labels, k=ndcg_k)
    ndcg_stats = ndcg_summary(ndcg_df)

    # 3. Group returns
    grp_ret = group_returns(predictions, labels, num_quantiles=num_quantiles)

    # 4. Precision@TopK
    prec = precision_at_top_k(
        predictions, labels,
        top_pct=precision_top_pct,
        num_quantiles=num_quantiles,
    )

    # 5. Per-year breakdown
    yearly = per_year_metrics(
        ic_df, predictions, labels,
        num_quantiles=num_quantiles,
    )

    return {
        "split": split_name,
        "n_predictions": len(predictions),
        "ic": ic_stats,
        "ic_daily": ic_df.to_dict(orient="records"),
        "ndcg": ndcg_stats,
        "ndcg_k": ndcg_k,
        "group_returns": grp_ret,
        "precision_at_top": prec,
        "per_year": yearly,
    }


def full_evaluation(
    model: Any,
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    feature_cols: list[str],
    num_quantiles: int = 5,
    ndcg_k: int = 10,
) -> dict[str, Any]:
    """Run evaluation on all three splits.

    Returns
    -------
    Dict with train_metrics, valid_metrics, test_metrics, and model info.
    """
    results: dict[str, Any] = {}

    for split_name, df in [("train", train_df), ("valid", valid_df), ("test", test_df)]:
        if len(df) == 0:
            logger.warning(f"Split {split_name} is empty, skipping evaluation.")
            results[f"{split_name}_metrics"] = None
            continue

        preds = model.predict(df, feature_cols)
        split_labels = labels_df[
            labels_df["trade_date"].isin(df["trade_date"].unique())
        ]
        metrics = evaluate_split(
            preds, split_labels, split_name,
            num_quantiles=num_quantiles, ndcg_k=ndcg_k,
        )
        results[f"{split_name}_metrics"] = metrics

    results["model_params"] = model.get_params()

    fi = model.get_feature_importance()
    if fi is not None:
        results["feature_importance"] = fi.to_dict(orient="records")
    else:
        results["feature_importance"] = None

    return results
