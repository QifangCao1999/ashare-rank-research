"""Baseline models for sanity-checking ranking quality.

Two baselines:
  1. NaiveBaseline — random score or fixed-feature single-column ranking.
  2. FactorBaseline — simple multi-factor weighted score.

Both output ``score`` per (trade_date, ts_code) for cross-sectional ranking.
They do NOT output "predicted return".
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)


# ------------------------------------------------------------------
# Protocol: every model exposes fit(), predict(), and metadata.
# ------------------------------------------------------------------

class NaiveBaseline:
    """Random or single-factor baseline.

    Modes:
      - "random": uniformly random score.
      - "market_cap": rank by log_total_mv (descending = big-cap first).
      - "liquidity": rank by log_amount.
    """

    MODEL_NAME = "naive_baseline"

    def __init__(self, mode: str = "random", seed: int = 42) -> None:
        self.mode = mode
        self.seed = seed

    def fit(self, train_df: pd.DataFrame, feature_cols: list[str], **kw: Any) -> None:
        """NaiveBaseline has nothing to fit."""
        logger.info(f"NaiveBaseline(mode={self.mode}): no fitting required.")

    def predict(self, df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
        """Return DataFrame with (trade_date, ts_code, score)."""
        rng = np.random.default_rng(self.seed)
        out = df[["trade_date", "ts_code"]].copy()

        if self.mode == "random":
            out["score"] = rng.random(len(df))
        elif self.mode == "market_cap":
            if "log_total_mv" in df.columns:
                out["score"] = df["log_total_mv"].values
            else:
                logger.warning("log_total_mv not found; falling back to random.")
                out["score"] = rng.random(len(df))
        elif self.mode == "liquidity":
            if "log_amount" in df.columns:
                out["score"] = df["log_amount"].values
            else:
                logger.warning("log_amount not found; falling back to random.")
                out["score"] = rng.random(len(df))
        else:
            raise ValueError(f"Unknown naive baseline mode: {self.mode}")

        out["model_name"] = self.MODEL_NAME
        return out

    def get_params(self) -> dict[str, Any]:
        return {"model_name": self.MODEL_NAME, "mode": self.mode, "seed": self.seed}

    def get_feature_importance(self) -> pd.DataFrame | None:
        return None


class FactorBaseline:
    """Simple multi-factor weighted cross-sectional scoring.

    Default factors and weights (all use cross-sectional rank within each
    trade_date so scale differences don't matter):
      - ret_20d (momentum): +1
      - short_reversal_5d (reversal): -1
      - realized_vol_20d (low-vol): -1
      - turnover_rate (liquidity): -0.5
    """

    MODEL_NAME = "factor_baseline"

    DEFAULT_WEIGHTS: dict[str, float] = {
        "ret_20d": 1.0,
        "short_reversal_5d": -1.0,
        "realized_vol_20d": -1.0,
        "turnover_rate": -0.5,
    }

    def __init__(self, weights: dict[str, float] | None = None) -> None:
        self.weights = weights or dict(self.DEFAULT_WEIGHTS)

    def fit(self, train_df: pd.DataFrame, feature_cols: list[str], **kw: Any) -> None:
        """Factor baseline has nothing to fit (weights are predefined)."""
        available = [f for f in self.weights if f in train_df.columns]
        missing = [f for f in self.weights if f not in train_df.columns]
        if missing:
            logger.warning(f"FactorBaseline: missing factors {missing}, will skip them.")
        self._available_factors = available
        logger.info(f"FactorBaseline: using factors {available} with weights "
                     f"{[self.weights[f] for f in available]}")

    def predict(self, df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
        """Score = sum of weighted cross-sectional ranks per trade_date."""
        out = df[["trade_date", "ts_code"]].copy()
        score = np.zeros(len(df), dtype=np.float64)

        for factor in getattr(self, "_available_factors", list(self.weights.keys())):
            if factor not in df.columns:
                continue
            # Cross-sectional rank within each trade_date (0..1 range)
            cs_rank = df.groupby("trade_date")[factor].rank(pct=True, na_option="keep")
            weight = self.weights[factor]
            score += cs_rank.fillna(0.5).values * weight

        out["score"] = score
        out["model_name"] = self.MODEL_NAME
        return out

    def get_params(self) -> dict[str, Any]:
        return {
            "model_name": self.MODEL_NAME,
            "weights": self.weights,
            "available_factors": getattr(self, "_available_factors", []),
        }

    def get_feature_importance(self) -> pd.DataFrame | None:
        factors = getattr(self, "_available_factors", list(self.weights.keys()))
        return pd.DataFrame({
            "feature": factors,
            "importance": [abs(self.weights[f]) for f in factors],
            "weight": [self.weights[f] for f in factors],
        })
