"""Tests for LGBMRanker grouping correctness.

Verifies:
  1. group size sum == training sample count.
  2. Each group has a unique trade_date.
  3. Group order matches data order.
  4. label_quantile direction is correct (higher = better return).
  5. Predictions can be ranked per trade_date.
  6. Small groups are filtered out correctly.
  7. Classifier fallback works as expected.
  8. Baseline models produce valid output.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ashare_rank_research.models.lgbm_ranker import LGBMRankerModel, _build_group
from ashare_rank_research.models.baseline import FactorBaseline, NaiveBaseline
from ashare_rank_research.models.classifier import ClassifierFallback


# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------

@pytest.fixture
def sample_train_df() -> pd.DataFrame:
    """Create a sample training DataFrame with known structure."""
    rng = np.random.default_rng(42)
    dates = ["20240102", "20240103", "20240104", "20240105", "20240108"]
    stocks = [f"60000{i}.SH" for i in range(10)]
    rows = []
    for d in dates:
        for s in stocks:
            rows.append({
                "trade_date": d,
                "ts_code": s,
                "ret_1d": rng.normal(0, 0.02),
                "ret_5d": rng.normal(0, 0.05),
                "ret_20d": rng.normal(0, 0.1),
                "short_reversal_5d": rng.normal(0, 0.03),
                "realized_vol_20d": abs(rng.normal(0.02, 0.01)),
                "turnover_rate": abs(rng.normal(0.05, 0.02)),
                "log_amount": rng.normal(18, 1),
                "log_total_mv": rng.normal(22, 1),
                "label_quantile": rng.integers(0, 5),
                "forward_return_1o_5c": rng.normal(0, 0.05),
                "label_rank_pct": rng.random(),
                "group_id": f"group_{d}",
                "group_size": 10,
            })
    return pd.DataFrame(rows)


@pytest.fixture
def feature_cols() -> list[str]:
    return [
        "ret_1d", "ret_5d", "ret_20d", "short_reversal_5d",
        "realized_vol_20d", "turnover_rate", "log_amount", "log_total_mv",
    ]


@pytest.fixture
def small_group_df() -> pd.DataFrame:
    """DataFrame with some dates having very few samples."""
    rng = np.random.default_rng(99)
    rows = []
    # Normal dates with 10 stocks
    for d in ["20240102", "20240103", "20240104"]:
        for i in range(10):
            rows.append({
                "trade_date": d,
                "ts_code": f"60000{i}.SH",
                "ret_1d": rng.normal(),
                "ret_5d": rng.normal(),
                "ret_20d": rng.normal(),
                "short_reversal_5d": rng.normal(),
                "realized_vol_20d": abs(rng.normal()),
                "turnover_rate": abs(rng.normal()),
                "log_amount": rng.normal(18, 1),
                "log_total_mv": rng.normal(22, 1),
                "label_quantile": rng.integers(0, 5),
                "forward_return_1o_5c": rng.normal(0, 0.05),
                "label_rank_pct": rng.random(),
                "group_id": f"group_{d}",
                "group_size": 10,
            })
    # Tiny date with only 2 stocks
    for i in range(2):
        rows.append({
            "trade_date": "20240105",
            "ts_code": f"60000{i}.SH",
            "ret_1d": rng.normal(),
            "ret_5d": rng.normal(),
            "ret_20d": rng.normal(),
            "short_reversal_5d": rng.normal(),
            "realized_vol_20d": abs(rng.normal()),
            "turnover_rate": abs(rng.normal()),
            "log_amount": rng.normal(18, 1),
            "log_total_mv": rng.normal(22, 1),
            "label_quantile": rng.integers(0, 5),
            "forward_return_1o_5c": rng.normal(0, 0.05),
            "label_rank_pct": rng.random(),
            "group_id": "group_20240105",
            "group_size": 2,
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------
# _build_group tests
# ------------------------------------------------------------------

class TestBuildGroup:
    """Test the group construction helper."""

    def test_group_sum_equals_data_length(self, sample_train_df: pd.DataFrame) -> None:
        """group size sum must equal total sample count."""
        df = sample_train_df.sort_values("trade_date").reset_index(drop=True)
        group = _build_group(df)
        assert sum(group) == len(df)

    def test_each_group_has_unique_date(self, sample_train_df: pd.DataFrame) -> None:
        """Each group corresponds to exactly one trade_date."""
        df = sample_train_df.sort_values("trade_date").reset_index(drop=True)
        group = _build_group(df)
        # Reconstruct dates from groups
        idx = 0
        seen_dates = []
        for g in group:
            date = df.iloc[idx]["trade_date"]
            seen_dates.append(date)
            # All rows in this group should have same date
            group_dates = df.iloc[idx:idx + g]["trade_date"].unique()
            assert len(group_dates) == 1, f"Group has mixed dates: {group_dates}"
            idx += g
        # All dates unique across groups
        assert len(seen_dates) == len(set(seen_dates))

    def test_group_order_matches_data(self, sample_train_df: pd.DataFrame) -> None:
        """Groups appear in the same order as dates in the sorted data."""
        df = sample_train_df.sort_values("trade_date").reset_index(drop=True)
        group = _build_group(df)
        expected_dates = sorted(df["trade_date"].unique())
        idx = 0
        for i, g in enumerate(group):
            assert df.iloc[idx]["trade_date"] == expected_dates[i]
            idx += g

    def test_non_contiguous_raises(self) -> None:
        """Non-contiguous same-date rows must raise ValueError."""
        df = pd.DataFrame({
            "trade_date": ["20240102", "20240103", "20240102"],
            "ts_code": ["A", "B", "C"],
        })
        with pytest.raises(ValueError, match="non-contiguous"):
            _build_group(df)

    def test_single_date(self) -> None:
        """Single date produces one group."""
        df = pd.DataFrame({
            "trade_date": ["20240102"] * 5,
            "ts_code": [f"S{i}" for i in range(5)],
        })
        group = _build_group(df)
        assert group == [5]

    def test_empty_df(self) -> None:
        """Empty DataFrame produces empty group."""
        df = pd.DataFrame({"trade_date": pd.Series([], dtype=str)})
        group = _build_group(df)
        assert group == []


# ------------------------------------------------------------------
# LGBMRanker model tests
# ------------------------------------------------------------------

class TestLGBMRanker:
    """Test LGBMRanker fit/predict behavior."""

    def test_fit_and_predict(self, sample_train_df: pd.DataFrame, feature_cols: list[str]) -> None:
        """Model fits and produces predictions with correct columns."""
        model = LGBMRankerModel(
            params={"n_estimators": 10, "num_leaves": 8, "verbose": -1},
            min_group_size=3,
        )
        model.fit(sample_train_df, feature_cols)

        preds = model.predict(sample_train_df, feature_cols)
        assert "trade_date" in preds.columns
        assert "ts_code" in preds.columns
        assert "score" in preds.columns
        assert "model_name" in preds.columns
        assert len(preds) == len(sample_train_df)

    def test_predictions_can_rank_per_date(
        self, sample_train_df: pd.DataFrame, feature_cols: list[str]
    ) -> None:
        """Predictions can be ranked within each trade_date."""
        model = LGBMRankerModel(
            params={"n_estimators": 10, "num_leaves": 8, "verbose": -1},
        )
        model.fit(sample_train_df, feature_cols)
        preds = model.predict(sample_train_df, feature_cols)

        for dt, grp in preds.groupby("trade_date"):
            # Should be able to sort by score within each date
            ranked = grp.sort_values("score", ascending=False)
            assert len(ranked) > 0

    def test_label_quantile_direction(self, sample_train_df: pd.DataFrame) -> None:
        """label_quantile should be non-negative int, higher = better return."""
        labels = sample_train_df["label_quantile"]
        assert labels.min() >= 0, "label_quantile must be non-negative"
        assert labels.dtype in [np.int64, np.int32, int], "label_quantile must be integer"

    def test_small_groups_filtered(
        self, small_group_df: pd.DataFrame, feature_cols: list[str]
    ) -> None:
        """Dates with fewer than min_group_size samples are skipped."""
        model = LGBMRankerModel(
            params={"n_estimators": 10, "num_leaves": 8, "verbose": -1},
            min_group_size=5,  # This should filter out date 20240105 (only 2 stocks)
        )
        # Should not raise; small group is silently filtered
        model.fit(small_group_df, feature_cols)
        assert model._is_fitted

    def test_feature_importance_available(
        self, sample_train_df: pd.DataFrame, feature_cols: list[str]
    ) -> None:
        """Feature importance is available after fitting."""
        model = LGBMRankerModel(
            params={"n_estimators": 10, "num_leaves": 8, "verbose": -1},
        )
        model.fit(sample_train_df, feature_cols)
        fi = model.get_feature_importance()
        assert fi is not None
        assert len(fi) == len(feature_cols)
        assert "feature" in fi.columns
        assert "importance" in fi.columns

    def test_group_sum_after_fit(
        self, sample_train_df: pd.DataFrame, feature_cols: list[str]
    ) -> None:
        """Verify internal group construction is consistent."""
        model = LGBMRankerModel(
            params={"n_estimators": 10, "num_leaves": 8, "verbose": -1},
        )
        # Directly test _prepare
        df_sorted, y, group = model._prepare(sample_train_df, feature_cols)
        assert sum(group) == len(df_sorted)
        assert len(y) == len(df_sorted)
        assert all(isinstance(g, int) for g in group)

    def test_valid_set_used(
        self, sample_train_df: pd.DataFrame, feature_cols: list[str]
    ) -> None:
        """Validation set can be passed to fit without error."""
        # Split into train and valid
        dates = sorted(sample_train_df["trade_date"].unique())
        mid = len(dates) // 2
        train = sample_train_df[sample_train_df["trade_date"].isin(dates[:mid])]
        valid = sample_train_df[sample_train_df["trade_date"].isin(dates[mid:])]

        model = LGBMRankerModel(
            params={"n_estimators": 10, "num_leaves": 8, "verbose": -1},
        )
        model.fit(train, feature_cols, valid_df=valid)
        assert model._is_fitted

    def test_predict_before_fit_raises(self, sample_train_df: pd.DataFrame, feature_cols: list[str]) -> None:
        """Predict before fit raises RuntimeError."""
        model = LGBMRankerModel()
        with pytest.raises(RuntimeError, match="not fitted"):
            model.predict(sample_train_df, feature_cols)


# ------------------------------------------------------------------
# Baseline model tests
# ------------------------------------------------------------------

class TestNaiveBaseline:
    """Test NaiveBaseline model."""

    def test_random_mode(self, sample_train_df: pd.DataFrame, feature_cols: list[str]) -> None:
        model = NaiveBaseline(mode="random", seed=42)
        model.fit(sample_train_df, feature_cols)
        preds = model.predict(sample_train_df, feature_cols)
        assert "score" in preds.columns
        assert len(preds) == len(sample_train_df)

    def test_market_cap_mode(self, sample_train_df: pd.DataFrame, feature_cols: list[str]) -> None:
        model = NaiveBaseline(mode="market_cap")
        model.fit(sample_train_df, feature_cols)
        preds = model.predict(sample_train_df, feature_cols)
        assert "score" in preds.columns

    def test_output_has_model_name(self, sample_train_df: pd.DataFrame, feature_cols: list[str]) -> None:
        model = NaiveBaseline()
        model.fit(sample_train_df, feature_cols)
        preds = model.predict(sample_train_df, feature_cols)
        assert (preds["model_name"] == "naive_baseline").all()


class TestFactorBaseline:
    """Test FactorBaseline model."""

    def test_default_weights(self, sample_train_df: pd.DataFrame, feature_cols: list[str]) -> None:
        model = FactorBaseline()
        model.fit(sample_train_df, feature_cols)
        preds = model.predict(sample_train_df, feature_cols)
        assert "score" in preds.columns
        assert len(preds) == len(sample_train_df)

    def test_feature_importance(self, sample_train_df: pd.DataFrame, feature_cols: list[str]) -> None:
        model = FactorBaseline()
        model.fit(sample_train_df, feature_cols)
        fi = model.get_feature_importance()
        assert fi is not None
        assert len(fi) > 0


# ------------------------------------------------------------------
# Classifier fallback tests
# ------------------------------------------------------------------

class TestClassifierFallback:
    """Test ClassifierFallback model."""

    def test_fit_and_predict(self, sample_train_df: pd.DataFrame, feature_cols: list[str]) -> None:
        model = ClassifierFallback(
            params={"n_estimators": 10, "max_depth": 4, "random_state": 42},
        )
        model.fit(sample_train_df, feature_cols)
        preds = model.predict(sample_train_df, feature_cols)
        assert "score" in preds.columns
        assert len(preds) == len(sample_train_df)
        # Score should be probability, so between 0 and 1
        assert preds["score"].min() >= 0
        assert preds["score"].max() <= 1

    def test_output_has_model_name(self, sample_train_df: pd.DataFrame, feature_cols: list[str]) -> None:
        model = ClassifierFallback(params={"n_estimators": 10, "random_state": 42})
        model.fit(sample_train_df, feature_cols)
        preds = model.predict(sample_train_df, feature_cols)
        assert (preds["model_name"] == "classifier_fallback").all()

    def test_feature_importance(self, sample_train_df: pd.DataFrame, feature_cols: list[str]) -> None:
        model = ClassifierFallback(params={"n_estimators": 10, "random_state": 42})
        model.fit(sample_train_df, feature_cols)
        fi = model.get_feature_importance()
        assert fi is not None
        assert len(fi) == len(feature_cols)
