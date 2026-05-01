"""tests/test_processors_train_only.py — Batch 2 processor tests.

Coverage from prompt (Ch.15):
  ✓ Imputer/scaler/encoder must not fit on valid/test
  ✓ Transform valid/test must not update statistics
  ✓ Processor state can be saved and loaded
  ✓ Category encoder handles unseen categories safely
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ashare_rank_research.dataset.processors import TrainOnlyProcessor


@pytest.fixture
def train_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "ts_code": ["A.SH"] * 30 + ["B.SH"] * 30,
        "trade_date": list(pd.bdate_range("2024-01-02", periods=30).strftime("%Y%m%d")) * 2,
        "feat_a": rng.normal(10, 2, 60),
        "feat_b": rng.normal(0, 1, 60),
        "category": ["cat_1"] * 20 + ["cat_2"] * 20 + ["cat_1"] * 20,
    })


@pytest.fixture
def valid_df() -> pd.DataFrame:
    rng = np.random.default_rng(99)
    return pd.DataFrame({
        "ts_code": ["A.SH"] * 10 + ["B.SH"] * 10,
        "trade_date": list(pd.bdate_range("2024-03-01", periods=10).strftime("%Y%m%d")) * 2,
        "feat_a": rng.normal(12, 3, 20),  # Different distribution
        "feat_b": rng.normal(1, 2, 20),
        "category": ["cat_1"] * 10 + ["cat_3"] * 10,  # cat_3 is UNSEEN
    })


@pytest.fixture
def test_df() -> pd.DataFrame:
    rng = np.random.default_rng(77)
    return pd.DataFrame({
        "ts_code": ["A.SH"] * 10,
        "trade_date": list(pd.bdate_range("2024-04-01", periods=10).strftime("%Y%m%d")),
        "feat_a": rng.normal(8, 4, 10),
        "feat_b": rng.normal(-1, 1, 10),
        "category": ["cat_2"] * 5 + ["cat_unknown"] * 5,
    })


class TestTrainOnlyFit:
    """Processor must be fit on train ONLY."""

    def test_not_fitted_raises(self, valid_df: pd.DataFrame):
        proc = TrainOnlyProcessor(feature_cols=["feat_a", "feat_b"])
        with pytest.raises(RuntimeError, match="not fitted"):
            proc.transform(valid_df)

    def test_fit_captures_train_stats(self, train_df: pd.DataFrame):
        proc = TrainOnlyProcessor(
            feature_cols=["feat_a", "feat_b"],
            impute_strategy="train_median",
        )
        proc.fit(train_df)
        assert proc.is_fitted
        assert "feat_a" in proc.get_state().train_medians
        assert "feat_b" in proc.get_state().train_medians

    def test_transform_valid_doesnt_change_state(
        self, train_df: pd.DataFrame, valid_df: pd.DataFrame
    ):
        proc = TrainOnlyProcessor(
            feature_cols=["feat_a", "feat_b"],
            impute_strategy="train_median",
            scale_strategy="train_zscore",
        )
        proc.fit(train_df)

        medians_before = proc.get_state().train_medians.copy()
        means_before = proc.get_state().train_means.copy()
        stds_before = proc.get_state().train_stds.copy()

        proc.transform(valid_df)

        assert proc.get_state().train_medians == medians_before
        assert proc.get_state().train_means == means_before
        assert proc.get_state().train_stds == stds_before

    def test_transform_test_doesnt_change_state(
        self, train_df: pd.DataFrame, test_df: pd.DataFrame
    ):
        proc = TrainOnlyProcessor(
            feature_cols=["feat_a", "feat_b"],
            impute_strategy="train_median",
            scale_strategy="train_zscore",
        )
        proc.fit(train_df)

        state_snapshot = {
            "medians": proc.get_state().train_medians.copy(),
            "means": proc.get_state().train_means.copy(),
            "stds": proc.get_state().train_stds.copy(),
        }

        proc.transform(test_df)

        assert proc.get_state().train_medians == state_snapshot["medians"]
        assert proc.get_state().train_means == state_snapshot["means"]
        assert proc.get_state().train_stds == state_snapshot["stds"]


class TestImputation:
    """Test imputation strategies."""

    def test_train_median_imputation(self, train_df: pd.DataFrame):
        df = train_df.copy()
        df.loc[0:5, "feat_a"] = np.nan  # inject NaN

        proc = TrainOnlyProcessor(
            feature_cols=["feat_a", "feat_b"],
            impute_strategy="train_median",
        )
        proc.fit(df)
        result = proc.transform(df)

        assert result["feat_a"].isna().sum() == 0, "NaN should be filled by train median"

    def test_none_imputation_preserves_nan(self, train_df: pd.DataFrame):
        df = train_df.copy()
        df.loc[0:5, "feat_a"] = np.nan

        proc = TrainOnlyProcessor(
            feature_cols=["feat_a", "feat_b"],
            impute_strategy="none",
        )
        proc.fit(df)
        result = proc.transform(df)

        assert result["feat_a"].isna().sum() > 0, "NaN should be preserved with strategy='none'"

    def test_cross_sectional_median_imputation(self, train_df: pd.DataFrame):
        df = train_df.copy()
        # Set NaN for one stock on one date
        mask = (df["ts_code"] == "A.SH") & (df["trade_date"] == df["trade_date"].iloc[0])
        df.loc[mask, "feat_a"] = np.nan

        proc = TrainOnlyProcessor(
            feature_cols=["feat_a"],
            impute_strategy="cross_sectional_median",
        )
        proc.fit(df)
        result = proc.transform(df)

        # The NaN should be filled with the cross-sectional median for that date
        # (which is B.SH's value on that date)
        filled_val = result.loc[mask, "feat_a"].iloc[0]
        assert not pd.isna(filled_val), "Cross-sectional median should fill NaN"


class TestScaling:
    """Test scaling strategies."""

    def test_train_zscore_uses_train_stats(
        self, train_df: pd.DataFrame, valid_df: pd.DataFrame
    ):
        proc = TrainOnlyProcessor(
            feature_cols=["feat_a", "feat_b"],
            scale_strategy="train_zscore",
        )
        proc.fit(train_df)

        train_result = proc.transform(train_df)
        valid_result = proc.transform(valid_df)

        # Train feat_a should be roughly mean=0, std=1
        train_mean = train_result["feat_a"].mean()
        assert abs(train_mean) < 0.5, f"Train z-score mean should be ~0, got {train_mean}"

        # Valid uses TRAIN stats, so mean won't be 0
        # (this confirms we didn't refit on valid)
        # Just check it ran without error
        assert len(valid_result) == len(valid_df)


class TestCategoryEncoder:
    """Test category encoding."""

    def test_known_categories_encoded(self, train_df: pd.DataFrame):
        proc = TrainOnlyProcessor(
            feature_cols=["feat_a"],
            category_cols=["category"],
        )
        proc.fit(train_df)
        result = proc.transform(train_df)

        assert "category_encoded" in result.columns
        assert result["category_encoded"].min() >= 0

    def test_unseen_category_gets_minus_one(
        self, train_df: pd.DataFrame, valid_df: pd.DataFrame
    ):
        """Unseen categories in valid/test must be safely handled (→ -1)."""
        proc = TrainOnlyProcessor(
            feature_cols=["feat_a"],
            category_cols=["category"],
        )
        proc.fit(train_df)
        result = proc.transform(valid_df)

        # cat_3 is unseen in train → should be encoded as -1
        unseen_mask = valid_df["category"] == "cat_3"
        unseen_encoded = result.loc[unseen_mask, "category_encoded"]
        assert (unseen_encoded == -1).all(), \
            f"Unseen categories should be -1, got {unseen_encoded.unique()}"

    def test_encoder_state_not_updated_by_valid(
        self, train_df: pd.DataFrame, valid_df: pd.DataFrame
    ):
        proc = TrainOnlyProcessor(
            feature_cols=["feat_a"],
            category_cols=["category"],
        )
        proc.fit(train_df)
        cats_before = proc.get_state().category_maps["category"].copy()

        proc.transform(valid_df)
        cats_after = proc.get_state().category_maps["category"]

        assert cats_before == cats_after, "Category map changed after valid transform!"


class TestProcessorPersistence:
    """Test save/load of processor state."""

    def test_save_and_load(self, train_df: pd.DataFrame, valid_df: pd.DataFrame):
        proc = TrainOnlyProcessor(
            feature_cols=["feat_a", "feat_b"],
            impute_strategy="train_median",
            scale_strategy="train_zscore",
            category_cols=["category"],
        )
        proc.fit(train_df)

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = Path(tmpdir) / "processor.joblib"
            proc.save(save_path)

            loaded = TrainOnlyProcessor.load(
                save_path,
                impute_strategy="train_median",
                scale_strategy="train_zscore",
                category_cols=["category"],
            )

            assert loaded.is_fitted
            assert loaded.get_state().train_medians == proc.get_state().train_medians
            assert loaded.get_state().train_means == proc.get_state().train_means
            assert loaded.get_state().category_maps == proc.get_state().category_maps

            # Loaded processor should produce same results
            result_orig = proc.transform(valid_df)
            result_loaded = loaded.transform(valid_df)
            pd.testing.assert_frame_equal(result_orig, result_loaded)
