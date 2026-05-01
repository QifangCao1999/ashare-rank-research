"""Risk flags provider — historical ST / risk-warning filtering.

P0 RULE: MUST NOT use current stock name or current ST status to backfill
historical ST states. Only a reliable historical risk-flag interval source
is acceptable.

Configurable behavior when historical ST data is missing:
  - warn_and_disable (default): Log warning, disable ST filter
  - fail: Raise an error
  - ignore: Silently skip ST filtering
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)


class RiskFlagsProvider:
    """Provides as-of risk flag (ST / *ST / risk warning) status.

    Parameters
    ----------
    risk_flags_df : pd.DataFrame or None
        DataFrame with columns: ts_code, start_date, end_date, risk_type, source.
        If None, no historical risk data is available.
    config : dict
        Universe config dict containing:
          - enable_st_filter: bool
          - st_filter_requires_history: bool
          - if_missing_st_history: str ("warn_and_disable" | "fail" | "ignore")
    """

    def __init__(
        self,
        risk_flags_df: pd.DataFrame | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        cfg = config or {}
        self.enable_st_filter: bool = cfg.get("enable_st_filter", True)
        self.st_filter_requires_history: bool = cfg.get("st_filter_requires_history", True)
        self.if_missing_st_history: str = cfg.get("if_missing_st_history", "warn_and_disable")

        self._has_history = risk_flags_df is not None and len(risk_flags_df) > 0
        self._risk_df = risk_flags_df

        # Resolve effective filter state
        self._effective_enabled = self._resolve_effective_state()

    def _resolve_effective_state(self) -> bool:
        """Determine if ST filtering is effectively enabled."""
        if not self.enable_st_filter:
            logger.info("ST filter disabled by config (enable_st_filter=false).")
            return False

        if self._has_history:
            logger.info("ST filter enabled with historical risk-flag data.")
            return True

        # No historical data available
        if self.if_missing_st_history == "warn_and_disable":
            logger.warning(
                "⚠️ No reliable historical ST/risk-flag data available. "
                "ST filter DISABLED (if_missing_st_history=warn_and_disable). "
                "Current stock names WILL NOT be used to backfill historical ST status."
            )
            return False
        elif self.if_missing_st_history == "fail":
            raise RuntimeError(
                "ST filter requires historical data but none is available "
                "(if_missing_st_history=fail). Provide risk_flags data or change config."
            )
        elif self.if_missing_st_history == "ignore":
            logger.info("ST filter skipped (if_missing_st_history=ignore).")
            return False
        else:
            logger.warning(
                f"Unknown if_missing_st_history value: '{self.if_missing_st_history}'. "
                "Defaulting to warn_and_disable."
            )
            return False

    @property
    def is_effectively_enabled(self) -> bool:
        """Whether ST filtering will actually be applied."""
        return self._effective_enabled

    @property
    def has_historical_data(self) -> bool:
        """Whether historical risk-flag data was provided."""
        return self._has_history

    def get_flagged_stocks(self, as_of_date: str) -> set[str]:
        """Return set of ts_codes that are flagged (ST/*ST/risk) as of *as_of_date*.

        If filtering is not effectively enabled, returns empty set.

        Parameters
        ----------
        as_of_date : str
            Date in YYYYMMDD format.

        Returns
        -------
        set[str] — ts_codes under risk flag on as_of_date.
        """
        if not self._effective_enabled or self._risk_df is None:
            return set()

        df = self._risk_df
        mask = (df["start_date"] <= as_of_date) & (df["end_date"] >= as_of_date)
        return set(df.loc[mask, "ts_code"].unique())

    def get_status_summary(self) -> dict[str, Any]:
        """Return a summary dict for reports / snapshots."""
        return {
            "enable_st_filter": self.enable_st_filter,
            "st_filter_requires_history": self.st_filter_requires_history,
            "if_missing_st_history": self.if_missing_st_history,
            "has_historical_data": self._has_history,
            "effectively_enabled": self._effective_enabled,
            "risk_type_counts": (
                self._risk_df["risk_type"].value_counts().to_dict()
                if self._has_history and self._risk_df is not None
                else {}
            ),
        }
