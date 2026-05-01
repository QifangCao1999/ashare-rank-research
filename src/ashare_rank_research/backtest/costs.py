"""Transaction cost model.

All cost parameters are RESEARCH ASSUMPTIONS — NOT real trading costs.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TransactionCosts:
    """Immutable cost model.

    Parameters
    ----------
    commission_rate : float
        Commission rate per side (default 0.03% = 0.0003).
    stamp_tax_rate : float
        Stamp tax rate — sell side only (default 0.1% = 0.001).
    slippage_bps : float
        Slippage in basis points (default 5).
    """

    commission_rate: float = 0.0003
    stamp_tax_rate: float = 0.001
    slippage_bps: float = 5.0

    @classmethod
    def from_config(cls, cfg: dict) -> "TransactionCosts":
        tc = cfg.get("transaction_costs", {})
        return cls(
            commission_rate=tc.get("commission_rate", 0.0003),
            stamp_tax_rate=tc.get("stamp_tax_rate", 0.001),
            slippage_bps=tc.get("slippage_bps", 5.0),
        )

    def buy_cost_multiplier(self) -> float:
        """Return the fraction of notional value paid in costs on BUY.

        buy_cost = commission + slippage
        Effective buy price = entry_price * (1 + buy_cost_multiplier)
        """
        return self.commission_rate + self.slippage_bps / 10_000

    def sell_cost_multiplier(self) -> float:
        """Return the fraction of notional value paid in costs on SELL.

        sell_cost = commission + stamp_tax + slippage
        Effective sell price = exit_price * (1 - sell_cost_multiplier)
        """
        return self.commission_rate + self.stamp_tax_rate + self.slippage_bps / 10_000

    def net_return(self, gross_return: float) -> float:
        """Compute net return after costs.

        gross_return = exit_adj_price / entry_adj_price - 1

        net_return = (1 + gross_return) * (1 - sell_cost) / (1 + buy_cost) - 1
        """
        return (1 + gross_return) * (1 - self.sell_cost_multiplier()) / (1 + self.buy_cost_multiplier()) - 1
