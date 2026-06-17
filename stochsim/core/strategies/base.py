"""
Core strategy abstractions for Phase 5.

This module provides:
- `PositionSide` for long/short direction
- `InstrumentType` for stock/cash/option legs
- `Leg` dataclass for strategy components
- `Strategy` class for payoff aggregation and expiry analysis
- `StrategyResult` container for summarized strategy outputs
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np
import numpy.typing as npt

from stochsim.core.pricing.payoffs import (
    AsianCall,
    AsianPut,
    DigitalCall,
    DigitalPut,
    EuropeanCall,
    EuropeanPut,
    Payoff,
)
from stochsim.core.types import PathBundle
from stochsim.exceptions import StrategyError


class PositionSide(Enum):
    """Direction of a strategy leg."""

    LONG = "long"
    SHORT = "short"

    @property
    def sign(self) -> float:
        """Numeric sign for payoff aggregation."""
        return 1.0 if self is PositionSide.LONG else -1.0


class InstrumentType(Enum):
    """Supported strategy leg instrument types."""

    STOCK = "stock"
    OPTION = "option"
    CASH = "cash"


@dataclass(frozen=True)
class StrategyResult:
    """
    Summary of strategy payoff analysis.

    Attributes
    ----------
    payoff : ndarray
        Net payoff across all paths or scenarios.
    max_profit : float
        Maximum observed payoff.
    max_loss : float
        Minimum observed payoff.
    breakeven_points : list[float]
        Approximate breakeven points from scenario grid analysis.
    metadata : dict[str, object]
        Additional strategy metadata.
    """

    payoff: npt.NDArray[np.float64]
    max_profit: float
    max_loss: float
    breakeven_points: list[float] = field(default_factory=list)
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class Leg:
    """
    Single strategy leg.

    Parameters
    ----------
    instrument_type : InstrumentType
        Type of instrument.
    side : PositionSide
        Long or short.
    quantity : float
        Number of contracts/shares. Must be positive.
    strike : float, optional
        Strike for option legs.
    premium : float, default 0.0
        Premium paid (long) or received (short), per unit.
    multiplier : float, default 1.0
        Contract multiplier. For equity options this is often 100.
    payoff : Payoff, optional
        Payoff object for option legs.
    """

    instrument_type: InstrumentType
    side: PositionSide
    quantity: float = 1.0
    strike: Optional[float] = None
    premium: float = 0.0
    multiplier: float = 1.0
    payoff: Optional[Payoff] = None

    def __post_init__(self) -> None:
        """Validate leg configuration."""
        if self.quantity <= 0:
            raise StrategyError(f"quantity must be positive, got {self.quantity}")
        if self.multiplier <= 0:
            raise StrategyError(f"multiplier must be positive, got {self.multiplier}")
        if not np.isfinite(self.premium):
            raise StrategyError(f"premium must be finite, got {self.premium}")

        if self.instrument_type is InstrumentType.OPTION:
            if self.payoff is None:
                raise StrategyError("option legs require a payoff")
            if self.strike is not None and self.strike <= 0:
                raise StrategyError(f"strike must be positive, got {self.strike}")

        if self.instrument_type is InstrumentType.STOCK and self.payoff is not None:
            raise StrategyError("stock legs cannot define an option payoff")

    @property
    def signed_quantity(self) -> float:
        """Signed quantity based on long/short direction."""
        return self.side.sign * self.quantity

    def evaluate(self, paths: PathBundle) -> npt.NDArray[np.float64]:
        """
        Evaluate leg payoff on simulated paths.

        Returns
        -------
        ndarray
            Net payoff including premium effect.
        """
        if self.instrument_type is InstrumentType.STOCK:
            intrinsic = paths.terminal_values - paths.paths[:, 0]
        elif self.instrument_type is InstrumentType.CASH:
            intrinsic = np.full(paths.n_paths, self.premium, dtype=np.float64)
            return self.side.sign * self.quantity * self.multiplier * intrinsic
        elif self.instrument_type is InstrumentType.OPTION:
            if self.payoff is None:
                raise StrategyError("option leg missing payoff")
            intrinsic = self.payoff.evaluate(paths)
        else:
            raise StrategyError(f"unsupported instrument type: {self.instrument_type}")

        premium_effect = self.premium
        return self.side.sign * self.quantity * self.multiplier * (intrinsic - premium_effect)


class Strategy:
    """
    Multi-leg options strategy.

    Provides payoff aggregation and simple expiry analysis over either
    simulated paths or deterministic terminal-price scenarios.
    """

    def __init__(self, name: str, legs: list[Leg]) -> None:
        if not name:
            raise StrategyError("strategy name must be non-empty")
        if not legs:
            raise StrategyError("strategy must contain at least one leg")

        self.name = name
        self.legs = legs
        self.validate()

    def validate(self) -> None:
        """Validate strategy composition."""
        if len(self.legs) == 0:
            raise StrategyError("strategy must contain at least one leg")

    def evaluate(self, paths: PathBundle) -> npt.NDArray[np.float64]:
        """Evaluate total strategy payoff on paths."""
        total = np.zeros(paths.n_paths, dtype=np.float64)
        for leg in self.legs:
            total += leg.evaluate(paths)
        return total

    def payoff_at_expiry(self, terminal_prices: npt.NDArray[np.float64], spot: float) -> npt.NDArray[np.float64]:
        """
        Evaluate strategy payoff on a deterministic terminal price grid.
        """
        terminal_prices = np.asarray(terminal_prices, dtype=np.float64)
        if terminal_prices.ndim != 1:
            raise StrategyError("terminal_prices must be 1D")
        if spot <= 0:
            raise StrategyError(f"spot must be positive, got {spot}")

        paths = np.column_stack(
            [np.full_like(terminal_prices, spot, dtype=np.float64), terminal_prices]
        )
        bundle = PathBundle(
            paths=paths,
            time_grid=np.array([0.0, 1.0], dtype=np.float64),
            dt=1.0,
        )
        return self.evaluate(bundle)

    def analyze(self, terminal_prices: npt.NDArray[np.float64], spot: float) -> StrategyResult:
        """
        Analyze strategy payoff over a terminal price grid.
        """
        payoff = self.payoff_at_expiry(terminal_prices=terminal_prices, spot=spot)
        breakevens = _approximate_breakevens(np.asarray(terminal_prices, dtype=np.float64), payoff)

        return StrategyResult(
            payoff=payoff,
            max_profit=float(np.max(payoff)),
            max_loss=float(np.min(payoff)),
            breakeven_points=breakevens,
            metadata={
                "strategy": self.name,
                "n_legs": len(self.legs),
            },
        )


def _approximate_breakevens(
    terminal_prices: npt.NDArray[np.float64],
    payoff: npt.NDArray[np.float64],
) -> list[float]:
    """Approximate breakeven points by linear interpolation on a grid."""
    breakevens: list[float] = []

    for i in range(len(payoff) - 1):
        y1 = payoff[i]
        y2 = payoff[i + 1]
        x1 = terminal_prices[i]
        x2 = terminal_prices[i + 1]

        if y1 == 0:
            breakevens.append(float(x1))
        elif y1 * y2 < 0:
            slope = (y2 - y1) / (x2 - x1)
            if slope != 0:
                breakevens.append(float(x1 - y1 / slope))

    if len(payoff) > 0 and payoff[-1] == 0:
        breakevens.append(float(terminal_prices[-1]))

    deduped: list[float] = []
    for point in breakevens:
        if not any(abs(point - existing) < 1e-8 for existing in deduped):
            deduped.append(point)
    return deduped


def make_call_payoff(strike: float, style: str = "european", **kwargs: object) -> Payoff:
    """Factory for supported call payoffs."""
    if style == "european":
        return EuropeanCall(strike=strike)
    if style == "asian":
        return AsianCall(
            strike=strike,
            averaging=str(kwargs.get("averaging", "arithmetic")),
            strike_type=str(kwargs.get("strike_type", "fixed")),
        )
    if style == "digital":
        payout = kwargs.get("payout", 1.0)
        if not isinstance(payout, (int, float)):
            raise StrategyError(f"payout must be numeric, got {type(payout).__name__}")
        return DigitalCall(strike=strike, payout=float(payout))
    raise StrategyError(f"unsupported call payoff style: {style}")


def make_put_payoff(strike: float, style: str = "european", **kwargs: object) -> Payoff:
    """Factory for supported put payoffs."""
    if style == "european":
        return EuropeanPut(strike=strike)
    if style == "asian":
        return AsianPut(
            strike=strike,
            averaging=str(kwargs.get("averaging", "arithmetic")),
            strike_type=str(kwargs.get("strike_type", "fixed")),
        )
    if style == "digital":
        payout = kwargs.get("payout", 1.0)
        if not isinstance(payout, (int, float)):
            raise StrategyError(f"payout must be numeric, got {type(payout).__name__}")
        return DigitalPut(strike=strike, payout=float(payout))
    raise StrategyError(f"unsupported put payoff style: {style}")


# Made with Bob