"""
Unit tests for Phase 5 strategy library.
"""

import numpy as np
import pytest

from stochsim.core.engine.rng import create_rng
from stochsim.core.models import GBMModel
from stochsim.core.strategies.base import (
    InstrumentType,
    Leg,
    PositionSide,
    Strategy,
    make_call_payoff,
    make_put_payoff,
)
from stochsim.core.strategies.builders import (
    bear_put_spread,
    bull_call_spread,
    cash_secured_put,
    covered_call,
    iron_condor,
    long_straddle,
    protective_put,
    short_strangle,
)
from stochsim.core.strategies.simulator import StrategySimulator
from stochsim.exceptions import StrategyError


class TestLegValidation:
    """Test leg validation."""

    def test_quantity_must_be_positive(self) -> None:
        with pytest.raises(StrategyError, match="quantity must be positive"):
            Leg(
                instrument_type=InstrumentType.STOCK,
                side=PositionSide.LONG,
                quantity=0.0,
            )

    def test_option_leg_requires_payoff(self) -> None:
        with pytest.raises(StrategyError, match="option legs require a payoff"):
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.LONG,
                quantity=1.0,
                strike=100.0,
            )

    def test_stock_leg_cannot_have_option_payoff(self) -> None:
        with pytest.raises(StrategyError, match="stock legs cannot define an option payoff"):
            Leg(
                instrument_type=InstrumentType.STOCK,
                side=PositionSide.LONG,
                quantity=1.0,
                payoff=make_call_payoff(100.0),
            )


class TestStrategyCore:
    """Test core strategy behavior."""

    def test_strategy_requires_legs(self) -> None:
        with pytest.raises(StrategyError, match="strategy must contain at least one leg"):
            Strategy(name="empty", legs=[])

    def test_long_call_payoff_at_expiry(self) -> None:
        strategy = Strategy(
            name="long_call",
            legs=[
                Leg(
                    instrument_type=InstrumentType.OPTION,
                    side=PositionSide.LONG,
                    quantity=1.0,
                    strike=100.0,
                    premium=5.0,
                    payoff=make_call_payoff(100.0),
                )
            ],
        )

        terminal_prices = np.array([90.0, 100.0, 110.0])
        payoff = strategy.payoff_at_expiry(terminal_prices=terminal_prices, spot=100.0)

        expected = np.array([-5.0, -5.0, 5.0])
        assert np.allclose(payoff, expected)

    def test_short_put_payoff_at_expiry(self) -> None:
        strategy = Strategy(
            name="short_put",
            legs=[
                Leg(
                    instrument_type=InstrumentType.OPTION,
                    side=PositionSide.SHORT,
                    quantity=1.0,
                    strike=100.0,
                    premium=4.0,
                    payoff=make_put_payoff(100.0),
                )
            ],
        )

        terminal_prices = np.array([90.0, 100.0, 110.0])
        payoff = strategy.payoff_at_expiry(terminal_prices=terminal_prices, spot=100.0)

        expected = np.array([-6.0, 4.0, 4.0])
        assert np.allclose(payoff, expected)

    def test_breakeven_analysis(self) -> None:
        strategy = Strategy(
            name="long_call",
            legs=[
                Leg(
                    instrument_type=InstrumentType.OPTION,
                    side=PositionSide.LONG,
                    quantity=1.0,
                    strike=100.0,
                    premium=5.0,
                    payoff=make_call_payoff(100.0),
                )
            ],
        )

        terminal_prices = np.array([100.0, 105.0, 110.0])
        result = strategy.analyze(terminal_prices=terminal_prices, spot=100.0)

        assert len(result.breakeven_points) == 1
        assert abs(result.breakeven_points[0] - 105.0) < 1e-8


class TestStrategyBuilders:
    """Test common strategy builders."""

    def test_covered_call_caps_upside(self) -> None:
        strategy = covered_call(strike=110.0)
        terminal_prices = np.array([90.0, 100.0, 110.0, 130.0])

        payoff = strategy.payoff_at_expiry(terminal_prices=terminal_prices, spot=100.0)
        expected = np.array([-10.0, 0.0, 10.0, 10.0])

        assert np.allclose(payoff, expected)

    def test_protective_put_floors_downside(self) -> None:
        strategy = protective_put(strike=95.0)
        terminal_prices = np.array([70.0, 95.0, 100.0, 120.0])

        payoff = strategy.payoff_at_expiry(terminal_prices=terminal_prices, spot=100.0)
        expected = np.array([-5.0, -5.0, 0.0, 20.0])

        assert np.allclose(payoff, expected)

    def test_bull_call_spread_bounded_payoff(self) -> None:
        strategy = bull_call_spread(long_strike=95.0, short_strike=105.0)
        terminal_prices = np.array([80.0, 95.0, 100.0, 105.0, 120.0])

        payoff = strategy.payoff_at_expiry(terminal_prices=terminal_prices, spot=100.0)
        expected = np.array([0.0, 0.0, 5.0, 10.0, 10.0])

        assert np.allclose(payoff, expected)

    def test_bear_put_spread_bounded_payoff(self) -> None:
        strategy = bear_put_spread(long_strike=105.0, short_strike=95.0)
        terminal_prices = np.array([80.0, 95.0, 100.0, 105.0, 120.0])

        payoff = strategy.payoff_at_expiry(terminal_prices=terminal_prices, spot=100.0)
        expected = np.array([10.0, 10.0, 5.0, 0.0, 0.0])

        assert np.allclose(payoff, expected)

    def test_long_straddle_has_convex_payoff(self) -> None:
        strategy = long_straddle(strike=100.0)
        terminal_prices = np.array([80.0, 100.0, 120.0])

        payoff = strategy.payoff_at_expiry(terminal_prices=terminal_prices, spot=100.0)
        expected = np.array([20.0, 0.0, 20.0])

        assert np.allclose(payoff, expected)

    def test_short_strangle_collects_inside_range(self) -> None:
        strategy = short_strangle(put_strike=90.0, call_strike=110.0)
        terminal_prices = np.array([80.0, 90.0, 100.0, 110.0, 120.0])

        payoff = strategy.payoff_at_expiry(terminal_prices=terminal_prices, spot=100.0)
        expected = np.array([-10.0, 0.0, 0.0, 0.0, -10.0])

        assert np.allclose(payoff, expected)

    def test_cash_secured_put_matches_short_put_payoff(self) -> None:
        strategy = cash_secured_put(strike=100.0)
        terminal_prices = np.array([80.0, 100.0, 120.0])

        payoff = strategy.payoff_at_expiry(terminal_prices=terminal_prices, spot=100.0)
        expected = np.array([-20.0, 0.0, 0.0])

        assert np.allclose(payoff, expected)

    def test_iron_condor_peaks_in_middle(self) -> None:
        strategy = iron_condor(
            long_put_strike=85.0,
            short_put_strike=95.0,
            short_call_strike=105.0,
            long_call_strike=115.0,
        )
        terminal_prices = np.array([80.0, 90.0, 100.0, 110.0, 120.0])

        payoff = strategy.payoff_at_expiry(terminal_prices=terminal_prices, spot=100.0)

        assert payoff[2] >= payoff[1]
        assert payoff[2] >= payoff[3]
        assert payoff[0] <= payoff[1]
        assert payoff[4] <= payoff[3]


class TestStrategySimulation:
    """Test strategy simulation scaffolding."""

    def test_strategy_simulator_runs(self) -> None:
        model = GBMModel(volatility=0.2)
        strategy = covered_call(strike=110.0)
        simulator = StrategySimulator(model=model, strategy=strategy)

        rng = create_rng(seed=42)
        result = simulator.simulate(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            horizon=1.0,
            n_paths=5000,
            n_steps=252,
            rng=rng,
        )

        assert result.strategy_name == "covered_call"
        assert len(result.pnl) == 5000
        assert "model" in result.metadata
        assert "strategy" in result.metadata
        assert 0.0 <= result.probability_of_profit <= 1.0

    def test_simulate_from_paths(self) -> None:
        model = GBMModel(volatility=0.2)
        strategy = covered_call(strike=110.0)
        simulator = StrategySimulator(model=model, strategy=strategy)

        rng = create_rng(seed=42)
        paths = model.simulate_paths(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            n_paths=1000,
            n_steps=50,
            horizon=1.0,
            rng=rng,
        )

        result = simulator.simulate_from_paths(paths)
        assert len(result.pnl) == 1000
        assert result.metadata["source"] == "provided_paths"


# Made with Bob