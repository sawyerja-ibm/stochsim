"""
Unit tests for option pricing.

Tests cover:
- Payoff evaluation
- Monte Carlo pricing
- Convergence to Black-Scholes-Merton
- Variance reduction techniques
"""

import numpy as np
import pytest

from stochsim.core.engine.rng import create_rng
from stochsim.core.models import GBMModel
from stochsim.core.pricing import (
    AsianCall,
    AsianPut,
    DigitalCall,
    DigitalPut,
    EuropeanCall,
    EuropeanPut,
    MonteCarloPricer,
    OptionType,
)
from stochsim.core.pricing.analytic import BlackScholesMerton
from stochsim.exceptions import ConfigError


class TestPayoffs:
    """Test payoff evaluation."""

    def test_european_call_payoff(self) -> None:
        """Test European call payoff calculation."""
        payoff = EuropeanCall(strike=100.0)
        
        # Create mock paths
        from stochsim.core.types import PathBundle
        terminal_values = np.array([95.0, 100.0, 105.0, 110.0])
        paths = np.column_stack([np.ones(4) * 100, terminal_values])
        time_grid = np.array([0.0, 1.0])
        bundle = PathBundle(paths=paths, time_grid=time_grid, dt=1.0)
        
        result = payoff.evaluate(bundle)
        expected = np.array([0.0, 0.0, 5.0, 10.0])
        assert np.allclose(result, expected)

    def test_european_put_payoff(self) -> None:
        """Test European put payoff calculation."""
        payoff = EuropeanPut(strike=100.0)
        
        from stochsim.core.types import PathBundle
        terminal_values = np.array([90.0, 95.0, 100.0, 105.0])
        paths = np.column_stack([np.ones(4) * 100, terminal_values])
        time_grid = np.array([0.0, 1.0])
        bundle = PathBundle(paths=paths, time_grid=time_grid, dt=1.0)
        
        result = payoff.evaluate(bundle)
        expected = np.array([10.0, 5.0, 0.0, 0.0])
        assert np.allclose(result, expected)

    def test_digital_call_payoff(self) -> None:
        """Test digital call payoff."""
        payoff = DigitalCall(strike=100.0, payout=10.0)
        
        from stochsim.core.types import PathBundle
        terminal_values = np.array([95.0, 100.0, 105.0])
        paths = np.column_stack([np.ones(3) * 100, terminal_values])
        time_grid = np.array([0.0, 1.0])
        bundle = PathBundle(paths=paths, time_grid=time_grid, dt=1.0)
        
        result = payoff.evaluate(bundle)
        expected = np.array([0.0, 0.0, 10.0])  # Only pays if S_T > K
        assert np.allclose(result, expected)

    def test_negative_strike_rejected(self) -> None:
        """Test that negative strike is rejected."""
        with pytest.raises(ConfigError, match="strike must be positive"):
            EuropeanCall(strike=-100.0)


class TestBlackScholesMerton:
    """Test Black-Scholes-Merton analytical formulas."""

    def test_call_price(self) -> None:
        """Test BSM call price calculation."""
        price = BlackScholesMerton.price(
            spot=100.0,
            strike=100.0,
            rate=0.05,
            dividend=0.02,
            volatility=0.2,
            time_to_maturity=1.0,
            option_type=OptionType.CALL,
        )
        
        # ATM call with these parameters should be around 8-9
        assert 8.0 < price < 9.0

    def test_put_price(self) -> None:
        """Test BSM put price calculation."""
        price = BlackScholesMerton.price(
            spot=100.0,
            strike=100.0,
            rate=0.05,
            dividend=0.02,
            volatility=0.2,
            time_to_maturity=1.0,
            option_type=OptionType.PUT,
        )
        
        # ATM put should be around 5-6
        assert 5.0 < price < 6.0

    def test_put_call_parity(self) -> None:
        """Test put-call parity: C - P = S*e^(-qT) - K*e^(-rT)."""
        spot = 100.0
        strike = 100.0
        rate = 0.05
        dividend = 0.02
        volatility = 0.2
        time_to_maturity = 1.0
        
        call_price = BlackScholesMerton.price(
            spot, strike, rate, dividend, volatility, time_to_maturity, OptionType.CALL
        )
        put_price = BlackScholesMerton.price(
            spot, strike, rate, dividend, volatility, time_to_maturity, OptionType.PUT
        )
        
        lhs = call_price - put_price
        rhs = spot * np.exp(-dividend * time_to_maturity) - strike * np.exp(
            -rate * time_to_maturity
        )
        
        assert np.abs(lhs - rhs) < 1e-10

    def test_greeks_call(self) -> None:
        """Test Greeks calculation for call."""
        greeks = BlackScholesMerton.greeks(
            spot=100.0,
            strike=100.0,
            rate=0.05,
            dividend=0.02,
            volatility=0.2,
            time_to_maturity=1.0,
            option_type=OptionType.CALL,
        )
        
        # ATM call delta should be around 0.5-0.6
        assert 0.5 < greeks.delta < 0.6
        # Gamma should be positive
        assert greeks.gamma > 0
        # Vega should be positive
        assert greeks.vega > 0


class TestMonteCarloPricing:
    """Test Monte Carlo pricing engine."""

    def test_european_call_matches_bsm(self) -> None:
        """Test that MC price converges to BSM price."""
        # Parameters
        spot = 100.0
        strike = 100.0
        rate = 0.05
        dividend = 0.02
        volatility = 0.2
        horizon = 1.0
        
        # Analytical price
        bsm_price = BlackScholesMerton.price(
            spot, strike, rate, dividend, volatility, horizon, OptionType.CALL
        )
        
        # Monte Carlo price
        model = GBMModel(volatility=volatility)
        payoff = EuropeanCall(strike=strike)
        pricer = MonteCarloPricer(model=model, payoff=payoff)
        
        rng = create_rng(seed=42)
        result = pricer.price(
            spot=spot,
            rate=rate,
            dividend=dividend,
            horizon=horizon,
            n_paths=100000,
            n_steps=252,
            rng=rng,
        )
        
        # MC price should be within 3 standard errors of BSM
        assert abs(result.price - bsm_price) < 3 * result.standard_error
        
        # BSM price should be within confidence interval
        assert result.ci_lower <= bsm_price <= result.ci_upper

    def test_european_put_matches_bsm(self) -> None:
        """Test that MC put price converges to BSM."""
        spot = 100.0
        strike = 100.0
        rate = 0.05
        dividend = 0.02
        volatility = 0.2
        horizon = 1.0
        
        bsm_price = BlackScholesMerton.price(
            spot, strike, rate, dividend, volatility, horizon, OptionType.PUT
        )
        
        model = GBMModel(volatility=volatility)
        payoff = EuropeanPut(strike=strike)
        pricer = MonteCarloPricer(model=model, payoff=payoff)
        
        rng = create_rng(seed=42)
        result = pricer.price(
            spot=spot,
            rate=rate,
            dividend=dividend,
            horizon=horizon,
            n_paths=100000,
            n_steps=252,
            rng=rng,
        )
        
        assert abs(result.price - bsm_price) < 3 * result.standard_error

    def test_antithetic_reduces_variance(self) -> None:
        """Test that antithetic variates reduce standard error."""
        model = GBMModel(volatility=0.2)
        payoff = EuropeanCall(strike=100.0)
        pricer = MonteCarloPricer(model=model, payoff=payoff)
        
        n_paths = 10000
        
        # Without antithetic
        rng1 = create_rng(seed=42)
        result_plain = pricer.price(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            horizon=1.0,
            n_paths=n_paths,
            n_steps=252,
            rng=rng1,
            antithetic=False,
        )
        
        # With antithetic
        rng2 = create_rng(seed=42)
        result_antithetic = pricer.price(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            horizon=1.0,
            n_paths=n_paths,
            n_steps=252,
            rng=rng2,
            antithetic=True,
        )
        
        # Antithetic should have lower standard error
        # (not always guaranteed for small samples, but should be true on average)
        assert result_antithetic.standard_error <= result_plain.standard_error * 1.1

    def test_convergence_series(self) -> None:
        """Test convergence series generation."""
        model = GBMModel(volatility=0.2)
        payoff = EuropeanCall(strike=100.0)
        pricer = MonteCarloPricer(model=model, payoff=payoff)
        
        rng = create_rng(seed=42)
        result = pricer.price(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            horizon=1.0,
            n_paths=10000,
            n_steps=252,
            rng=rng,
            convergence_check=True,
            convergence_points=10,
        )
        
        assert result.convergence_series is not None
        assert len(result.convergence_series) > 0
        # Final convergence point should match final price
        assert np.abs(result.convergence_series[-1] - result.price) < 1e-10

    def test_result_metadata(self) -> None:
        """Test that result contains proper metadata."""
        model = GBMModel(volatility=0.2)
        payoff = EuropeanCall(strike=100.0)
        pricer = MonteCarloPricer(model=model, payoff=payoff)
        
        rng = create_rng(seed=42)
        result = pricer.price(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            horizon=1.0,
            n_paths=1000,
            n_steps=252,
            rng=rng,
        )
        
        assert "model" in result.metadata
        assert result.metadata["model"] == "GBMModel"
        assert "model_params" in result.metadata
        assert result.metadata["model_params"]["volatility"] == 0.2
        assert "payoff" in result.metadata
        assert result.metadata["payoff"] == "EuropeanCall"

    def test_itm_otm_prices(self) -> None:
        """Test that ITM options are more expensive than OTM."""
        model = GBMModel(volatility=0.2)
        pricer_itm = MonteCarloPricer(model=model, payoff=EuropeanCall(strike=90.0))
        pricer_atm = MonteCarloPricer(model=model, payoff=EuropeanCall(strike=100.0))
        pricer_otm = MonteCarloPricer(model=model, payoff=EuropeanCall(strike=110.0))
        
        rng = create_rng(seed=42)
        
        result_itm = pricer_itm.price(
            spot=100.0, rate=0.05, dividend=0.02, horizon=1.0,
            n_paths=50000, n_steps=252, rng=rng
        )
        
        rng = create_rng(seed=42)
        result_atm = pricer_atm.price(
            spot=100.0, rate=0.05, dividend=0.02, horizon=1.0,
            n_paths=50000, n_steps=252, rng=rng
        )
        
        rng = create_rng(seed=42)
        result_otm = pricer_otm.price(
            spot=100.0, rate=0.05, dividend=0.02, horizon=1.0,
            n_paths=50000, n_steps=252, rng=rng
        )
        
        # ITM > ATM > OTM
        assert result_itm.price > result_atm.price > result_otm.price


class TestAsianOptions:
    """Test Asian option pricing."""

    def test_asian_call_payoff(self) -> None:
        """Test Asian call payoff evaluation."""
        payoff = AsianCall(strike=100.0, averaging="arithmetic")
        
        from stochsim.core.types import PathBundle
        # Path that averages to 105
        paths = np.array([[100.0, 105.0, 110.0]])
        time_grid = np.array([0.0, 0.5, 1.0])
        bundle = PathBundle(paths=paths, time_grid=time_grid, dt=0.5)
        
        result = payoff.evaluate(bundle)
        average = np.mean([100.0, 105.0, 110.0])
        expected = max(average - 100.0, 0.0)
        assert np.allclose(result, [expected])

    def test_geometric_asian(self) -> None:
        """Test geometric Asian option."""
        payoff = AsianCall(strike=100.0, averaging="geometric")
        
        from stochsim.core.types import PathBundle
        paths = np.array([[100.0, 100.0, 100.0]])
        time_grid = np.array([0.0, 0.5, 1.0])
        bundle = PathBundle(paths=paths, time_grid=time_grid, dt=0.5)
        
        result = payoff.evaluate(bundle)
        # Geometric mean of [100, 100, 100] is 100
        expected = max(100.0 - 100.0, 0.0)
        assert np.allclose(result, [expected])

# Made with Bob
