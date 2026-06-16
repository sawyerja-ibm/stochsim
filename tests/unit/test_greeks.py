"""
Unit tests for Greeks computation.

Tests cover:
- Finite difference Greeks with CRN
- Pathwise derivative Greeks
- Likelihood ratio method Greeks
- Convergence to analytical BSM Greeks
- Method comparison and validation
"""

import numpy as np
import pytest

from stochsim.core.engine.rng import create_rng
from stochsim.core.greeks import (
    FiniteDifferenceGreeks,
    LikelihoodRatioGreeks,
    PathwiseGreeks,
)
from stochsim.core.models import GBMModel
from stochsim.core.pricing import DigitalCall, EuropeanCall, EuropeanPut, OptionType
from stochsim.core.pricing.analytic import BlackScholesMerton
from stochsim.exceptions import PricingError


class TestFiniteDifferenceGreeks:
    """Test finite difference Greeks estimation."""

    def test_delta_matches_bsm(self) -> None:
        """Test that FD delta matches BSM delta."""
        # Parameters
        spot = 100.0
        strike = 100.0
        rate = 0.05
        dividend = 0.02
        volatility = 0.2
        horizon = 1.0

        # Analytical Greeks
        bsm_greeks = BlackScholesMerton.greeks(
            spot, strike, rate, dividend, volatility, horizon, OptionType.CALL
        )

        # Finite difference Greeks
        model = GBMModel(volatility=volatility)
        payoff = EuropeanCall(strike=strike)
        fd_greeks = FiniteDifferenceGreeks(model=model, payoff=payoff)

        rng = create_rng(seed=42)
        result = fd_greeks.compute(
            spot=spot,
            rate=rate,
            dividend=dividend,
            horizon=horizon,
            n_paths=50000,
            n_steps=252,
            rng=rng,
        )

        # Delta should match within 3 standard errors
        delta_diff = abs(result.delta - bsm_greeks.delta)
        delta_se = result.standard_errors.get("delta", 0.0)
        assert delta_diff < 3 * delta_se

    def test_gamma_positive_for_atm(self) -> None:
        """Test that gamma is positive for ATM options."""
        model = GBMModel(volatility=0.2)
        payoff = EuropeanCall(strike=100.0)
        fd_greeks = FiniteDifferenceGreeks(model=model, payoff=payoff)

        rng = create_rng(seed=42)
        result = fd_greeks.compute(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            horizon=1.0,
            n_paths=50000,
            n_steps=252,
            rng=rng,
        )

        # Gamma should be positive for ATM options
        assert result.gamma > 0

    def test_vega_positive(self) -> None:
        """Test that vega is positive (options increase with volatility)."""
        model = GBMModel(volatility=0.2)
        payoff = EuropeanCall(strike=100.0)
        fd_greeks = FiniteDifferenceGreeks(model=model, payoff=payoff)

        rng = create_rng(seed=42)
        result = fd_greeks.compute(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            horizon=1.0,
            n_paths=50000,
            n_steps=252,
            rng=rng,
        )

        assert result.vega > 0

    def test_put_delta_negative(self) -> None:
        """Test that put delta is negative."""
        model = GBMModel(volatility=0.2)
        payoff = EuropeanPut(strike=100.0)
        fd_greeks = FiniteDifferenceGreeks(model=model, payoff=payoff)

        rng = create_rng(seed=42)
        result = fd_greeks.compute(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            horizon=1.0,
            n_paths=50000,
            n_steps=252,
            rng=rng,
        )

        assert result.delta < 0


class TestPathwiseGreeks:
    """Test pathwise derivative Greeks."""

    def test_delta_matches_bsm(self) -> None:
        """Test that pathwise delta matches BSM for smooth payoff."""
        spot = 100.0
        strike = 100.0
        rate = 0.05
        dividend = 0.02
        volatility = 0.2
        horizon = 1.0

        # Analytical delta
        bsm_greeks = BlackScholesMerton.greeks(
            spot, strike, rate, dividend, volatility, horizon, OptionType.CALL
        )

        # Pathwise delta
        model = GBMModel(volatility=volatility)
        payoff = EuropeanCall(strike=strike)
        pw_greeks = PathwiseGreeks(model=model, payoff=payoff)

        rng = create_rng(seed=42)
        delta, delta_se = pw_greeks.compute_delta(
            spot=spot,
            rate=rate,
            dividend=dividend,
            horizon=horizon,
            n_paths=100000,
            n_steps=252,
            rng=rng,
        )

        # Should match within 3 standard errors
        assert abs(delta - bsm_greeks.delta) < 3 * delta_se

    def test_vega_matches_bsm(self) -> None:
        """Test that pathwise vega matches BSM."""
        spot = 100.0
        strike = 100.0
        rate = 0.05
        dividend = 0.02
        volatility = 0.2
        horizon = 1.0

        # Analytical vega
        bsm_greeks = BlackScholesMerton.greeks(
            spot, strike, rate, dividend, volatility, horizon, OptionType.CALL
        )

        # Pathwise vega
        model = GBMModel(volatility=volatility)
        payoff = EuropeanCall(strike=strike)
        pw_greeks = PathwiseGreeks(model=model, payoff=payoff)

        rng = create_rng(seed=42)
        vega, vega_se = pw_greeks.compute_vega(
            spot=spot,
            rate=rate,
            dividend=dividend,
            horizon=horizon,
            n_paths=100000,
            n_steps=252,
            rng=rng,
        )

        # Vega in BSM is per 1%, so multiply by 100
        bsm_vega_actual = bsm_greeks.vega * 100.0
        assert abs(vega - bsm_vega_actual) < 3 * vega_se

    def test_fails_for_digital(self) -> None:
        """Test that pathwise fails for discontinuous payoff."""
        model = GBMModel(volatility=0.2)
        payoff = DigitalCall(strike=100.0)
        pw_greeks = PathwiseGreeks(model=model, payoff=payoff)

        rng = create_rng(seed=42)

        # Should raise error for discontinuous payoff
        with pytest.raises(PricingError, match="not supported"):
            pw_greeks.compute_delta(
                spot=100.0,
                rate=0.05,
                dividend=0.02,
                horizon=1.0,
                n_paths=10000,
                n_steps=252,
                rng=rng,
            )

    def test_put_delta_negative(self) -> None:
        """Test that pathwise put delta is negative."""
        model = GBMModel(volatility=0.2)
        payoff = EuropeanPut(strike=100.0)
        pw_greeks = PathwiseGreeks(model=model, payoff=payoff)

        rng = create_rng(seed=42)
        delta, _ = pw_greeks.compute_delta(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            horizon=1.0,
            n_paths=50000,
            n_steps=252,
            rng=rng,
        )

        assert delta < 0


class TestLikelihoodRatioGreeks:
    """Test likelihood ratio method Greeks."""

    def test_delta_matches_bsm(self) -> None:
        """Test that LRM delta matches BSM."""
        spot = 100.0
        strike = 100.0
        rate = 0.05
        dividend = 0.02
        volatility = 0.2
        horizon = 1.0

        # Analytical delta
        bsm_greeks = BlackScholesMerton.greeks(
            spot, strike, rate, dividend, volatility, horizon, OptionType.CALL
        )

        # LRM delta
        model = GBMModel(volatility=volatility)
        payoff = EuropeanCall(strike=strike)
        lrm_greeks = LikelihoodRatioGreeks(model=model, payoff=payoff)

        rng = create_rng(seed=42)
        delta, delta_se = lrm_greeks.compute_delta(
            spot=spot,
            rate=rate,
            dividend=dividend,
            horizon=horizon,
            n_paths=100000,
            n_steps=252,
            rng=rng,
        )

        # Should match within 3 standard errors
        assert abs(delta - bsm_greeks.delta) < 3 * delta_se

    def test_works_for_digital(self) -> None:
        """Test that LRM works for discontinuous payoff."""
        model = GBMModel(volatility=0.2)
        payoff = DigitalCall(strike=100.0, payout=1.0)
        lrm_greeks = LikelihoodRatioGreeks(model=model, payoff=payoff)

        rng = create_rng(seed=42)

        # Should not raise error for discontinuous payoff
        delta, delta_se = lrm_greeks.compute_delta(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            horizon=1.0,
            n_paths=100000,
            n_steps=252,
            rng=rng,
        )

        # Delta should be finite
        assert np.isfinite(delta)
        assert delta_se > 0

    def test_vega_positive(self) -> None:
        """Test that LRM vega is positive."""
        model = GBMModel(volatility=0.2)
        payoff = EuropeanCall(strike=100.0)
        lrm_greeks = LikelihoodRatioGreeks(model=model, payoff=payoff)

        rng = create_rng(seed=42)
        vega, _ = lrm_greeks.compute_vega(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            horizon=1.0,
            n_paths=100000,
            n_steps=252,
            rng=rng,
        )

        assert vega > 0


class TestGreeksComparison:
    """Test comparison between different Greeks methods."""

    def test_pathwise_lower_variance_than_lrm(self) -> None:
        """Test that pathwise has lower variance than LRM for smooth payoffs."""
        model = GBMModel(volatility=0.2)
        payoff = EuropeanCall(strike=100.0)

        pw_greeks = PathwiseGreeks(model=model, payoff=payoff)
        lrm_greeks = LikelihoodRatioGreeks(model=model, payoff=payoff)

        n_paths = 50000

        # Pathwise delta
        rng1 = create_rng(seed=42)
        _, pw_se = pw_greeks.compute_delta(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            horizon=1.0,
            n_paths=n_paths,
            n_steps=252,
            rng=rng1,
        )

        # LRM delta
        rng2 = create_rng(seed=42)
        _, lrm_se = lrm_greeks.compute_delta(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            horizon=1.0,
            n_paths=n_paths,
            n_steps=252,
            rng=rng2,
        )

        # Pathwise should have lower standard error for smooth payoffs
        assert pw_se < lrm_se

    def test_all_methods_agree_on_sign(self) -> None:
        """Test that all methods agree on the sign of delta."""
        model = GBMModel(volatility=0.2)
        payoff = EuropeanCall(strike=100.0)

        fd_greeks = FiniteDifferenceGreeks(model=model, payoff=payoff)
        pw_greeks = PathwiseGreeks(model=model, payoff=payoff)
        lrm_greeks = LikelihoodRatioGreeks(model=model, payoff=payoff)

        # FD delta
        rng1 = create_rng(seed=42)
        fd_result = fd_greeks.compute(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            horizon=1.0,
            n_paths=50000,
            n_steps=252,
            rng=rng1,
        )

        # Pathwise delta
        rng2 = create_rng(seed=42)
        pw_delta, _ = pw_greeks.compute_delta(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            horizon=1.0,
            n_paths=50000,
            n_steps=252,
            rng=rng2,
        )

        # LRM delta
        rng3 = create_rng(seed=42)
        lrm_delta, _ = lrm_greeks.compute_delta(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            horizon=1.0,
            n_paths=50000,
            n_steps=252,
            rng=rng3,
        )

        # All should be positive for call
        assert fd_result.delta > 0
        assert pw_delta > 0
        assert lrm_delta > 0


class TestGreeksProperties:
    """Test mathematical properties of Greeks."""

    def test_delta_range(self) -> None:
        """Test that call delta is in [0, 1] and put delta in [-1, 0]."""
        model = GBMModel(volatility=0.2)

        # Call delta
        call_payoff = EuropeanCall(strike=100.0)
        pw_greeks = PathwiseGreeks(model=model, payoff=call_payoff)

        rng = create_rng(seed=42)
        call_delta, _ = pw_greeks.compute_delta(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            horizon=1.0,
            n_paths=50000,
            n_steps=252,
            rng=rng,
        )

        assert 0 <= call_delta <= 1

        # Put delta
        put_payoff = EuropeanPut(strike=100.0)
        pw_greeks_put = PathwiseGreeks(model=model, payoff=put_payoff)

        rng = create_rng(seed=42)
        put_delta, _ = pw_greeks_put.compute_delta(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            horizon=1.0,
            n_paths=50000,
            n_steps=252,
            rng=rng,
        )

        assert -1 <= put_delta <= 0

# Made with Bob
