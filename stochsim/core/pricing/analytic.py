"""
Analytical option pricing formulas.

This module implements closed-form solutions for option pricing,
primarily used for validation and as control variates.
"""

import numpy as np
from scipy import stats

from stochsim.core.pricing.payoffs import OptionType
from stochsim.core.types import GreeksResult
from stochsim.exceptions import PricingError


class BlackScholesMerton:
    """
    Black-Scholes-Merton analytical pricing for European options.

    Implements the classic BSM formula for European calls and puts,
    along with all first-order and some second-order Greeks.

    References
    ----------
    Black, F., & Scholes, M. (1973). The pricing of options and corporate
    liabilities. Journal of Political Economy, 81(3), 637-654.

    Merton, R. C. (1973). Theory of rational option pricing. Bell Journal
    of Economics and Management Science, 4(1), 141-183.
    """

    @staticmethod
    def price(
        spot: float,
        strike: float,
        rate: float,
        dividend: float,
        volatility: float,
        time_to_maturity: float,
        option_type: OptionType,
    ) -> float:
        """
        Compute European option price using BSM formula.

        Parameters
        ----------
        spot : float
            Current spot price.
        strike : float
            Strike price.
        rate : float
            Risk-free interest rate (continuously compounded).
        dividend : float
            Continuous dividend yield.
        volatility : float
            Volatility (annualized).
        time_to_maturity : float
            Time to maturity in years.
        option_type : OptionType
            CALL or PUT.

        Returns
        -------
        float
            Option price.

        Raises
        ------
        PricingError
            If inputs are invalid.

        Notes
        -----
        Call price:
            C = S*e^(-qT)*N(d1) - K*e^(-rT)*N(d2)

        Put price:
            P = K*e^(-rT)*N(-d2) - S*e^(-qT)*N(-d1)

        where:
            d1 = [ln(S/K) + (r - q + σ²/2)T] / (σ√T)
            d2 = d1 - σ√T
        """
        if spot <= 0:
            raise PricingError(f"spot must be positive, got {spot}")
        if strike <= 0:
            raise PricingError(f"strike must be positive, got {strike}")
        if volatility <= 0:
            raise PricingError(f"volatility must be positive, got {volatility}")
        if time_to_maturity <= 0:
            raise PricingError(f"time_to_maturity must be positive, got {time_to_maturity}")

        # Compute d1 and d2
        d1, d2 = BlackScholesMerton._compute_d1_d2(
            spot, strike, rate, dividend, volatility, time_to_maturity
        )

        # Discount factors
        discount_factor = np.exp(-rate * time_to_maturity)
        forward_factor = np.exp(-dividend * time_to_maturity)

        if option_type == OptionType.CALL:
            price = spot * forward_factor * stats.norm.cdf(d1) - strike * discount_factor * stats.norm.cdf(d2)
        else:  # PUT
            price = strike * discount_factor * stats.norm.cdf(-d2) - spot * forward_factor * stats.norm.cdf(-d1)

        return float(price)

    @staticmethod
    def greeks(
        spot: float,
        strike: float,
        rate: float,
        dividend: float,
        volatility: float,
        time_to_maturity: float,
        option_type: OptionType,
    ) -> GreeksResult:
        """
        Compute option Greeks using BSM formulas.

        Parameters
        ----------
        spot : float
            Current spot price.
        strike : float
            Strike price.
        rate : float
            Risk-free rate.
        dividend : float
            Dividend yield.
        volatility : float
            Volatility.
        time_to_maturity : float
            Time to maturity.
        option_type : OptionType
            CALL or PUT.

        Returns
        -------
        GreeksResult
            All Greeks (delta, gamma, vega, theta, rho, vanna, volga).

        Notes
        -----
        Delta (∂V/∂S):
            Call: e^(-qT) * N(d1)
            Put:  -e^(-qT) * N(-d1)

        Gamma (∂²V/∂S²):
            e^(-qT) * n(d1) / (S * σ * √T)

        Vega (∂V/∂σ):
            S * e^(-qT) * n(d1) * √T

        Theta (∂V/∂t):
            Complex formula involving n(d1), N(d2), etc.

        Rho (∂V/∂r):
            Call: K * T * e^(-rT) * N(d2)
            Put:  -K * T * e^(-rT) * N(-d2)
        """
        d1, d2 = BlackScholesMerton._compute_d1_d2(
            spot, strike, rate, dividend, volatility, time_to_maturity
        )

        sqrt_t = np.sqrt(time_to_maturity)
        discount_factor = np.exp(-rate * time_to_maturity)
        forward_factor = np.exp(-dividend * time_to_maturity)

        # Standard normal PDF at d1
        n_d1 = stats.norm.pdf(d1)

        # Delta
        if option_type == OptionType.CALL:
            delta = forward_factor * stats.norm.cdf(d1)
        else:
            delta = -forward_factor * stats.norm.cdf(-d1)

        # Gamma (same for call and put)
        gamma = forward_factor * n_d1 / (spot * volatility * sqrt_t)

        # Vega (same for call and put, often divided by 100 for 1% change)
        vega = spot * forward_factor * n_d1 * sqrt_t / 100.0

        # Theta (per day, so divide by 365)
        if option_type == OptionType.CALL:
            theta = (
                -spot * forward_factor * n_d1 * volatility / (2 * sqrt_t)
                - rate * strike * discount_factor * stats.norm.cdf(d2)
                + dividend * spot * forward_factor * stats.norm.cdf(d1)
            ) / 365.0
        else:
            theta = (
                -spot * forward_factor * n_d1 * volatility / (2 * sqrt_t)
                + rate * strike * discount_factor * stats.norm.cdf(-d2)
                - dividend * spot * forward_factor * stats.norm.cdf(-d1)
            ) / 365.0

        # Rho (per 1% change in rate)
        if option_type == OptionType.CALL:
            rho = strike * time_to_maturity * discount_factor * stats.norm.cdf(d2) / 100.0
        else:
            rho = -strike * time_to_maturity * discount_factor * stats.norm.cdf(-d2) / 100.0

        # Vanna (∂²V/∂S∂σ)
        vanna = -forward_factor * n_d1 * d2 / volatility / 100.0

        # Volga (∂²V/∂σ²)
        volga = spot * forward_factor * n_d1 * sqrt_t * d1 * d2 / volatility / 10000.0

        return GreeksResult(
            delta=float(delta),
            gamma=float(gamma),
            vega=float(vega),
            theta=float(theta),
            rho=float(rho),
            vanna=float(vanna),
            volga=float(volga),
        )

    @staticmethod
    def implied_volatility(
        price: float,
        spot: float,
        strike: float,
        rate: float,
        dividend: float,
        time_to_maturity: float,
        option_type: OptionType,
        initial_guess: float = 0.3,
        tolerance: float = 1e-6,
        max_iterations: int = 100,
    ) -> float:
        """
        Compute implied volatility using Newton-Raphson method.

        Parameters
        ----------
        price : float
            Observed option price.
        spot : float
            Current spot price.
        strike : float
            Strike price.
        rate : float
            Risk-free rate.
        dividend : float
            Dividend yield.
        time_to_maturity : float
            Time to maturity.
        option_type : OptionType
            CALL or PUT.
        initial_guess : float, default 0.3
            Initial volatility guess.
        tolerance : float, default 1e-6
            Convergence tolerance.
        max_iterations : int, default 100
            Maximum iterations.

        Returns
        -------
        float
            Implied volatility.

        Raises
        ------
        PricingError
            If Newton-Raphson does not converge.
        """
        vol = initial_guess

        for i in range(max_iterations):
            # Compute price and vega at current vol
            bsm_price = BlackScholesMerton.price(
                spot, strike, rate, dividend, vol, time_to_maturity, option_type
            )
            greeks = BlackScholesMerton.greeks(
                spot, strike, rate, dividend, vol, time_to_maturity, option_type
            )

            # Newton-Raphson update: vol_new = vol - f(vol) / f'(vol)
            # where f(vol) = BSM_price(vol) - market_price
            # and f'(vol) = vega
            price_diff = bsm_price - price
            vega_actual = greeks.vega * 100.0  # Convert back from per-1% to actual

            if abs(price_diff) < tolerance:
                return vol

            if vega_actual < 1e-10:
                raise PricingError("Vega too small, cannot compute implied volatility")

            vol = vol - price_diff / vega_actual

            # Keep volatility positive
            vol = max(vol, 1e-6)

        raise PricingError(
            f"Implied volatility did not converge after {max_iterations} iterations"
        )

    @staticmethod
    def _compute_d1_d2(
        spot: float,
        strike: float,
        rate: float,
        dividend: float,
        volatility: float,
        time_to_maturity: float,
    ) -> tuple[float, float]:
        """
        Compute d1 and d2 for BSM formula.

        Parameters
        ----------
        spot : float
            Spot price.
        strike : float
            Strike price.
        rate : float
            Risk-free rate.
        dividend : float
            Dividend yield.
        volatility : float
            Volatility.
        time_to_maturity : float
            Time to maturity.

        Returns
        -------
        tuple[float, float]
            (d1, d2)
        """
        sqrt_t = np.sqrt(time_to_maturity)
        d1 = (
            np.log(spot / strike) + (rate - dividend + 0.5 * volatility**2) * time_to_maturity
        ) / (volatility * sqrt_t)
        d2 = d1 - volatility * sqrt_t
        return float(d1), float(d2)

# Made with Bob
