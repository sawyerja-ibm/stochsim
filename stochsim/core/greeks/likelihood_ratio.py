"""
Likelihood ratio method (LRM) for Greeks estimation.

This module implements Greeks computation using the likelihood ratio
method, which works for discontinuous payoffs where pathwise fails.
"""

import numpy as np
import numpy.typing as npt

from stochsim.core.models.base import StochasticModel
from stochsim.core.pricing.payoffs import Payoff
from stochsim.core.types import GreeksResult, PathBundle
from stochsim.exceptions import PricingError


class LikelihoodRatioGreeks:
    """
    Compute Greeks using likelihood ratio method (LRM).

    The LRM differentiates the probability density rather than the payoff,
    making it suitable for discontinuous payoffs (digitals, barriers).

    The LRM estimator for delta is:

        Δ = e^{-rT} E[Payoff * ∂ln(f)/∂S₀]

    where f is the probability density of S_T.

    For GBM, the score function is:

        ∂ln(f)/∂S₀ = (1/S₀σ√T) * [ln(S_T/S₀) - (r-q-σ²/2)T]

    Parameters
    ----------
    model : StochasticModel
        Stochastic model (must be GBM for current implementation).
    payoff : Payoff
        Option payoff (works for any payoff, including discontinuous).

    Notes
    -----
    Advantages:
    - Works for discontinuous payoffs
    - Unbiased estimator
    - Single simulation needed

    Disadvantages:
    - Higher variance than pathwise for smooth payoffs
    - Requires knowledge of density function

    References
    ----------
    Glasserman, P. (2003). Monte Carlo Methods in Financial Engineering.
    Chapter 7.2: Likelihood Ratio Method.
    """

    def __init__(self, model: StochasticModel, payoff: Payoff) -> None:
        """
        Initialize likelihood ratio Greeks estimator.

        Parameters
        ----------
        model : StochasticModel
            Pricing model.
        payoff : Payoff
            Option payoff.
        """
        self.model = model
        self.payoff = payoff

    def compute_delta(
        self,
        *,
        spot: float,
        rate: float,
        dividend: float,
        horizon: float,
        n_paths: int,
        n_steps: int,
        rng: np.random.Generator,
    ) -> tuple[float, float]:
        """
        Compute delta using likelihood ratio method.

        Parameters
        ----------
        spot : float
            Current spot price.
        rate : float
            Risk-free rate.
        dividend : float
            Dividend yield.
        horizon : float
            Time to maturity.
        n_paths : int
            Number of paths.
        n_steps : int
            Number of steps.
        rng : numpy.random.Generator
            Random number generator.

        Returns
        -------
        tuple[float, float]
            (delta, standard_error)

        Raises
        ------
        PricingError
            If computation fails.
        """
        try:
            # Get model parameters
            params = self.model.parameters()
            if "volatility" not in params:
                raise PricingError("Model must have volatility parameter")
            volatility = params["volatility"]

            # Simulate paths
            paths = self.model.simulate_paths(
                spot=spot,
                rate=rate,
                dividend=dividend,
                n_paths=n_paths,
                n_steps=n_steps,
                horizon=horizon,
                rng=rng,
            )

            # Evaluate payoff
            payoffs = self.payoff.evaluate(paths)

            # Compute score function for delta
            # For GBM: ∂ln(f)/∂S₀ = (1/S₀σ√T) * [ln(S_T/S₀) - (r-q-σ²/2)T]
            log_return = np.log(paths.terminal_values / spot)
            drift = (rate - dividend - 0.5 * volatility**2) * horizon
            sqrt_t = np.sqrt(horizon)

            score_delta = (log_return - drift) / (spot * volatility * sqrt_t)

            # LRM delta estimator
            discount_factor = np.exp(-rate * horizon)
            delta_samples = discount_factor * payoffs * score_delta

            delta = np.mean(delta_samples)
            delta_se = np.std(delta_samples, ddof=1) / np.sqrt(n_paths)

            return float(delta), float(delta_se)

        except Exception as e:
            raise PricingError(f"LRM delta computation failed: {e}") from e

    def compute_vega(
        self,
        *,
        spot: float,
        rate: float,
        dividend: float,
        horizon: float,
        n_paths: int,
        n_steps: int,
        rng: np.random.Generator,
    ) -> tuple[float, float]:
        """
        Compute vega using likelihood ratio method.

        For GBM, the score function for vega is:

            ∂ln(f)/∂σ = (1/σ) * [(ln(S_T/S₀) - (r-q-σ²/2)T)² / (σ²T) - 1]

        Parameters
        ----------
        spot : float
            Current spot price.
        rate : float
            Risk-free rate.
        dividend : float
            Dividend yield.
        horizon : float
            Time to maturity.
        n_paths : int
            Number of paths.
        n_steps : int
            Number of steps.
        rng : numpy.random.Generator
            Random number generator.

        Returns
        -------
        tuple[float, float]
            (vega, standard_error)

        Raises
        ------
        PricingError
            If computation fails.
        """
        try:
            # Get model parameters
            params = self.model.parameters()
            if "volatility" not in params:
                raise PricingError("Model must have volatility parameter")
            volatility = params["volatility"]

            # Simulate paths
            paths = self.model.simulate_paths(
                spot=spot,
                rate=rate,
                dividend=dividend,
                n_paths=n_paths,
                n_steps=n_steps,
                horizon=horizon,
                rng=rng,
            )

            # Evaluate payoff
            payoffs = self.payoff.evaluate(paths)

            # Compute score function for vega
            log_return = np.log(paths.terminal_values / spot)
            drift = (rate - dividend - 0.5 * volatility**2) * horizon

            # ∂ln(f)/∂σ = (1/σ) * [(log_return - drift)² / (σ²T) - 1]
            normalized_return = (log_return - drift) / (volatility * np.sqrt(horizon))
            score_vega = (normalized_return**2 - 1) / volatility

            # LRM vega estimator
            discount_factor = np.exp(-rate * horizon)
            vega_samples = discount_factor * payoffs * score_vega

            vega = np.mean(vega_samples)
            vega_se = np.std(vega_samples, ddof=1) / np.sqrt(n_paths)

            return float(vega), float(vega_se)

        except Exception as e:
            raise PricingError(f"LRM vega computation failed: {e}") from e

    def compute(
        self,
        *,
        spot: float,
        rate: float,
        dividend: float,
        horizon: float,
        n_paths: int,
        n_steps: int,
        rng: np.random.Generator,
    ) -> GreeksResult:
        """
        Compute Greeks using likelihood ratio method.

        Currently computes delta and vega. Other Greeks require
        additional score functions.

        Parameters
        ----------
        spot : float
            Current spot price.
        rate : float
            Risk-free rate.
        dividend : float
            Dividend yield.
        horizon : float
            Time to maturity.
        n_paths : int
            Number of paths.
        n_steps : int
            Number of steps.
        rng : numpy.random.Generator
            Random number generator.

        Returns
        -------
        GreeksResult
            Greeks with standard errors.
        """
        delta, delta_se = self.compute_delta(
            spot=spot,
            rate=rate,
            dividend=dividend,
            horizon=horizon,
            n_paths=n_paths,
            n_steps=n_steps,
            rng=rng,
        )

        vega, vega_se = self.compute_vega(
            spot=spot,
            rate=rate,
            dividend=dividend,
            horizon=horizon,
            n_paths=n_paths,
            n_steps=n_steps,
            rng=rng,
        )

        # Gamma, theta, rho require additional score functions
        # For now, return zeros (use finite difference for these)
        return GreeksResult(
            delta=delta,
            gamma=0.0,
            vega=vega,
            theta=0.0,
            rho=0.0,
            standard_errors={
                "delta": delta_se,
                "vega": vega_se,
            },
        )

# Made with Bob
