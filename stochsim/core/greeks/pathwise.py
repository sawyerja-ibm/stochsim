"""
Pathwise derivative Greeks estimation.

This module implements Greeks computation using pathwise differentiation,
which is efficient for smooth payoffs but fails for discontinuous ones.
"""

import numpy as np
import numpy.typing as npt

from stochsim.core.models.base import StochasticModel
from stochsim.core.pricing.payoffs import Payoff
from stochsim.core.types import GreeksResult, PathBundle
from stochsim.exceptions import PricingError


class PathwiseGreeks:
    """
    Compute Greeks using pathwise derivative method.

    This method differentiates the payoff along simulated paths.
    It is highly efficient for smooth payoffs (European calls/puts)
    but fails for discontinuous payoffs (digitals, barriers).

    The pathwise estimator for delta is:

        Δ = e^{-rT} E[∂Payoff/∂S₀ * ∂S_T/∂S₀]

    For GBM, ∂S_T/∂S₀ = S_T/S₀, so:

        Δ = e^{-rT} E[∂Payoff/∂S_T * S_T/S₀]

    Parameters
    ----------
    model : StochasticModel
        Stochastic model (must be GBM for current implementation).
    payoff : Payoff
        Option payoff (must be smooth).

    Notes
    -----
    Currently only supports:
    - GBM model
    - European call/put payoffs
    - Delta and vega estimation

    For discontinuous payoffs, use LikelihoodRatioGreeks instead.

    References
    ----------
    Glasserman, P. (2003). Monte Carlo Methods in Financial Engineering.
    Chapter 7: Sensitivity Estimation.
    """

    def __init__(self, model: StochasticModel, payoff: Payoff) -> None:
        """
        Initialize pathwise Greeks estimator.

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
        Compute delta using pathwise method.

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
            If payoff is not smooth or model is not supported.
        """
        try:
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

            # Compute payoff derivative with respect to terminal price
            payoff_derivative = self._compute_payoff_derivative(paths)

            # For GBM: ∂S_T/∂S_0 = S_T / S_0
            price_derivative = paths.terminal_values / spot

            # Pathwise delta estimator
            discount_factor = np.exp(-rate * horizon)
            delta_samples = discount_factor * payoff_derivative * price_derivative

            delta = np.mean(delta_samples)
            delta_se = np.std(delta_samples, ddof=1) / np.sqrt(n_paths)

            return float(delta), float(delta_se)

        except Exception as e:
            raise PricingError(f"Pathwise delta computation failed: {e}") from e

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
        Compute vega using pathwise method.

        For GBM, the pathwise vega estimator is:

            ν = e^{-rT} E[∂Payoff/∂S_T * ∂S_T/∂σ]

        where ∂S_T/∂σ = S_T * (W_T - σT) for GBM.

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
            # Get model volatility
            params = self.model.parameters()
            if "volatility" not in params:
                raise PricingError("Model must have volatility parameter for vega")
            volatility = params["volatility"]

            # Simulate paths and save the random increments
            paths = self.model.simulate_paths(
                spot=spot,
                rate=rate,
                dividend=dividend,
                n_paths=n_paths,
                n_steps=n_steps,
                horizon=horizon,
                rng=rng,
            )

            # Compute payoff derivative
            payoff_derivative = self._compute_payoff_derivative(paths)

            # For GBM: ∂S_T/∂σ = S_T * (W_T - σT)
            # We need to reconstruct W_T from the paths
            # For GBM: S_T = S_0 * exp((r-q-σ²/2)T + σW_T)
            # So: W_T = [ln(S_T/S_0) - (r-q-σ²/2)T] / σ

            log_return = np.log(paths.terminal_values / spot)
            drift = (rate - dividend - 0.5 * volatility**2) * horizon
            w_t = (log_return - drift) / volatility

            # ∂S_T/∂σ = S_T * (W_T - σT)
            vol_derivative = paths.terminal_values * (w_t - volatility * horizon)

            # Pathwise vega estimator
            discount_factor = np.exp(-rate * horizon)
            vega_samples = discount_factor * payoff_derivative * vol_derivative

            vega = np.mean(vega_samples)
            vega_se = np.std(vega_samples, ddof=1) / np.sqrt(n_paths)

            return float(vega), float(vega_se)

        except Exception as e:
            raise PricingError(f"Pathwise vega computation failed: {e}") from e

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
        Compute Greeks using pathwise method.

        Currently computes delta and vega. Other Greeks are set to zero
        as they require more complex pathwise formulas.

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

        # Gamma, theta, rho require more complex pathwise formulas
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

    def _compute_payoff_derivative(self, paths: PathBundle) -> npt.NDArray[np.float64]:
        """
        Compute derivative of payoff with respect to terminal price.

        For European call: ∂Payoff/∂S_T = 1 if S_T > K, else 0
        For European put:  ∂Payoff/∂S_T = -1 if S_T < K, else 0

        Parameters
        ----------
        paths : PathBundle
            Simulated paths.

        Returns
        -------
        ndarray
            Payoff derivative for each path.

        Raises
        ------
        PricingError
            If payoff type is not supported.
        """
        payoff_class = self.payoff.__class__.__name__

        if payoff_class == "EuropeanCall":
            # ∂/∂S_T max(S_T - K, 0) = 1 if S_T > K, else 0
            strike = self.payoff.strike  # type: ignore
            return np.where(paths.terminal_values > strike, 1.0, 0.0)

        elif payoff_class == "EuropeanPut":
            # ∂/∂S_T max(K - S_T, 0) = -1 if S_T < K, else 0
            strike = self.payoff.strike  # type: ignore
            return np.where(paths.terminal_values < strike, -1.0, 0.0)

        else:
            raise PricingError(
                f"Pathwise method not supported for {payoff_class}. "
                f"Use LikelihoodRatioGreeks for discontinuous payoffs."
            )

# Made with Bob
