"""
Finite difference Greeks estimation.

This module implements Greeks computation using finite difference
approximations with common random numbers for variance reduction.
"""

from typing import Optional

import numpy as np

from stochsim.core.engine.rng import create_rng, get_rng_state, set_rng_state
from stochsim.core.models.base import StochasticModel
from stochsim.core.pricing.monte_carlo import MonteCarloPricer
from stochsim.core.pricing.payoffs import Payoff
from stochsim.core.types import GreeksResult
from stochsim.exceptions import PricingError


class FiniteDifferenceGreeks:
    """
    Compute Greeks using finite difference approximations.

    This estimator uses central differences with common random numbers
    (CRN) to dramatically reduce variance. The same random paths are
    used for all bumped scenarios.

    Parameters
    ----------
    model : StochasticModel
        Stochastic model for path generation.
    payoff : Payoff
        Option payoff function.
    spot_bump : float, default 0.01
        Relative bump size for spot (1% = 0.01).
    vol_bump : float, default 0.01
        Absolute bump size for volatility (1% = 0.01).
    rate_bump : float, default 0.0001
        Absolute bump size for rate (1bp = 0.0001).
    time_bump : float, default 1/365
        Time bump in years (default 1 day).

    Notes
    -----
    Central difference formulas:

    Delta: (V(S+h) - V(S-h)) / (2h)
    Gamma: (V(S+h) - 2V(S) + V(S-h)) / h²
    Vega:  (V(σ+h) - V(σ-h)) / (2h)
    Theta: (V(t+h) - V(t)) / h  [forward difference]
    Rho:   (V(r+h) - V(r-h)) / (2h)

    Using common random numbers means the same random seed is used
    for all scenarios, which dramatically reduces variance.
    """

    def __init__(
        self,
        model: StochasticModel,
        payoff: Payoff,
        spot_bump: float = 0.01,
        vol_bump: float = 0.01,
        rate_bump: float = 0.0001,
        time_bump: float = 1.0 / 365.0,
    ) -> None:
        """
        Initialize finite difference Greeks estimator.

        Parameters
        ----------
        model : StochasticModel
            Pricing model.
        payoff : Payoff
            Option payoff.
        spot_bump : float
            Relative spot bump (default 1%).
        vol_bump : float
            Absolute volatility bump (default 1%).
        rate_bump : float
            Absolute rate bump (default 1bp).
        time_bump : float
            Time bump in years (default 1 day).
        """
        self.model = model
        self.payoff = payoff
        self.spot_bump = spot_bump
        self.vol_bump = vol_bump
        self.rate_bump = rate_bump
        self.time_bump = time_bump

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
        Compute all Greeks using finite differences.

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
            Number of Monte Carlo paths.
        n_steps : int
            Number of time steps.
        rng : numpy.random.Generator
            Random number generator.

        Returns
        -------
        GreeksResult
            All Greeks with standard errors.

        Raises
        ------
        PricingError
            If computation fails.
        """
        try:
            pricer = MonteCarloPricer(model=self.model, payoff=self.payoff)

            # Save RNG state for common random numbers
            base_state = get_rng_state(rng)

            # Base case
            set_rng_state(rng, base_state)
            v_base = pricer.price(
                spot=spot,
                rate=rate,
                dividend=dividend,
                horizon=horizon,
                n_paths=n_paths,
                n_steps=n_steps,
                rng=rng,
            )

            # Delta: bump spot
            h_spot = spot * self.spot_bump
            set_rng_state(rng, base_state)
            v_spot_up = pricer.price(
                spot=spot + h_spot,
                rate=rate,
                dividend=dividend,
                horizon=horizon,
                n_paths=n_paths,
                n_steps=n_steps,
                rng=rng,
            )

            set_rng_state(rng, base_state)
            v_spot_down = pricer.price(
                spot=spot - h_spot,
                rate=rate,
                dividend=dividend,
                horizon=horizon,
                n_paths=n_paths,
                n_steps=n_steps,
                rng=rng,
            )

            delta = (v_spot_up.price - v_spot_down.price) / (2 * h_spot)
            delta_se = np.sqrt(v_spot_up.standard_error**2 + v_spot_down.standard_error**2) / (
                2 * h_spot
            )

            # Gamma: second derivative
            gamma = (v_spot_up.price - 2 * v_base.price + v_spot_down.price) / (h_spot**2)
            gamma_se = np.sqrt(
                v_spot_up.standard_error**2
                + 4 * v_base.standard_error**2
                + v_spot_down.standard_error**2
            ) / (h_spot**2)

            # Vega: bump volatility (need to create new model)
            base_vol = self._get_model_volatility()
            h_vol = self.vol_bump

            model_vol_up = self._create_bumped_model(base_vol + h_vol)
            pricer_vol_up = MonteCarloPricer(model=model_vol_up, payoff=self.payoff)
            set_rng_state(rng, base_state)
            v_vol_up = pricer_vol_up.price(
                spot=spot,
                rate=rate,
                dividend=dividend,
                horizon=horizon,
                n_paths=n_paths,
                n_steps=n_steps,
                rng=rng,
            )

            model_vol_down = self._create_bumped_model(base_vol - h_vol)
            pricer_vol_down = MonteCarloPricer(model=model_vol_down, payoff=self.payoff)
            set_rng_state(rng, base_state)
            v_vol_down = pricer_vol_down.price(
                spot=spot,
                rate=rate,
                dividend=dividend,
                horizon=horizon,
                n_paths=n_paths,
                n_steps=n_steps,
                rng=rng,
            )

            vega = (v_vol_up.price - v_vol_down.price) / (2 * h_vol)
            vega_se = np.sqrt(v_vol_up.standard_error**2 + v_vol_down.standard_error**2) / (
                2 * h_vol
            )

            # Theta: bump time (forward difference)
            h_time = self.time_bump
            if horizon > h_time:
                set_rng_state(rng, base_state)
                v_time_forward = pricer.price(
                    spot=spot,
                    rate=rate,
                    dividend=dividend,
                    horizon=horizon - h_time,
                    n_paths=n_paths,
                    n_steps=n_steps,
                    rng=rng,
                )
                theta = (v_time_forward.price - v_base.price) / h_time
                theta_se = np.sqrt(
                    v_time_forward.standard_error**2 + v_base.standard_error**2
                ) / h_time
            else:
                theta = 0.0
                theta_se = 0.0

            # Rho: bump rate
            h_rate = self.rate_bump
            set_rng_state(rng, base_state)
            v_rate_up = pricer.price(
                spot=spot,
                rate=rate + h_rate,
                dividend=dividend,
                horizon=horizon,
                n_paths=n_paths,
                n_steps=n_steps,
                rng=rng,
            )

            set_rng_state(rng, base_state)
            v_rate_down = pricer.price(
                spot=spot,
                rate=rate - h_rate,
                dividend=dividend,
                horizon=horizon,
                n_paths=n_paths,
                n_steps=n_steps,
                rng=rng,
            )

            rho = (v_rate_up.price - v_rate_down.price) / (2 * h_rate)
            rho_se = np.sqrt(v_rate_up.standard_error**2 + v_rate_down.standard_error**2) / (
                2 * h_rate
            )

            standard_errors = {
                "delta": float(delta_se),
                "gamma": float(gamma_se),
                "vega": float(vega_se),
                "theta": float(theta_se),
                "rho": float(rho_se),
            }

            return GreeksResult(
                delta=float(delta),
                gamma=float(gamma),
                vega=float(vega),
                theta=float(theta),
                rho=float(rho),
                standard_errors=standard_errors,
            )

        except Exception as e:
            raise PricingError(f"Finite difference Greeks computation failed: {e}") from e

    def _get_model_volatility(self) -> float:
        """
        Extract volatility from model.

        Returns
        -------
        float
            Model volatility.

        Raises
        ------
        PricingError
            If model doesn't have volatility parameter.
        """
        params = self.model.parameters()
        if "volatility" in params:
            return params["volatility"]
        else:
            raise PricingError(
                f"Model {self.model.__class__.__name__} does not have volatility parameter"
            )

    def _create_bumped_model(self, new_volatility: float) -> StochasticModel:
        """
        Create a new model instance with bumped volatility.

        Parameters
        ----------
        new_volatility : float
            New volatility value.

        Returns
        -------
        StochasticModel
            Model with bumped volatility.
        """
        params = self.model.parameters()
        params["volatility"] = new_volatility
        return self.model.__class__.from_parameters(**params)

# Made with Bob
