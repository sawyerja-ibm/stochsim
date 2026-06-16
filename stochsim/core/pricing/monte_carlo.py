"""
Monte Carlo option pricing engine.

This module implements Monte Carlo pricing for European-style options
with support for variance reduction techniques and convergence diagnostics.
"""

import time
from typing import Optional

import numpy as np

from stochsim.core.models.base import StochasticModel
from stochsim.core.pricing.payoffs import Payoff
from stochsim.core.types import PathBundle, PriceResult
from stochsim.exceptions import PricingError


class MonteCarloPricer:
    """
    Monte Carlo pricer for European-style options.

    This pricer simulates paths under a stochastic model, evaluates
    the payoff on each path, and computes the discounted expectation.

    Parameters
    ----------
    model : StochasticModel
        Stochastic model for path generation.
    payoff : Payoff
        Option payoff function.

    Attributes
    ----------
    model : StochasticModel
        The pricing model.
    payoff : Payoff
        The option payoff.

    Examples
    --------
    >>> from stochsim.core.models import GBMModel
    >>> from stochsim.core.pricing.payoffs import EuropeanCall
    >>> from stochsim.core.engine.rng import create_rng
    >>>
    >>> model = GBMModel(volatility=0.2)
    >>> payoff = EuropeanCall(strike=100.0)
    >>> pricer = MonteCarloPricer(model=model, payoff=payoff)
    >>>
    >>> rng = create_rng(seed=42)
    >>> result = pricer.price(
    ...     spot=100.0,
    ...     rate=0.05,
    ...     dividend=0.02,
    ...     horizon=1.0,
    ...     n_paths=100000,
    ...     n_steps=252,
    ...     rng=rng
    ... )
    >>> print(f"Price: {result.price:.4f} ± {result.standard_error:.4f}")
    """

    def __init__(self, model: StochasticModel, payoff: Payoff) -> None:
        """
        Initialize Monte Carlo pricer.

        Parameters
        ----------
        model : StochasticModel
            Model for path simulation.
        payoff : Payoff
            Option payoff function.
        """
        self.model = model
        self.payoff = payoff

    def price(
        self,
        *,
        spot: float,
        rate: float,
        dividend: float,
        horizon: float,
        n_paths: int,
        n_steps: int,
        rng: np.random.Generator,
        antithetic: bool = False,
        convergence_check: bool = False,
        convergence_points: int = 10,
    ) -> PriceResult:
        """
        Price option using Monte Carlo simulation.

        Parameters
        ----------
        spot : float
            Initial spot price.
        rate : float
            Risk-free interest rate (continuously compounded).
        dividend : float
            Continuous dividend yield.
        horizon : float
            Time to maturity in years.
        n_paths : int
            Number of Monte Carlo paths.
        n_steps : int
            Number of time steps per path.
        rng : numpy.random.Generator
            Random number generator for reproducibility.
        antithetic : bool, default False
            Use antithetic variates for variance reduction.
        convergence_check : bool, default False
            Compute convergence series for diagnostics.
        convergence_points : int, default 10
            Number of intermediate points for convergence series.

        Returns
        -------
        PriceResult
            Pricing result with price, standard error, and confidence interval.

        Raises
        ------
        PricingError
            If pricing fails or produces invalid results.

        Notes
        -----
        The option price is computed as:

            V_0 = e^{-rT} E[Payoff(S_T)]

        where the expectation is estimated via Monte Carlo simulation.
        """
        start_time = time.time()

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
                antithetic=antithetic,
            )

            # Evaluate payoff
            payoffs = self.payoff.evaluate(paths)

            # Discount to present value
            discount_factor = np.exp(-rate * horizon)
            discounted_payoffs = discount_factor * payoffs

            # Compute price and standard error
            price = np.mean(discounted_payoffs)
            std_error = np.std(discounted_payoffs, ddof=1) / np.sqrt(paths.n_paths)

            # 95% confidence interval (1.96 standard errors)
            ci_lower = price - 1.96 * std_error
            ci_upper = price + 1.96 * std_error

            # Convergence series if requested
            convergence_series: Optional[np.ndarray] = None
            if convergence_check and convergence_points > 0:
                convergence_series = self._compute_convergence_series(
                    discounted_payoffs, convergence_points
                )

            # Metadata
            metadata = {
                "spot": spot,
                "rate": rate,
                "dividend": dividend,
                "horizon": horizon,
                "antithetic": antithetic,
                "model": self.model.__class__.__name__,
                "model_params": self.model.parameters(),
                "payoff": self.payoff.__class__.__name__,
            }

            wall_time = time.time() - start_time

            return PriceResult(
                price=price,
                standard_error=std_error,
                ci_lower=ci_lower,
                ci_upper=ci_upper,
                n_paths=paths.n_paths,
                n_steps=n_steps,
                wall_time=wall_time,
                convergence_series=convergence_series,
                metadata=metadata,
            )

        except Exception as e:
            raise PricingError(f"Monte Carlo pricing failed: {e}") from e

    def _compute_convergence_series(
        self, discounted_payoffs: np.ndarray, n_points: int
    ) -> np.ndarray:
        """
        Compute price estimates at intermediate path counts.

        This is useful for visualizing convergence and estimating
        the rate of convergence.

        Parameters
        ----------
        discounted_payoffs : ndarray
            Discounted payoff values for all paths.
        n_points : int
            Number of intermediate points to compute.

        Returns
        -------
        ndarray
            Price estimates at logarithmically-spaced path counts.
        """
        n_paths = len(discounted_payoffs)

        # Logarithmically-spaced path counts
        min_paths = max(100, n_paths // 1000)
        path_counts = np.logspace(
            np.log10(min_paths), np.log10(n_paths), num=n_points, dtype=int
        )
        path_counts = np.unique(path_counts)  # Remove duplicates

        # Compute cumulative mean at each path count
        convergence_series = np.zeros(len(path_counts))
        for i, n in enumerate(path_counts):
            convergence_series[i] = np.mean(discounted_payoffs[:n])

        return convergence_series

    def price_with_control_variate(
        self,
        *,
        spot: float,
        rate: float,
        dividend: float,
        horizon: float,
        n_paths: int,
        n_steps: int,
        rng: np.random.Generator,
        control_payoff: Payoff,
        control_price: float,
    ) -> PriceResult:
        """
        Price option using control variate variance reduction.

        The control variate technique uses a correlated instrument with
        known price to reduce variance. The adjusted estimator is:

            V̂ = V̂_MC + β(V_control - V̂_control_MC)

        where β is chosen to minimize variance.

        Parameters
        ----------
        spot : float
            Initial spot price.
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
        control_payoff : Payoff
            Control variate payoff (e.g., geometric Asian for arithmetic Asian).
        control_price : float
            Known analytical price of control variate.

        Returns
        -------
        PriceResult
            Pricing result with variance reduction.

        Notes
        -----
        For Asian options, the geometric average has a closed-form solution
        and can be used as a control variate for the arithmetic average.
        """
        start_time = time.time()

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

            # Evaluate both payoffs
            target_payoffs = self.payoff.evaluate(paths)
            control_payoffs = control_payoff.evaluate(paths)

            # Discount
            discount_factor = np.exp(-rate * horizon)
            target_discounted = discount_factor * target_payoffs
            control_discounted = discount_factor * control_payoffs

            # Compute optimal beta (covariance / variance)
            cov = np.cov(target_discounted, control_discounted)[0, 1]
            var_control = np.var(control_discounted, ddof=1)
            beta = cov / var_control if var_control > 0 else 0.0

            # Control variate adjustment
            control_mc_price = np.mean(control_discounted)
            adjusted_payoffs = target_discounted + beta * (control_price - control_mc_price)

            # Compute statistics
            price = np.mean(adjusted_payoffs)
            std_error = np.std(adjusted_payoffs, ddof=1) / np.sqrt(n_paths)
            ci_lower = price - 1.96 * std_error
            ci_upper = price + 1.96 * std_error

            # Metadata
            metadata = {
                "spot": spot,
                "rate": rate,
                "dividend": dividend,
                "horizon": horizon,
                "variance_reduction": "control_variate",
                "beta": beta,
                "control_payoff": control_payoff.__class__.__name__,
                "control_price": control_price,
                "model": self.model.__class__.__name__,
                "model_params": self.model.parameters(),
            }

            wall_time = time.time() - start_time

            return PriceResult(
                price=price,
                standard_error=std_error,
                ci_lower=ci_lower,
                ci_upper=ci_upper,
                n_paths=n_paths,
                n_steps=n_steps,
                wall_time=wall_time,
                metadata=metadata,
            )

        except Exception as e:
            raise PricingError(f"Control variate pricing failed: {e}") from e

# Made with Bob
