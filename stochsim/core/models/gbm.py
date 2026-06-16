"""
Geometric Brownian Motion (GBM) model.

Implements the classic Black-Scholes-Merton asset price dynamics:

    dS_t = (r - q) S_t dt + σ S_t dW_t

where:
    S_t = asset price at time t
    r = risk-free rate
    q = dividend yield
    σ = volatility
    W_t = standard Brownian motion

The exact solution is used for simulation:

    S_{t+Δt} = S_t exp((r - q - σ²/2)Δt + σ√Δt Z)

where Z ~ N(0,1).
"""

from typing import Any, Optional

import numpy as np

try:
    from numba import jit

    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False

    # Fallback decorator that does nothing
    def jit(*args: Any, **kwargs: Any) -> Any:  # type: ignore
        def decorator(func: Any) -> Any:
            return func

        return decorator if not args else decorator(args[0])


from stochsim.core.models.base import StochasticModel
from stochsim.core.types import PathBundle
from stochsim.exceptions import ConfigError


class GBMModel(StochasticModel):
    """
    Geometric Brownian Motion model for asset price dynamics.

    This is the standard model underlying Black-Scholes-Merton option
    pricing. It assumes constant volatility and log-normal returns.

    Parameters
    ----------
    volatility : float
        Annualized volatility (σ). Must be positive.

    Attributes
    ----------
    volatility : float
        The model's volatility parameter.

    Examples
    --------
    >>> import numpy as np
    >>> from stochsim.core.engine.rng import create_rng
    >>> model = GBMModel(volatility=0.2)
    >>> rng = create_rng(seed=42)
    >>> paths = model.simulate_paths(
    ...     spot=100.0,
    ...     rate=0.05,
    ...     dividend=0.02,
    ...     n_paths=10000,
    ...     n_steps=252,
    ...     horizon=1.0,
    ...     rng=rng
    ... )
    >>> paths.paths.shape
    (10000, 253)
    """

    def __init__(self, volatility: float) -> None:
        """
        Initialize GBM model.

        Parameters
        ----------
        volatility : float
            Annualized volatility (must be positive).

        Raises
        ------
        ConfigError
            If volatility is not positive.
        """
        self.volatility = volatility
        self.validate()

    def validate(self) -> None:
        """
        Validate model parameters.

        Raises
        ------
        ConfigError
            If volatility is not positive or finite.
        """
        if self.volatility <= 0:
            raise ConfigError(f"volatility must be positive, got {self.volatility}")
        if not np.isfinite(self.volatility):
            raise ConfigError(f"volatility must be finite, got {self.volatility}")

    def parameters(self) -> dict[str, float]:
        """
        Return model parameters.

        Returns
        -------
        dict[str, float]
            Dictionary with 'volatility' key.
        """
        return {"volatility": self.volatility}

    @classmethod
    def from_parameters(cls, **params: Any) -> "GBMModel":
        """
        Construct GBM model from parameters.

        Parameters
        ----------
        volatility : float
            Annualized volatility.

        Returns
        -------
        GBMModel
            Configured model instance.

        Raises
        ------
        ConfigError
            If required parameters are missing or invalid.
        """
        if "volatility" not in params:
            raise ConfigError("GBM requires 'volatility' parameter")
        return cls(volatility=params["volatility"])

    def simulate_paths(
        self,
        *,
        spot: float,
        rate: float,
        dividend: float,
        n_paths: int,
        n_steps: int,
        horizon: float,
        rng: np.random.Generator,
        antithetic: bool = False,
    ) -> PathBundle:
        """
        Simulate GBM price paths using exact log-Euler scheme.

        The exact solution is used:
            S_{t+Δt} = S_t exp((r - q - σ²/2)Δt + σ√Δt Z)

        Parameters
        ----------
        spot : float
            Initial spot price (S₀).
        rate : float
            Risk-free interest rate (continuously compounded).
        dividend : float
            Continuous dividend yield.
        n_paths : int
            Number of paths to simulate.
        n_steps : int
            Number of time steps per path.
        horizon : float
            Time horizon in years.
        rng : numpy.random.Generator
            Random number generator for reproducibility.
        antithetic : bool, default False
            If True, generate antithetic variates (doubles n_paths).

        Returns
        -------
        PathBundle
            Container with simulated paths.

        Raises
        ------
        ConfigError
            If input parameters are invalid.
        """
        # Validate inputs
        self._validate_simulation_inputs(spot, rate, dividend, n_paths, n_steps, horizon)

        # Time grid
        dt = horizon / n_steps
        time_grid = np.linspace(0, horizon, n_steps + 1)

        # Drift and diffusion terms
        drift = (rate - dividend - 0.5 * self.volatility**2) * dt
        diffusion = self.volatility * np.sqrt(dt)

        # Generate random increments
        if antithetic:
            # Generate half the paths, then create antithetic pairs
            half_paths = n_paths // 2
            z = rng.standard_normal((half_paths, n_steps))
            z = np.vstack([z, -z])  # Antithetic variates
            actual_n_paths = 2 * half_paths
        else:
            z = rng.standard_normal((n_paths, n_steps))
            actual_n_paths = n_paths

        # Use Numba-accelerated version if available
        if NUMBA_AVAILABLE:
            paths = _simulate_gbm_numba(spot, drift, diffusion, z, actual_n_paths, n_steps)
        else:
            paths = _simulate_gbm_numpy(spot, drift, diffusion, z, actual_n_paths, n_steps)

        # Validate results
        self._check_for_invalid_paths(paths, "GBM")

        return PathBundle(paths=paths, time_grid=time_grid, dt=dt)


def _simulate_gbm_numpy(
    spot: float,
    drift: float,
    diffusion: float,
    z: np.ndarray,
    n_paths: int,
    n_steps: int,
) -> np.ndarray:
    """
    Vectorized NumPy implementation of GBM path generation.

    Parameters
    ----------
    spot : float
        Initial spot price.
    drift : float
        Drift term (r - q - σ²/2)Δt.
    diffusion : float
        Diffusion term σ√Δt.
    z : ndarray
        Standard normal random variates.
    n_paths : int
        Number of paths.
    n_steps : int
        Number of steps.

    Returns
    -------
    ndarray
        Simulated paths of shape (n_paths, n_steps + 1).
    """
    # Initialize paths array
    paths = np.zeros((n_paths, n_steps + 1))
    paths[:, 0] = spot

    # Compute log returns
    log_returns = drift + diffusion * z

    # Cumulative sum in log space, then exponentiate
    log_paths = np.cumsum(log_returns, axis=1)
    paths[:, 1:] = spot * np.exp(log_paths)

    return paths


@jit(nopython=True, cache=True)  # type: ignore
def _simulate_gbm_numba(
    spot: float,
    drift: float,
    diffusion: float,
    z: np.ndarray,
    n_paths: int,
    n_steps: int,
) -> np.ndarray:
    """
    Numba-accelerated GBM path generation.

    This version is JIT-compiled for better performance on large
    simulations. Falls back to NumPy version if Numba is unavailable.

    Parameters
    ----------
    spot : float
        Initial spot price.
    drift : float
        Drift term.
    diffusion : float
        Diffusion term.
    z : ndarray
        Standard normal random variates.
    n_paths : int
        Number of paths.
    n_steps : int
        Number of steps.

    Returns
    -------
    ndarray
        Simulated paths of shape (n_paths, n_steps + 1).
    """
    paths = np.zeros((n_paths, n_steps + 1))
    paths[:, 0] = spot

    for i in range(n_paths):
        log_price = np.log(spot)
        for j in range(n_steps):
            log_price += drift + diffusion * z[i, j]
            paths[i, j + 1] = np.exp(log_price)

    return paths

# Made with Bob
