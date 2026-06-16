"""
Abstract base class for stochastic asset price models.

All models must implement the simulate_paths method to generate
Monte Carlo price paths under the risk-neutral measure.
"""

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from stochsim.core.types import PathBundle
from stochsim.exceptions import ConfigError, ModelError


class StochasticModel(ABC):
    """
    Base class for asset price dynamics under the risk-neutral measure.

    All concrete models must implement path simulation and parameter
    management methods. Models should be immutable after construction
    to ensure reproducibility.
    """

    @abstractmethod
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
        Simulate asset price paths under this model.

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
            If True, generate antithetic variates (double n_paths).

        Returns
        -------
        PathBundle
            Container with simulated paths and metadata.

        Raises
        ------
        ModelError
            If simulation fails or produces invalid values.
        ConfigError
            If parameters are invalid.
        """
        pass

    @abstractmethod
    def parameters(self) -> dict[str, float]:
        """
        Return model parameters as a dictionary.

        Returns
        -------
        dict[str, float]
            Model parameters with descriptive keys.
        """
        pass

    @abstractmethod
    def validate(self) -> None:
        """
        Validate model parameters.

        Raises
        ------
        ConfigError
            If any parameter is invalid or inconsistent.
        """
        pass

    @classmethod
    @abstractmethod
    def from_parameters(cls, **params: Any) -> "StochasticModel":
        """
        Construct model from parameter dictionary.

        Parameters
        ----------
        **params
            Model-specific parameters.

        Returns
        -------
        StochasticModel
            Configured model instance.

        Raises
        ------
        ConfigError
            If parameters are invalid.
        """
        pass

    def to_parameters(self) -> dict[str, float]:
        """
        Export model parameters (alias for parameters()).

        Returns
        -------
        dict[str, float]
            Model parameters.
        """
        return self.parameters()

    def _validate_simulation_inputs(
        self,
        spot: float,
        rate: float,
        dividend: float,
        n_paths: int,
        n_steps: int,
        horizon: float,
    ) -> None:
        """
        Validate common simulation input parameters.

        Parameters
        ----------
        spot : float
            Initial spot price.
        rate : float
            Risk-free rate.
        dividend : float
            Dividend yield.
        n_paths : int
            Number of paths.
        n_steps : int
            Number of steps.
        horizon : float
            Time horizon.

        Raises
        ------
        ConfigError
            If any parameter is invalid.
        """
        if spot <= 0:
            raise ConfigError(f"spot must be positive, got {spot}")
        if n_paths <= 0:
            raise ConfigError(f"n_paths must be positive, got {n_paths}")
        if n_steps <= 0:
            raise ConfigError(f"n_steps must be positive, got {n_steps}")
        if horizon <= 0:
            raise ConfigError(f"horizon must be positive, got {horizon}")
        if not np.isfinite(rate):
            raise ConfigError(f"rate must be finite, got {rate}")
        if not np.isfinite(dividend):
            raise ConfigError(f"dividend must be finite, got {dividend}")

    def _check_for_invalid_paths(self, paths: np.ndarray, model_name: str) -> None:
        """
        Check for NaN or infinite values in simulated paths.

        Parameters
        ----------
        paths : ndarray
            Simulated price paths.
        model_name : str
            Name of the model (for error messages).

        Raises
        ------
        ModelError
            If paths contain invalid values.
        """
        if not np.all(np.isfinite(paths)):
            n_invalid = np.sum(~np.isfinite(paths))
            raise ModelError(
                f"{model_name} produced {n_invalid} invalid values "
                f"(NaN or Inf). Check model parameters."
            )
        if np.any(paths <= 0):
            n_negative = np.sum(paths <= 0)
            raise ModelError(
                f"{model_name} produced {n_negative} non-positive prices. "
                f"This may indicate numerical instability."
            )

# Made with Bob
