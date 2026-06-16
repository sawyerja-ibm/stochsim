"""
Option payoff definitions.

This module defines payoff functions for various option types.
Each payoff implements a common protocol for evaluation on simulated paths.
"""

from abc import ABC, abstractmethod
from enum import Enum
from typing import Protocol

import numpy as np
import numpy.typing as npt

from stochsim.core.types import PathBundle
from stochsim.exceptions import ConfigError


class OptionType(Enum):
    """Option type enumeration."""

    CALL = "call"
    PUT = "put"


class Payoff(Protocol):
    """
    Protocol for option payoffs.

    All payoff classes must implement the evaluate method which
    computes the payoff for each simulated path.
    """

    def evaluate(self, paths: PathBundle) -> npt.NDArray[np.float64]:
        """
        Evaluate payoff on simulated paths.

        Parameters
        ----------
        paths : PathBundle
            Simulated price paths.

        Returns
        -------
        ndarray
            Payoff value for each path (undiscounted).
        """
        ...


class EuropeanPayoff(ABC):
    """
    Base class for European-style payoffs (exercise only at maturity).

    Parameters
    ----------
    strike : float
        Strike price. Must be positive.
    option_type : OptionType
        Call or put.
    """

    def __init__(self, strike: float, option_type: OptionType) -> None:
        """
        Initialize European payoff.

        Parameters
        ----------
        strike : float
            Strike price.
        option_type : OptionType
            Call or put.

        Raises
        ------
        ConfigError
            If strike is not positive.
        """
        if strike <= 0:
            raise ConfigError(f"strike must be positive, got {strike}")
        self.strike = strike
        self.option_type = option_type

    @abstractmethod
    def evaluate(self, paths: PathBundle) -> npt.NDArray[np.float64]:
        """Evaluate payoff on paths."""
        pass


class EuropeanCall(EuropeanPayoff):
    """
    European call option payoff: max(S_T - K, 0).

    Parameters
    ----------
    strike : float
        Strike price.

    Examples
    --------
    >>> payoff = EuropeanCall(strike=100.0)
    >>> # Evaluate on terminal prices
    >>> terminal_prices = np.array([95, 100, 105, 110])
    >>> payoff_values = np.maximum(terminal_prices - 100, 0)
    >>> payoff_values
    array([0, 0, 5, 10])
    """

    def __init__(self, strike: float) -> None:
        """Initialize European call."""
        super().__init__(strike, OptionType.CALL)

    def evaluate(self, paths: PathBundle) -> npt.NDArray[np.float64]:
        """
        Evaluate call payoff: max(S_T - K, 0).

        Parameters
        ----------
        paths : PathBundle
            Simulated paths.

        Returns
        -------
        ndarray
            Call payoff for each path.
        """
        return np.maximum(paths.terminal_values - self.strike, 0.0)


class EuropeanPut(EuropeanPayoff):
    """
    European put option payoff: max(K - S_T, 0).

    Parameters
    ----------
    strike : float
        Strike price.

    Examples
    --------
    >>> payoff = EuropeanPut(strike=100.0)
    >>> terminal_prices = np.array([95, 100, 105, 110])
    >>> payoff_values = np.maximum(100 - terminal_prices, 0)
    >>> payoff_values
    array([5, 0, 0, 0])
    """

    def __init__(self, strike: float) -> None:
        """Initialize European put."""
        super().__init__(strike, OptionType.PUT)

    def evaluate(self, paths: PathBundle) -> npt.NDArray[np.float64]:
        """
        Evaluate put payoff: max(K - S_T, 0).

        Parameters
        ----------
        paths : PathBundle
            Simulated paths.

        Returns
        -------
        ndarray
            Put payoff for each path.
        """
        return np.maximum(self.strike - paths.terminal_values, 0.0)


class AsianPayoff(ABC):
    """
    Base class for Asian option payoffs (path-dependent on average).

    Parameters
    ----------
    strike : float
        Strike price. Must be positive.
    option_type : OptionType
        Call or put.
    averaging : str
        'arithmetic' or 'geometric'.
    strike_type : str
        'fixed' (strike is given) or 'floating' (strike is average).
    """

    def __init__(
        self,
        strike: float,
        option_type: OptionType,
        averaging: str = "arithmetic",
        strike_type: str = "fixed",
    ) -> None:
        """
        Initialize Asian payoff.

        Parameters
        ----------
        strike : float
            Strike price (for fixed strike) or ignored (for floating).
        option_type : OptionType
            Call or put.
        averaging : str
            'arithmetic' or 'geometric'.
        strike_type : str
            'fixed' or 'floating'.

        Raises
        ------
        ConfigError
            If parameters are invalid.
        """
        if strike <= 0:
            raise ConfigError(f"strike must be positive, got {strike}")
        if averaging not in ("arithmetic", "geometric"):
            raise ConfigError(f"averaging must be 'arithmetic' or 'geometric', got {averaging}")
        if strike_type not in ("fixed", "floating"):
            raise ConfigError(f"strike_type must be 'fixed' or 'floating', got {strike_type}")

        self.strike = strike
        self.option_type = option_type
        self.averaging = averaging
        self.strike_type = strike_type

    def _compute_average(self, paths: PathBundle) -> npt.NDArray[np.float64]:
        """
        Compute average price along each path.

        Parameters
        ----------
        paths : PathBundle
            Simulated paths.

        Returns
        -------
        ndarray
            Average price for each path.
        """
        if self.averaging == "arithmetic":
            return np.mean(paths.paths, axis=1)
        else:  # geometric
            # Geometric mean: exp(mean(log(S)))
            return np.exp(np.mean(np.log(paths.paths), axis=1))

    @abstractmethod
    def evaluate(self, paths: PathBundle) -> npt.NDArray[np.float64]:
        """Evaluate payoff on paths."""
        pass


class AsianCall(AsianPayoff):
    """
    Asian call option.

    Fixed strike: max(A - K, 0) where A is the average
    Floating strike: max(S_T - A, 0)

    Parameters
    ----------
    strike : float
        Strike price (for fixed strike).
    averaging : str, default 'arithmetic'
        'arithmetic' or 'geometric'.
    strike_type : str, default 'fixed'
        'fixed' or 'floating'.
    """

    def __init__(
        self, strike: float, averaging: str = "arithmetic", strike_type: str = "fixed"
    ) -> None:
        """Initialize Asian call."""
        super().__init__(strike, OptionType.CALL, averaging, strike_type)

    def evaluate(self, paths: PathBundle) -> npt.NDArray[np.float64]:
        """
        Evaluate Asian call payoff.

        Parameters
        ----------
        paths : PathBundle
            Simulated paths.

        Returns
        -------
        ndarray
            Payoff for each path.
        """
        average = self._compute_average(paths)

        if self.strike_type == "fixed":
            return np.maximum(average - self.strike, 0.0)
        else:  # floating
            return np.maximum(paths.terminal_values - average, 0.0)


class AsianPut(AsianPayoff):
    """
    Asian put option.

    Fixed strike: max(K - A, 0) where A is the average
    Floating strike: max(A - S_T, 0)

    Parameters
    ----------
    strike : float
        Strike price (for fixed strike).
    averaging : str, default 'arithmetic'
        'arithmetic' or 'geometric'.
    strike_type : str, default 'fixed'
        'fixed' or 'floating'.
    """

    def __init__(
        self, strike: float, averaging: str = "arithmetic", strike_type: str = "fixed"
    ) -> None:
        """Initialize Asian put."""
        super().__init__(strike, OptionType.PUT, averaging, strike_type)

    def evaluate(self, paths: PathBundle) -> npt.NDArray[np.float64]:
        """
        Evaluate Asian put payoff.

        Parameters
        ----------
        paths : PathBundle
            Simulated paths.

        Returns
        -------
        ndarray
            Payoff for each path.
        """
        average = self._compute_average(paths)

        if self.strike_type == "fixed":
            return np.maximum(self.strike - average, 0.0)
        else:  # floating
            return np.maximum(average - paths.terminal_values, 0.0)


class DigitalPayoff(ABC):
    """
    Base class for digital (binary) options.

    Parameters
    ----------
    strike : float
        Strike price.
    option_type : OptionType
        Call or put.
    payout : float
        Fixed payout amount if option finishes in-the-money.
    """

    def __init__(self, strike: float, option_type: OptionType, payout: float = 1.0) -> None:
        """
        Initialize digital payoff.

        Parameters
        ----------
        strike : float
            Strike price.
        option_type : OptionType
            Call or put.
        payout : float, default 1.0
            Fixed payout amount.

        Raises
        ------
        ConfigError
            If parameters are invalid.
        """
        if strike <= 0:
            raise ConfigError(f"strike must be positive, got {strike}")
        if payout <= 0:
            raise ConfigError(f"payout must be positive, got {payout}")

        self.strike = strike
        self.option_type = option_type
        self.payout = payout

    @abstractmethod
    def evaluate(self, paths: PathBundle) -> npt.NDArray[np.float64]:
        """Evaluate payoff on paths."""
        pass


class DigitalCall(DigitalPayoff):
    """
    Digital call option (cash-or-nothing).

    Pays fixed amount if S_T > K, otherwise pays 0.

    Parameters
    ----------
    strike : float
        Strike price.
    payout : float, default 1.0
        Fixed payout amount.
    """

    def __init__(self, strike: float, payout: float = 1.0) -> None:
        """Initialize digital call."""
        super().__init__(strike, OptionType.CALL, payout)

    def evaluate(self, paths: PathBundle) -> npt.NDArray[np.float64]:
        """
        Evaluate digital call payoff.

        Parameters
        ----------
        paths : PathBundle
            Simulated paths.

        Returns
        -------
        ndarray
            Payout if S_T > K, else 0.
        """
        return np.where(paths.terminal_values > self.strike, self.payout, 0.0)


class DigitalPut(DigitalPayoff):
    """
    Digital put option (cash-or-nothing).

    Pays fixed amount if S_T < K, otherwise pays 0.

    Parameters
    ----------
    strike : float
        Strike price.
    payout : float, default 1.0
        Fixed payout amount.
    """

    def __init__(self, strike: float, payout: float = 1.0) -> None:
        """Initialize digital put."""
        super().__init__(strike, OptionType.PUT, payout)

    def evaluate(self, paths: PathBundle) -> npt.NDArray[np.float64]:
        """
        Evaluate digital put payoff.

        Parameters
        ----------
        paths : PathBundle
            Simulated paths.

        Returns
        -------
        ndarray
            Payout if S_T < K, else 0.
        """
        return np.where(paths.terminal_values < self.strike, self.payout, 0.0)

# Made with Bob
