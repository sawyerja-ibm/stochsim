"""
Core type definitions and data structures for StochSim.

This module defines the fundamental data structures used throughout
the simulation engine, including path bundles and result containers.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class PathBundle:
    """
    Container for simulated price paths and associated data.

    Attributes
    ----------
    paths : ndarray of shape (n_paths, n_steps + 1)
        Simulated asset price paths. First column is the initial spot price.
    time_grid : ndarray of shape (n_steps + 1,)
        Time points corresponding to each step, starting from 0.
    auxiliary : ndarray, optional
        Auxiliary process paths (e.g., variance paths for Heston).
        Shape depends on the model.
    dt : float
        Time step size.
    """

    paths: npt.NDArray[np.float64]
    time_grid: npt.NDArray[np.float64]
    dt: float
    auxiliary: Optional[npt.NDArray[np.float64]] = None

    def __post_init__(self) -> None:
        """Validate path bundle dimensions."""
        if self.paths.ndim != 2:
            raise ValueError(f"paths must be 2D, got shape {self.paths.shape}")
        if self.time_grid.ndim != 1:
            raise ValueError(f"time_grid must be 1D, got shape {self.time_grid.shape}")
        if self.paths.shape[1] != len(self.time_grid):
            raise ValueError(
                f"paths columns ({self.paths.shape[1]}) must match "
                f"time_grid length ({len(self.time_grid)})"
            )
        if self.auxiliary is not None and self.auxiliary.shape[0] != self.paths.shape[0]:
            raise ValueError(
                f"auxiliary paths ({self.auxiliary.shape[0]}) must match "
                f"number of paths ({self.paths.shape[0]})"
            )

    @property
    def n_paths(self) -> int:
        """Number of simulated paths."""
        return self.paths.shape[0]

    @property
    def n_steps(self) -> int:
        """Number of time steps (excluding initial point)."""
        return self.paths.shape[1] - 1

    @property
    def terminal_values(self) -> npt.NDArray[np.float64]:
        """Terminal (final) values of all paths."""
        return self.paths[:, -1]


@dataclass(frozen=True)
class PriceResult:
    """
    Result container for option pricing.

    Attributes
    ----------
    price : float
        Estimated option price.
    standard_error : float
        Standard error of the estimate.
    ci_lower : float
        Lower bound of 95% confidence interval.
    ci_upper : float
        Upper bound of 95% confidence interval.
    n_paths : int
        Number of paths used in simulation.
    n_steps : int
        Number of time steps per path.
    wall_time : float
        Wall-clock time in seconds.
    convergence_series : ndarray, optional
        Price estimates at intermediate path counts for convergence analysis.
    metadata : dict, optional
        Additional information (model params, variance reduction used, etc.).
    """

    price: float
    standard_error: float
    ci_lower: float
    ci_upper: float
    n_paths: int
    n_steps: int
    wall_time: float
    convergence_series: Optional[npt.NDArray[np.float64]] = None
    metadata: dict[str, object] = field(default_factory=dict)

    def __str__(self) -> str:
        """Human-readable representation."""
        return (
            f"Price: {self.price:.6f} ± {self.standard_error:.6f}\n"
            f"95% CI: [{self.ci_lower:.6f}, {self.ci_upper:.6f}]\n"
            f"Paths: {self.n_paths:,} × {self.n_steps} steps\n"
            f"Time: {self.wall_time:.3f}s"
        )


@dataclass(frozen=True)
class GreeksResult:
    """
    Container for option Greeks (sensitivities).

    Attributes
    ----------
    delta : float
        Sensitivity to underlying price (∂V/∂S).
    gamma : float
        Convexity (∂²V/∂S²).
    vega : float
        Sensitivity to volatility (∂V/∂σ).
    theta : float
        Time decay (∂V/∂t).
    rho : float
        Sensitivity to interest rate (∂V/∂r).
    vanna : float, optional
        Cross-sensitivity (∂²V/∂S∂σ).
    volga : float, optional
        Volatility convexity (∂²V/∂σ²).
    standard_errors : dict, optional
        Standard errors for each Greek.
    """

    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float
    vanna: Optional[float] = None
    volga: Optional[float] = None
    standard_errors: dict[str, float] = field(default_factory=dict)

    def __str__(self) -> str:
        """Human-readable representation."""
        lines = [
            f"Delta: {self.delta:.6f}",
            f"Gamma: {self.gamma:.6f}",
            f"Vega:  {self.vega:.6f}",
            f"Theta: {self.theta:.6f}",
            f"Rho:   {self.rho:.6f}",
        ]
        if self.vanna is not None:
            lines.append(f"Vanna: {self.vanna:.6f}")
        if self.volga is not None:
            lines.append(f"Volga: {self.volga:.6f}")
        return "\n".join(lines)

# Made with Bob
