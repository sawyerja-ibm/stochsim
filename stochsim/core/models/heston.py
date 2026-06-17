"""
Heston stochastic volatility model.

Implements the Heston (1993) model with stochastic variance:

    dS_t = (r - q) S_t dt + √v_t S_t dW_t^S
    dv_t = κ(θ - v_t) dt + σ_v √v_t dW_t^v

where:
    S_t = asset price at time t
    v_t = instantaneous variance at time t
    r = risk-free rate
    q = dividend yield
    κ = mean reversion speed
    θ = long-term variance
    σ_v = volatility of variance
    ρ = correlation between W^S and W^v

Two discretization schemes are implemented:
1. Full truncation Euler (default)
2. QE (Quadratic Exponential) scheme of Andersen (2008)

The QE scheme currently aliases to the Euler implementation as a stable
placeholder until the full Andersen moment-matching scheme is added.
"""

from enum import Enum
from typing import Any

import numpy as np

try:
    from numba import jit

    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False

    def jit(*args: Any, **kwargs: Any) -> Any:  # type: ignore
        def decorator(func: Any) -> Any:
            return func

        return decorator if not args else decorator(args[0])


from stochsim.core.models.base import StochasticModel
from stochsim.core.types import PathBundle
from stochsim.exceptions import ConfigError


class HestonScheme(Enum):
    """Discretization schemes for Heston model."""

    EULER = "euler"
    QE = "qe"


class HestonModel(StochasticModel):
    """
    Heston stochastic volatility model.

    Parameters
    ----------
    kappa : float
        Mean reversion speed (κ). Must be positive.
    theta : float
        Long-term variance (θ). Must be positive.
    sigma_v : float
        Volatility of variance (σ_v). Must be positive.
    rho : float
        Correlation between asset and variance Brownian motions.
        Must be in [-1, 1].
    v0 : float
        Initial variance. Must be positive.
    scheme : HestonScheme, default EULER
        Discretization scheme to use.
    """

    def __init__(
        self,
        kappa: float,
        theta: float,
        sigma_v: float,
        rho: float,
        v0: float,
        scheme: HestonScheme = HestonScheme.EULER,
    ) -> None:
        self.kappa = kappa
        self.theta = theta
        self.sigma_v = sigma_v
        self.rho = rho
        self.v0 = v0
        self.scheme = scheme
        self.validate()

    def validate(self) -> None:
        """Validate model parameters."""
        if self.kappa <= 0:
            raise ConfigError(f"kappa must be positive, got {self.kappa}")
        if not np.isfinite(self.kappa):
            raise ConfigError(f"kappa must be finite, got {self.kappa}")

        if self.theta <= 0:
            raise ConfigError(f"theta must be positive, got {self.theta}")
        if not np.isfinite(self.theta):
            raise ConfigError(f"theta must be finite, got {self.theta}")

        if self.sigma_v <= 0:
            raise ConfigError(f"sigma_v must be positive, got {self.sigma_v}")
        if not np.isfinite(self.sigma_v):
            raise ConfigError(f"sigma_v must be finite, got {self.sigma_v}")

        if self.v0 <= 0:
            raise ConfigError(f"v0 must be positive, got {self.v0}")
        if not np.isfinite(self.v0):
            raise ConfigError(f"v0 must be finite, got {self.v0}")

        if not np.isfinite(self.rho):
            raise ConfigError(f"rho must be finite, got {self.rho}")
        if self.rho < -1.0 or self.rho > 1.0:
            raise ConfigError(f"rho must be in [-1, 1], got {self.rho}")

        if not isinstance(self.scheme, HestonScheme):
            raise ConfigError(f"scheme must be a HestonScheme, got {self.scheme!r}")

    def parameters(self) -> dict[str, float]:
        """Return model parameters."""
        return {
            "kappa": self.kappa,
            "theta": self.theta,
            "sigma_v": self.sigma_v,
            "rho": self.rho,
            "v0": self.v0,
        }

    @classmethod
    def from_parameters(cls, **params: Any) -> "HestonModel":
        """Construct Heston model from parameters."""
        required = {"kappa", "theta", "sigma_v", "rho", "v0"}
        missing = required - set(params)
        if missing:
            missing_str = ", ".join(sorted(missing))
            raise ConfigError(f"Heston requires parameters: {missing_str}")

        scheme = params.get("scheme", HestonScheme.EULER)
        if isinstance(scheme, str):
            try:
                scheme = HestonScheme(scheme)
            except ValueError as exc:
                raise ConfigError(f"invalid Heston scheme: {scheme}") from exc

        return cls(
            kappa=params["kappa"],
            theta=params["theta"],
            sigma_v=params["sigma_v"],
            rho=params["rho"],
            v0=params["v0"],
            scheme=scheme,
        )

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
        Simulate Heston price and variance paths.

        Returns
        -------
        PathBundle
            Price paths in `paths` and variance paths in `auxiliary`.
        """
        self._validate_simulation_inputs(spot, rate, dividend, n_paths, n_steps, horizon)

        dt = horizon / n_steps
        time_grid = np.linspace(0.0, horizon, n_steps + 1)

        if antithetic:
            half_paths = n_paths // 2
            z1_half = rng.standard_normal((half_paths, n_steps))
            z2_half = rng.standard_normal((half_paths, n_steps))
            z1 = np.vstack([z1_half, -z1_half])
            z2 = np.vstack([z2_half, -z2_half])
            actual_n_paths = 2 * half_paths
        else:
            z1 = rng.standard_normal((n_paths, n_steps))
            z2 = rng.standard_normal((n_paths, n_steps))
            actual_n_paths = n_paths

        if self.scheme == HestonScheme.QE:
            paths, variances = _simulate_heston_euler_numpy(
                spot=spot,
                rate=rate,
                dividend=dividend,
                kappa=self.kappa,
                theta=self.theta,
                sigma_v=self.sigma_v,
                rho=self.rho,
                v0=self.v0,
                dt=dt,
                z1=z1,
                z2=z2,
                n_paths=actual_n_paths,
                n_steps=n_steps,
            )
        elif NUMBA_AVAILABLE:
            paths, variances = _simulate_heston_euler_numba(
                spot=spot,
                rate=rate,
                dividend=dividend,
                kappa=self.kappa,
                theta=self.theta,
                sigma_v=self.sigma_v,
                rho=self.rho,
                v0=self.v0,
                dt=dt,
                z1=z1,
                z2=z2,
                n_paths=actual_n_paths,
                n_steps=n_steps,
            )
        else:
            paths, variances = _simulate_heston_euler_numpy(
                spot=spot,
                rate=rate,
                dividend=dividend,
                kappa=self.kappa,
                theta=self.theta,
                sigma_v=self.sigma_v,
                rho=self.rho,
                v0=self.v0,
                dt=dt,
                z1=z1,
                z2=z2,
                n_paths=actual_n_paths,
                n_steps=n_steps,
            )

        self._check_for_invalid_paths(paths, "Heston")

        if not np.all(np.isfinite(variances)):
            raise ValueError("Heston produced invalid variance values")
        if np.any(variances < 0):
            raise ValueError("Heston produced negative variance values")

        return PathBundle(
            paths=paths,
            time_grid=time_grid,
            dt=dt,
            auxiliary=variances,
        )


def _simulate_heston_euler_numpy(
    *,
    spot: float,
    rate: float,
    dividend: float,
    kappa: float,
    theta: float,
    sigma_v: float,
    rho: float,
    v0: float,
    dt: float,
    z1: np.ndarray,
    z2: np.ndarray,
    n_paths: int,
    n_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized full-truncation Euler simulation for Heston."""
    paths = np.zeros((n_paths, n_steps + 1))
    variances = np.zeros((n_paths, n_steps + 1))

    paths[:, 0] = spot
    variances[:, 0] = v0

    sqrt_dt = np.sqrt(dt)
    rho_complement = np.sqrt(max(0.0, 1.0 - rho**2))

    for step in range(n_steps):
        v_t = np.maximum(variances[:, step], 0.0)
        w_v = z1[:, step]
        w_s = rho * z1[:, step] + rho_complement * z2[:, step]

        variances[:, step + 1] = np.maximum(
            variances[:, step]
            + kappa * (theta - v_t) * dt
            + sigma_v * np.sqrt(v_t) * sqrt_dt * w_v,
            0.0,
        )

        paths[:, step + 1] = paths[:, step] * np.exp(
            (rate - dividend - 0.5 * v_t) * dt + np.sqrt(v_t) * sqrt_dt * w_s
        )

    return paths, variances


@jit(nopython=True, cache=True)  # type: ignore
def _simulate_heston_euler_numba(
    *,
    spot: float,
    rate: float,
    dividend: float,
    kappa: float,
    theta: float,
    sigma_v: float,
    rho: float,
    v0: float,
    dt: float,
    z1: np.ndarray,
    z2: np.ndarray,
    n_paths: int,
    n_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Numba-accelerated full-truncation Euler simulation for Heston."""
    paths = np.zeros((n_paths, n_steps + 1))
    variances = np.zeros((n_paths, n_steps + 1))

    sqrt_dt = np.sqrt(dt)
    rho_complement = np.sqrt(max(0.0, 1.0 - rho * rho))

    for i in range(n_paths):
        paths[i, 0] = spot
        variances[i, 0] = v0

        for j in range(n_steps):
            v_t = variances[i, j]
            if v_t < 0.0:
                v_t = 0.0

            w_v = z1[i, j]
            w_s = rho * z1[i, j] + rho_complement * z2[i, j]

            next_v = (
                variances[i, j]
                + kappa * (theta - v_t) * dt
                + sigma_v * np.sqrt(v_t) * sqrt_dt * w_v
            )
            if next_v < 0.0:
                next_v = 0.0
            variances[i, j + 1] = next_v

            paths[i, j + 1] = paths[i, j] * np.exp(
                (rate - dividend - 0.5 * v_t) * dt + np.sqrt(v_t) * sqrt_dt * w_s
            )

    return paths, variances


# Made with Bob
