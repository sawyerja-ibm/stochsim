"""
Strategy simulation scaffolding for Phase 5.

This module provides a lightweight simulator that evaluates a strategy
over model-generated Monte Carlo paths and summarizes the resulting
terminal P&L distribution.
"""

from dataclasses import dataclass, field
from time import perf_counter
from typing import Optional

import numpy as np

from stochsim.core.models.base import StochasticModel
from stochsim.core.strategies.base import Strategy
from stochsim.core.types import PathBundle
from stochsim.exceptions import StrategyError


@dataclass(frozen=True)
class StrategySimulationResult:
    """
    Result container for strategy simulation.

    Attributes
    ----------
    strategy_name : str
        Name of the simulated strategy.
    pnl : ndarray
        Terminal P&L across simulated paths.
    expected_pnl : float
        Mean terminal P&L.
    standard_deviation : float
        Standard deviation of terminal P&L.
    probability_of_profit : float
        Fraction of paths with positive P&L.
    max_profit : float
        Maximum observed P&L.
    max_loss : float
        Minimum observed P&L.
    quantiles : dict[str, float]
        Selected quantiles of the P&L distribution.
    wall_time : float
        Simulation wall-clock time in seconds.
    metadata : dict[str, object]
        Additional simulation metadata.
    """

    strategy_name: str
    pnl: np.ndarray
    expected_pnl: float
    standard_deviation: float
    probability_of_profit: float
    max_profit: float
    max_loss: float
    quantiles: dict[str, float] = field(default_factory=dict)
    wall_time: float = 0.0
    metadata: dict[str, object] = field(default_factory=dict)


class StrategySimulator:
    """
    Monte Carlo strategy simulator.

    This initial implementation evaluates terminal payoff/P&L only.
    Roll logic, assignment modeling, and mark-to-model pathwise repricing
    are deferred to later Phase 5 iterations.
    """

    def __init__(self, model: StochasticModel, strategy: Strategy) -> None:
        self.model = model
        self.strategy = strategy

    def simulate(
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
    ) -> StrategySimulationResult:
        """Simulate strategy P&L over model-generated paths."""
        start = perf_counter()

        paths = self.model.simulate_paths(
            spot=spot,
            rate=rate,
            dividend=dividend,
            horizon=horizon,
            n_paths=n_paths,
            n_steps=n_steps,
            rng=rng,
            antithetic=antithetic,
        )

        pnl = self.strategy.evaluate(paths)
        wall_time = perf_counter() - start

        return StrategySimulationResult(
            strategy_name=self.strategy.name,
            pnl=pnl,
            expected_pnl=float(np.mean(pnl)),
            standard_deviation=float(np.std(pnl, ddof=1)) if len(pnl) > 1 else 0.0,
            probability_of_profit=float(np.mean(pnl > 0.0)),
            max_profit=float(np.max(pnl)),
            max_loss=float(np.min(pnl)),
            quantiles={
                "p01": float(np.quantile(pnl, 0.01)),
                "p05": float(np.quantile(pnl, 0.05)),
                "p50": float(np.quantile(pnl, 0.50)),
                "p95": float(np.quantile(pnl, 0.95)),
                "p99": float(np.quantile(pnl, 0.99)),
            },
            wall_time=wall_time,
            metadata={
                "model": type(self.model).__name__,
                "model_params": self.model.parameters(),
                "strategy": self.strategy.name,
                "n_legs": len(self.strategy.legs),
                "n_paths": paths.n_paths,
                "n_steps": paths.n_steps,
                "antithetic": antithetic,
            },
        )

    def simulate_from_paths(self, paths: PathBundle) -> StrategySimulationResult:
        """Evaluate strategy directly on a provided path bundle."""
        if paths.n_paths <= 0:
            raise StrategyError("paths must contain at least one scenario")

        pnl = self.strategy.evaluate(paths)

        return StrategySimulationResult(
            strategy_name=self.strategy.name,
            pnl=pnl,
            expected_pnl=float(np.mean(pnl)),
            standard_deviation=float(np.std(pnl, ddof=1)) if len(pnl) > 1 else 0.0,
            probability_of_profit=float(np.mean(pnl > 0.0)),
            max_profit=float(np.max(pnl)),
            max_loss=float(np.min(pnl)),
            quantiles={
                "p01": float(np.quantile(pnl, 0.01)),
                "p05": float(np.quantile(pnl, 0.05)),
                "p50": float(np.quantile(pnl, 0.50)),
                "p95": float(np.quantile(pnl, 0.95)),
                "p99": float(np.quantile(pnl, 0.99)),
            },
            metadata={
                "strategy": self.strategy.name,
                "n_legs": len(self.strategy.legs),
                "n_paths": paths.n_paths,
                "n_steps": paths.n_steps,
                "source": "provided_paths",
            },
        )


# Made with Bob