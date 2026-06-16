"""
StochSim: Monte Carlo Options Pricing and Strategy Simulation Platform.

A comprehensive platform for pricing options and evaluating trading strategies
using Monte Carlo simulation under multiple stochastic price processes.

DISCLAIMER: This software is for educational and research purposes only.
It does not constitute financial advice. Options trading involves substantial
risk and is not suitable for all investors.
"""

__version__ = "0.1.0"
__author__ = "StochSim Contributors"

from stochsim.core.models import (
    StochasticModel,
    GBMModel,
    HestonModel,
    MertonJumpDiffusionModel,
)
from stochsim.core.pricing import (
    MonteCarloPricer,
    LongstaffSchwartzPricer,
    AnalyticPricer,
)

__all__ = [
    "__version__",
    "__author__",
    "StochasticModel",
    "GBMModel",
    "HestonModel",
    "MertonJumpDiffusionModel",
    "MonteCarloPricer",
    "LongstaffSchwartzPricer",
    "AnalyticPricer",
]

# Made with Bob
