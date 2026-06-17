"""Strategy library for Phase 5."""

from stochsim.core.strategies.base import (
    InstrumentType,
    Leg,
    PositionSide,
    Strategy,
    StrategyResult,
    make_call_payoff,
    make_put_payoff,
)
from stochsim.core.strategies.builders import (
    bear_call_spread,
    bear_put_spread,
    bull_call_spread,
    bull_put_spread,
    call_ratio_spread,
    cash_secured_put,
    collar,
    covered_call,
    iron_butterfly,
    iron_condor,
    long_call_calendar,
    long_put_calendar,
    long_straddle,
    long_strangle,
    protective_put,
    put_ratio_spread,
    short_straddle,
    short_strangle,
)
from stochsim.core.strategies.simulator import StrategySimulationResult, StrategySimulator

__all__ = [
    "InstrumentType",
    "Leg",
    "PositionSide",
    "Strategy",
    "StrategyResult",
    "StrategySimulationResult",
    "StrategySimulator",
    "make_call_payoff",
    "make_put_payoff",
    "covered_call",
    "cash_secured_put",
    "protective_put",
    "collar",
    "bull_call_spread",
    "bear_call_spread",
    "bull_put_spread",
    "bear_put_spread",
    "long_straddle",
    "short_straddle",
    "long_strangle",
    "short_strangle",
    "iron_condor",
    "iron_butterfly",
    "call_ratio_spread",
    "put_ratio_spread",
    "long_call_calendar",
    "long_put_calendar",
]

# Made with Bob