"""
Strategy builder library for Phase 5.

This module provides reusable constructors for common single-underlying
options strategies using the core `Strategy` and `Leg` abstractions.
"""

from stochsim.core.strategies.base import (
    InstrumentType,
    Leg,
    PositionSide,
    Strategy,
    make_call_payoff,
    make_put_payoff,
)


def covered_call(
    *,
    stock_quantity: float = 1.0,
    strike: float,
    stock_cost: float = 0.0,
    premium: float = 0.0,
    multiplier: float = 1.0,
) -> Strategy:
    """Long stock + short call."""
    return Strategy(
        name="covered_call",
        legs=[
            Leg(
                instrument_type=InstrumentType.STOCK,
                side=PositionSide.LONG,
                quantity=stock_quantity,
                premium=stock_cost,
                multiplier=multiplier,
            ),
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.SHORT,
                quantity=stock_quantity,
                strike=strike,
                premium=premium,
                multiplier=multiplier,
                payoff=make_call_payoff(strike),
            ),
        ],
    )


def cash_secured_put(
    *,
    strike: float,
    premium: float = 0.0,
    quantity: float = 1.0,
    multiplier: float = 1.0,
) -> Strategy:
    """Short put with cash collateral abstracted out of payoff."""
    return Strategy(
        name="cash_secured_put",
        legs=[
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.SHORT,
                quantity=quantity,
                strike=strike,
                premium=premium,
                multiplier=multiplier,
                payoff=make_put_payoff(strike),
            )
        ],
    )


def protective_put(
    *,
    stock_quantity: float = 1.0,
    strike: float,
    stock_cost: float = 0.0,
    premium: float = 0.0,
    multiplier: float = 1.0,
) -> Strategy:
    """Long stock + long put."""
    return Strategy(
        name="protective_put",
        legs=[
            Leg(
                instrument_type=InstrumentType.STOCK,
                side=PositionSide.LONG,
                quantity=stock_quantity,
                premium=stock_cost,
                multiplier=multiplier,
            ),
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.LONG,
                quantity=stock_quantity,
                strike=strike,
                premium=premium,
                multiplier=multiplier,
                payoff=make_put_payoff(strike),
            ),
        ],
    )


def collar(
    *,
    put_strike: float,
    call_strike: float,
    stock_quantity: float = 1.0,
    stock_cost: float = 0.0,
    put_premium: float = 0.0,
    call_premium: float = 0.0,
    multiplier: float = 1.0,
) -> Strategy:
    """Long stock + long put + short call."""
    return Strategy(
        name="collar",
        legs=[
            Leg(
                instrument_type=InstrumentType.STOCK,
                side=PositionSide.LONG,
                quantity=stock_quantity,
                premium=stock_cost,
                multiplier=multiplier,
            ),
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.LONG,
                quantity=stock_quantity,
                strike=put_strike,
                premium=put_premium,
                multiplier=multiplier,
                payoff=make_put_payoff(put_strike),
            ),
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.SHORT,
                quantity=stock_quantity,
                strike=call_strike,
                premium=call_premium,
                multiplier=multiplier,
                payoff=make_call_payoff(call_strike),
            ),
        ],
    )


def bull_call_spread(
    *,
    long_strike: float,
    short_strike: float,
    long_premium: float = 0.0,
    short_premium: float = 0.0,
    quantity: float = 1.0,
    multiplier: float = 1.0,
) -> Strategy:
    """Long lower-strike call + short higher-strike call."""
    return Strategy(
        name="bull_call_spread",
        legs=[
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.LONG,
                quantity=quantity,
                strike=long_strike,
                premium=long_premium,
                multiplier=multiplier,
                payoff=make_call_payoff(long_strike),
            ),
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.SHORT,
                quantity=quantity,
                strike=short_strike,
                premium=short_premium,
                multiplier=multiplier,
                payoff=make_call_payoff(short_strike),
            ),
        ],
    )


def bear_call_spread(
    *,
    short_strike: float,
    long_strike: float,
    short_premium: float = 0.0,
    long_premium: float = 0.0,
    quantity: float = 1.0,
    multiplier: float = 1.0,
) -> Strategy:
    """Short lower-strike call + long higher-strike call."""
    return Strategy(
        name="bear_call_spread",
        legs=[
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.SHORT,
                quantity=quantity,
                strike=short_strike,
                premium=short_premium,
                multiplier=multiplier,
                payoff=make_call_payoff(short_strike),
            ),
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.LONG,
                quantity=quantity,
                strike=long_strike,
                premium=long_premium,
                multiplier=multiplier,
                payoff=make_call_payoff(long_strike),
            ),
        ],
    )


def bull_put_spread(
    *,
    short_strike: float,
    long_strike: float,
    short_premium: float = 0.0,
    long_premium: float = 0.0,
    quantity: float = 1.0,
    multiplier: float = 1.0,
) -> Strategy:
    """Short higher-strike put + long lower-strike put."""
    return Strategy(
        name="bull_put_spread",
        legs=[
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.SHORT,
                quantity=quantity,
                strike=short_strike,
                premium=short_premium,
                multiplier=multiplier,
                payoff=make_put_payoff(short_strike),
            ),
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.LONG,
                quantity=quantity,
                strike=long_strike,
                premium=long_premium,
                multiplier=multiplier,
                payoff=make_put_payoff(long_strike),
            ),
        ],
    )


def bear_put_spread(
    *,
    long_strike: float,
    short_strike: float,
    long_premium: float = 0.0,
    short_premium: float = 0.0,
    quantity: float = 1.0,
    multiplier: float = 1.0,
) -> Strategy:
    """Long higher-strike put + short lower-strike put."""
    return Strategy(
        name="bear_put_spread",
        legs=[
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.LONG,
                quantity=quantity,
                strike=long_strike,
                premium=long_premium,
                multiplier=multiplier,
                payoff=make_put_payoff(long_strike),
            ),
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.SHORT,
                quantity=quantity,
                strike=short_strike,
                premium=short_premium,
                multiplier=multiplier,
                payoff=make_put_payoff(short_strike),
            ),
        ],
    )


def long_straddle(
    *,
    strike: float,
    call_premium: float = 0.0,
    put_premium: float = 0.0,
    quantity: float = 1.0,
    multiplier: float = 1.0,
) -> Strategy:
    """Long call + long put at same strike."""
    return Strategy(
        name="long_straddle",
        legs=[
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.LONG,
                quantity=quantity,
                strike=strike,
                premium=call_premium,
                multiplier=multiplier,
                payoff=make_call_payoff(strike),
            ),
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.LONG,
                quantity=quantity,
                strike=strike,
                premium=put_premium,
                multiplier=multiplier,
                payoff=make_put_payoff(strike),
            ),
        ],
    )


def short_straddle(
    *,
    strike: float,
    call_premium: float = 0.0,
    put_premium: float = 0.0,
    quantity: float = 1.0,
    multiplier: float = 1.0,
) -> Strategy:
    """Short call + short put at same strike."""
    return Strategy(
        name="short_straddle",
        legs=[
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.SHORT,
                quantity=quantity,
                strike=strike,
                premium=call_premium,
                multiplier=multiplier,
                payoff=make_call_payoff(strike),
            ),
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.SHORT,
                quantity=quantity,
                strike=strike,
                premium=put_premium,
                multiplier=multiplier,
                payoff=make_put_payoff(strike),
            ),
        ],
    )


def long_strangle(
    *,
    put_strike: float,
    call_strike: float,
    put_premium: float = 0.0,
    call_premium: float = 0.0,
    quantity: float = 1.0,
    multiplier: float = 1.0,
) -> Strategy:
    """Long OTM put + long OTM call."""
    return Strategy(
        name="long_strangle",
        legs=[
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.LONG,
                quantity=quantity,
                strike=put_strike,
                premium=put_premium,
                multiplier=multiplier,
                payoff=make_put_payoff(put_strike),
            ),
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.LONG,
                quantity=quantity,
                strike=call_strike,
                premium=call_premium,
                multiplier=multiplier,
                payoff=make_call_payoff(call_strike),
            ),
        ],
    )


def short_strangle(
    *,
    put_strike: float,
    call_strike: float,
    put_premium: float = 0.0,
    call_premium: float = 0.0,
    quantity: float = 1.0,
    multiplier: float = 1.0,
) -> Strategy:
    """Short OTM put + short OTM call."""
    return Strategy(
        name="short_strangle",
        legs=[
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.SHORT,
                quantity=quantity,
                strike=put_strike,
                premium=put_premium,
                multiplier=multiplier,
                payoff=make_put_payoff(put_strike),
            ),
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.SHORT,
                quantity=quantity,
                strike=call_strike,
                premium=call_premium,
                multiplier=multiplier,
                payoff=make_call_payoff(call_strike),
            ),
        ],
    )


def iron_condor(
    *,
    long_put_strike: float,
    short_put_strike: float,
    short_call_strike: float,
    long_call_strike: float,
    premiums: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    quantity: float = 1.0,
    multiplier: float = 1.0,
) -> Strategy:
    """Long put wing + short put + short call + long call wing."""
    lp, sp, sc, lc = premiums
    return Strategy(
        name="iron_condor",
        legs=[
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.LONG,
                quantity=quantity,
                strike=long_put_strike,
                premium=lp,
                multiplier=multiplier,
                payoff=make_put_payoff(long_put_strike),
            ),
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.SHORT,
                quantity=quantity,
                strike=short_put_strike,
                premium=sp,
                multiplier=multiplier,
                payoff=make_put_payoff(short_put_strike),
            ),
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.SHORT,
                quantity=quantity,
                strike=short_call_strike,
                premium=sc,
                multiplier=multiplier,
                payoff=make_call_payoff(short_call_strike),
            ),
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.LONG,
                quantity=quantity,
                strike=long_call_strike,
                premium=lc,
                multiplier=multiplier,
                payoff=make_call_payoff(long_call_strike),
            ),
        ],
    )


def iron_butterfly(
    *,
    lower_strike: float,
    middle_strike: float,
    upper_strike: float,
    premiums: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    quantity: float = 1.0,
    multiplier: float = 1.0,
) -> Strategy:
    """Long put wing + short put + short call + long call wing with shared middle strike."""
    lp, sp, sc, lc = premiums
    return Strategy(
        name="iron_butterfly",
        legs=[
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.LONG,
                quantity=quantity,
                strike=lower_strike,
                premium=lp,
                multiplier=multiplier,
                payoff=make_put_payoff(lower_strike),
            ),
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.SHORT,
                quantity=quantity,
                strike=middle_strike,
                premium=sp,
                multiplier=multiplier,
                payoff=make_put_payoff(middle_strike),
            ),
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.SHORT,
                quantity=quantity,
                strike=middle_strike,
                premium=sc,
                multiplier=multiplier,
                payoff=make_call_payoff(middle_strike),
            ),
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.LONG,
                quantity=quantity,
                strike=upper_strike,
                premium=lc,
                multiplier=multiplier,
                payoff=make_call_payoff(upper_strike),
            ),
        ],
    )


def call_ratio_spread(
    *,
    long_strike: float,
    short_strike: float,
    long_quantity: float = 1.0,
    short_quantity: float = 2.0,
    long_premium: float = 0.0,
    short_premium: float = 0.0,
    multiplier: float = 1.0,
) -> Strategy:
    """Long fewer calls, short more calls at higher strike."""
    return Strategy(
        name="call_ratio_spread",
        legs=[
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.LONG,
                quantity=long_quantity,
                strike=long_strike,
                premium=long_premium,
                multiplier=multiplier,
                payoff=make_call_payoff(long_strike),
            ),
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.SHORT,
                quantity=short_quantity,
                strike=short_strike,
                premium=short_premium,
                multiplier=multiplier,
                payoff=make_call_payoff(short_strike),
            ),
        ],
    )


def put_ratio_spread(
    *,
    long_strike: float,
    short_strike: float,
    long_quantity: float = 1.0,
    short_quantity: float = 2.0,
    long_premium: float = 0.0,
    short_premium: float = 0.0,
    multiplier: float = 1.0,
) -> Strategy:
    """Long fewer puts, short more puts at lower strike."""
    return Strategy(
        name="put_ratio_spread",
        legs=[
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.LONG,
                quantity=long_quantity,
                strike=long_strike,
                premium=long_premium,
                multiplier=multiplier,
                payoff=make_put_payoff(long_strike),
            ),
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.SHORT,
                quantity=short_quantity,
                strike=short_strike,
                premium=short_premium,
                multiplier=multiplier,
                payoff=make_put_payoff(short_strike),
            ),
        ],
    )


def long_call_calendar(
    *,
    near_strike: float,
    far_strike: float,
    near_premium: float = 0.0,
    far_premium: float = 0.0,
    quantity: float = 1.0,
    multiplier: float = 1.0,
) -> Strategy:
    """
    Simplified calendar scaffold using same-expiry payoff representation.

    Expiry differences are not yet modeled; this provides structural support only.
    """
    return Strategy(
        name="long_call_calendar",
        legs=[
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.SHORT,
                quantity=quantity,
                strike=near_strike,
                premium=near_premium,
                multiplier=multiplier,
                payoff=make_call_payoff(near_strike),
            ),
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.LONG,
                quantity=quantity,
                strike=far_strike,
                premium=far_premium,
                multiplier=multiplier,
                payoff=make_call_payoff(far_strike),
            ),
        ],
    )


def long_put_calendar(
    *,
    near_strike: float,
    far_strike: float,
    near_premium: float = 0.0,
    far_premium: float = 0.0,
    quantity: float = 1.0,
    multiplier: float = 1.0,
) -> Strategy:
    """Simplified put calendar scaffold."""
    return Strategy(
        name="long_put_calendar",
        legs=[
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.SHORT,
                quantity=quantity,
                strike=near_strike,
                premium=near_premium,
                multiplier=multiplier,
                payoff=make_put_payoff(near_strike),
            ),
            Leg(
                instrument_type=InstrumentType.OPTION,
                side=PositionSide.LONG,
                quantity=quantity,
                strike=far_strike,
                premium=far_premium,
                multiplier=multiplier,
                payoff=make_put_payoff(far_strike),
            ),
        ],
    )


# Made with Bob