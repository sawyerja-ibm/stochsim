"""
Custom exception hierarchy for StochSim.

All exceptions inherit from StochSimError to allow catching all
application-specific errors.
"""


class StochSimError(Exception):
    """Base exception for all StochSim errors."""

    pass


class ConfigError(StochSimError):
    """Raised when configuration is invalid or inconsistent."""

    pass


class CalibrationError(StochSimError):
    """Raised when model calibration fails or does not converge."""

    def __init__(self, message: str, last_params: dict[str, float] | None = None) -> None:
        super().__init__(message)
        self.last_params = last_params


class PricingError(StochSimError):
    """Raised when option pricing fails."""

    pass


class DataError(StochSimError):
    """Raised when data retrieval or validation fails."""

    pass


class ModelError(StochSimError):
    """Raised when a stochastic model encounters an error."""

    pass


class StrategyError(StochSimError):
    """Raised when strategy construction or validation fails."""

    pass


class BacktestError(StochSimError):
    """Raised when backtesting encounters an error."""

    pass


class RiskError(StochSimError):
    """Raised when risk calculation fails."""

    pass

# Made with Bob
