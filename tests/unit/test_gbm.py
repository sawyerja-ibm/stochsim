"""
Unit tests for Geometric Brownian Motion model.

Tests cover:
- Parameter validation
- Path generation
- Determinism (same seed → same paths)
- Antithetic variates
- Statistical properties
"""

import numpy as np
import pytest

from stochsim.core.engine.rng import create_rng
from stochsim.core.models import GBMModel
from stochsim.exceptions import ConfigError


class TestGBMValidation:
    """Test parameter validation."""

    def test_positive_volatility_required(self) -> None:
        """Volatility must be positive."""
        with pytest.raises(ConfigError, match="volatility must be positive"):
            GBMModel(volatility=0.0)

        with pytest.raises(ConfigError, match="volatility must be positive"):
            GBMModel(volatility=-0.1)

    def test_finite_volatility_required(self) -> None:
        """Volatility must be finite."""
        with pytest.raises(ConfigError, match="volatility must be finite"):
            GBMModel(volatility=np.inf)

        with pytest.raises(ConfigError, match="volatility must be finite"):
            GBMModel(volatility=np.nan)

    def test_valid_volatility_accepted(self) -> None:
        """Valid volatility should be accepted."""
        model = GBMModel(volatility=0.2)
        assert model.volatility == 0.2


class TestGBMParameters:
    """Test parameter management."""

    def test_parameters_method(self) -> None:
        """Test parameters() returns correct dict."""
        model = GBMModel(volatility=0.25)
        params = model.parameters()
        assert params == {"volatility": 0.25}

    def test_from_parameters(self) -> None:
        """Test construction from parameters dict."""
        model = GBMModel.from_parameters(volatility=0.3)
        assert model.volatility == 0.3

    def test_from_parameters_missing_volatility(self) -> None:
        """Test error when volatility is missing."""
        with pytest.raises(ConfigError, match="requires 'volatility'"):
            GBMModel.from_parameters()

    def test_to_parameters(self) -> None:
        """Test to_parameters() alias."""
        model = GBMModel(volatility=0.2)
        assert model.to_parameters() == model.parameters()


class TestGBMSimulation:
    """Test path simulation."""

    def test_path_shape(self) -> None:
        """Test that paths have correct shape."""
        model = GBMModel(volatility=0.2)
        rng = create_rng(seed=42)

        paths = model.simulate_paths(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            n_paths=1000,
            n_steps=252,
            horizon=1.0,
            rng=rng,
        )

        assert paths.paths.shape == (1000, 253)  # n_steps + 1
        assert paths.n_paths == 1000
        assert paths.n_steps == 252

    def test_initial_value(self) -> None:
        """Test that all paths start at spot price."""
        model = GBMModel(volatility=0.2)
        rng = create_rng(seed=42)

        paths = model.simulate_paths(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            n_paths=100,
            n_steps=10,
            horizon=1.0,
            rng=rng,
        )

        assert np.allclose(paths.paths[:, 0], 100.0)

    def test_determinism(self) -> None:
        """Test that same seed produces identical paths."""
        model = GBMModel(volatility=0.2)

        rng1 = create_rng(seed=42)
        paths1 = model.simulate_paths(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            n_paths=100,
            n_steps=252,
            horizon=1.0,
            rng=rng1,
        )

        rng2 = create_rng(seed=42)
        paths2 = model.simulate_paths(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            n_paths=100,
            n_steps=252,
            horizon=1.0,
            rng=rng2,
        )

        assert np.allclose(paths1.paths, paths2.paths)

    def test_different_seeds_produce_different_paths(self) -> None:
        """Test that different seeds produce different paths."""
        model = GBMModel(volatility=0.2)

        rng1 = create_rng(seed=42)
        paths1 = model.simulate_paths(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            n_paths=100,
            n_steps=252,
            horizon=1.0,
            rng=rng1,
        )

        rng2 = create_rng(seed=123)
        paths2 = model.simulate_paths(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            n_paths=100,
            n_steps=252,
            horizon=1.0,
            rng=rng2,
        )

        assert not np.allclose(paths1.paths, paths2.paths)

    def test_antithetic_variates(self) -> None:
        """Test antithetic variates generation."""
        model = GBMModel(volatility=0.2)
        rng = create_rng(seed=42)

        paths = model.simulate_paths(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            n_paths=100,
            n_steps=252,
            horizon=1.0,
            rng=rng,
            antithetic=True,
        )

        # Should produce 100 paths (50 pairs)
        assert paths.n_paths == 100

    def test_positive_prices(self) -> None:
        """Test that all simulated prices are positive."""
        model = GBMModel(volatility=0.2)
        rng = create_rng(seed=42)

        paths = model.simulate_paths(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            n_paths=1000,
            n_steps=252,
            horizon=1.0,
            rng=rng,
        )

        assert np.all(paths.paths > 0)

    def test_no_nan_or_inf(self) -> None:
        """Test that paths contain no NaN or Inf values."""
        model = GBMModel(volatility=0.2)
        rng = create_rng(seed=42)

        paths = model.simulate_paths(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            n_paths=1000,
            n_steps=252,
            horizon=1.0,
            rng=rng,
        )

        assert np.all(np.isfinite(paths.paths))


class TestGBMStatistics:
    """Test statistical properties of GBM paths."""

    def test_expected_terminal_value(self) -> None:
        """
        Test that terminal values have approximately correct mean.

        Under GBM, E[S_T] = S_0 * exp((r - q) * T)
        """
        model = GBMModel(volatility=0.2)
        rng = create_rng(seed=42)

        spot = 100.0
        rate = 0.05
        dividend = 0.02
        horizon = 1.0

        paths = model.simulate_paths(
            spot=spot,
            rate=rate,
            dividend=dividend,
            n_paths=100000,
            n_steps=252,
            horizon=horizon,
            rng=rng,
        )

        expected_mean = spot * np.exp((rate - dividend) * horizon)
        actual_mean = np.mean(paths.terminal_values)

        # Should be within 1% with 100k paths
        assert np.abs(actual_mean - expected_mean) / expected_mean < 0.01

    def test_log_returns_variance(self) -> None:
        """
        Test that log returns have approximately correct variance.

        Var[log(S_T / S_0)] = σ² * T
        """
        model = GBMModel(volatility=0.2)
        rng = create_rng(seed=42)

        spot = 100.0
        horizon = 1.0

        paths = model.simulate_paths(
            spot=spot,
            rate=0.05,
            dividend=0.02,
            n_paths=100000,
            n_steps=252,
            horizon=horizon,
            rng=rng,
        )

        log_returns = np.log(paths.terminal_values / spot)
        expected_var = model.volatility**2 * horizon
        actual_var = np.var(log_returns)

        # Should be within 2% with 100k paths
        assert np.abs(actual_var - expected_var) / expected_var < 0.02


class TestGBMInputValidation:
    """Test validation of simulation inputs."""

    def test_negative_spot_rejected(self) -> None:
        """Negative spot price should be rejected."""
        model = GBMModel(volatility=0.2)
        rng = create_rng(seed=42)

        with pytest.raises(ConfigError, match="spot must be positive"):
            model.simulate_paths(
                spot=-100.0,
                rate=0.05,
                dividend=0.02,
                n_paths=100,
                n_steps=252,
                horizon=1.0,
                rng=rng,
            )

    def test_zero_paths_rejected(self) -> None:
        """Zero paths should be rejected."""
        model = GBMModel(volatility=0.2)
        rng = create_rng(seed=42)

        with pytest.raises(ConfigError, match="n_paths must be positive"):
            model.simulate_paths(
                spot=100.0,
                rate=0.05,
                dividend=0.02,
                n_paths=0,
                n_steps=252,
                horizon=1.0,
                rng=rng,
            )

    def test_zero_steps_rejected(self) -> None:
        """Zero steps should be rejected."""
        model = GBMModel(volatility=0.2)
        rng = create_rng(seed=42)

        with pytest.raises(ConfigError, match="n_steps must be positive"):
            model.simulate_paths(
                spot=100.0,
                rate=0.05,
                dividend=0.02,
                n_paths=100,
                n_steps=0,
                horizon=1.0,
                rng=rng,
            )

    def test_zero_horizon_rejected(self) -> None:
        """Zero horizon should be rejected."""
        model = GBMModel(volatility=0.2)
        rng = create_rng(seed=42)

        with pytest.raises(ConfigError, match="horizon must be positive"):
            model.simulate_paths(
                spot=100.0,
                rate=0.05,
                dividend=0.02,
                n_paths=100,
                n_steps=252,
                horizon=0.0,
                rng=rng,
            )

# Made with Bob
