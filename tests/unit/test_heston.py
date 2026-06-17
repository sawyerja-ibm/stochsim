"""
Unit tests for Heston stochastic volatility model.

Tests cover:
- Parameter validation
- Parameter management
- Path generation
- Determinism
- Antithetic variates
- Basic statistical sanity
"""

import numpy as np
import pytest

from stochsim.core.engine.rng import create_rng
from stochsim.core.models import HestonModel, HestonScheme
from stochsim.exceptions import ConfigError


class TestHestonValidation:
    """Test parameter validation."""

    def test_positive_kappa_required(self) -> None:
        with pytest.raises(ConfigError, match="kappa must be positive"):
            HestonModel(kappa=0.0, theta=0.04, sigma_v=0.3, rho=-0.7, v0=0.04)

    def test_positive_theta_required(self) -> None:
        with pytest.raises(ConfigError, match="theta must be positive"):
            HestonModel(kappa=2.0, theta=0.0, sigma_v=0.3, rho=-0.7, v0=0.04)

    def test_positive_sigma_v_required(self) -> None:
        with pytest.raises(ConfigError, match="sigma_v must be positive"):
            HestonModel(kappa=2.0, theta=0.04, sigma_v=0.0, rho=-0.7, v0=0.04)

    def test_positive_v0_required(self) -> None:
        with pytest.raises(ConfigError, match="v0 must be positive"):
            HestonModel(kappa=2.0, theta=0.04, sigma_v=0.3, rho=-0.7, v0=0.0)

    def test_rho_bounds_enforced(self) -> None:
        with pytest.raises(ConfigError, match=r"rho must be in \[-1, 1\]"):
            HestonModel(kappa=2.0, theta=0.04, sigma_v=0.3, rho=1.1, v0=0.04)

    def test_finite_parameters_required(self) -> None:
        with pytest.raises(ConfigError, match="kappa must be finite"):
            HestonModel(kappa=np.inf, theta=0.04, sigma_v=0.3, rho=-0.7, v0=0.04)

        with pytest.raises(ConfigError, match="theta must be finite"):
            HestonModel(kappa=2.0, theta=np.nan, sigma_v=0.3, rho=-0.7, v0=0.04)

        with pytest.raises(ConfigError, match="sigma_v must be finite"):
            HestonModel(kappa=2.0, theta=0.04, sigma_v=np.inf, rho=-0.7, v0=0.04)

        with pytest.raises(ConfigError, match="v0 must be finite"):
            HestonModel(kappa=2.0, theta=0.04, sigma_v=0.3, rho=-0.7, v0=np.nan)

        with pytest.raises(ConfigError, match="rho must be finite"):
            HestonModel(kappa=2.0, theta=0.04, sigma_v=0.3, rho=np.nan, v0=0.04)

    def test_valid_parameters_accepted(self) -> None:
        model = HestonModel(
            kappa=2.0,
            theta=0.04,
            sigma_v=0.3,
            rho=-0.7,
            v0=0.04,
        )
        assert model.kappa == 2.0
        assert model.theta == 0.04
        assert model.sigma_v == 0.3
        assert model.rho == -0.7
        assert model.v0 == 0.04
        assert model.scheme == HestonScheme.EULER


class TestHestonParameters:
    """Test parameter management."""

    def test_parameters_method(self) -> None:
        model = HestonModel(
            kappa=1.5,
            theta=0.05,
            sigma_v=0.25,
            rho=-0.4,
            v0=0.03,
        )
        assert model.parameters() == {
            "kappa": 1.5,
            "theta": 0.05,
            "sigma_v": 0.25,
            "rho": -0.4,
            "v0": 0.03,
        }

    def test_from_parameters(self) -> None:
        model = HestonModel.from_parameters(
            kappa=1.5,
            theta=0.05,
            sigma_v=0.25,
            rho=-0.4,
            v0=0.03,
            scheme="qe",
        )
        assert model.kappa == 1.5
        assert model.scheme == HestonScheme.QE

    def test_from_parameters_missing_required(self) -> None:
        with pytest.raises(ConfigError, match="Heston requires parameters"):
            HestonModel.from_parameters(kappa=1.5, theta=0.05)

    def test_to_parameters(self) -> None:
        model = HestonModel(
            kappa=2.0,
            theta=0.04,
            sigma_v=0.3,
            rho=-0.7,
            v0=0.04,
        )
        assert model.to_parameters() == model.parameters()


class TestHestonSimulation:
    """Test path simulation."""

    def _create_model(self, scheme: HestonScheme = HestonScheme.EULER) -> HestonModel:
        return HestonModel(
            kappa=2.0,
            theta=0.04,
            sigma_v=0.3,
            rho=-0.7,
            v0=0.04,
            scheme=scheme,
        )

    def test_path_shape(self) -> None:
        model = self._create_model()
        rng = create_rng(seed=42)

        bundle = model.simulate_paths(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            n_paths=1000,
            n_steps=252,
            horizon=1.0,
            rng=rng,
        )

        assert bundle.paths.shape == (1000, 253)
        assert bundle.auxiliary is not None
        assert bundle.auxiliary.shape == (1000, 253)
        assert bundle.n_paths == 1000
        assert bundle.n_steps == 252

    def test_initial_values(self) -> None:
        model = self._create_model()
        rng = create_rng(seed=42)

        bundle = model.simulate_paths(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            n_paths=100,
            n_steps=10,
            horizon=1.0,
            rng=rng,
        )

        assert np.allclose(bundle.paths[:, 0], 100.0)
        assert bundle.auxiliary is not None
        assert np.allclose(bundle.auxiliary[:, 0], model.v0)

    def test_determinism(self) -> None:
        model = self._create_model()

        rng1 = create_rng(seed=42)
        bundle1 = model.simulate_paths(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            n_paths=200,
            n_steps=100,
            horizon=1.0,
            rng=rng1,
        )

        rng2 = create_rng(seed=42)
        bundle2 = model.simulate_paths(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            n_paths=200,
            n_steps=100,
            horizon=1.0,
            rng=rng2,
        )

        assert np.allclose(bundle1.paths, bundle2.paths)
        assert bundle1.auxiliary is not None
        assert bundle2.auxiliary is not None
        assert np.allclose(bundle1.auxiliary, bundle2.auxiliary)

    def test_different_seeds_produce_different_paths(self) -> None:
        model = self._create_model()

        rng1 = create_rng(seed=42)
        bundle1 = model.simulate_paths(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            n_paths=200,
            n_steps=100,
            horizon=1.0,
            rng=rng1,
        )

        rng2 = create_rng(seed=123)
        bundle2 = model.simulate_paths(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            n_paths=200,
            n_steps=100,
            horizon=1.0,
            rng=rng2,
        )

        assert not np.allclose(bundle1.paths, bundle2.paths)

    def test_antithetic_variates(self) -> None:
        model = self._create_model()
        rng = create_rng(seed=42)

        bundle = model.simulate_paths(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            n_paths=100,
            n_steps=50,
            horizon=1.0,
            rng=rng,
            antithetic=True,
        )

        assert bundle.n_paths == 100
        assert bundle.auxiliary is not None
        assert bundle.auxiliary.shape == (100, 51)

    def test_positive_prices_and_nonnegative_variance(self) -> None:
        model = self._create_model()
        rng = create_rng(seed=42)

        bundle = model.simulate_paths(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            n_paths=5000,
            n_steps=252,
            horizon=1.0,
            rng=rng,
        )

        assert np.all(bundle.paths > 0)
        assert np.all(np.isfinite(bundle.paths))
        assert bundle.auxiliary is not None
        assert np.all(bundle.auxiliary >= 0)
        assert np.all(np.isfinite(bundle.auxiliary))

    def test_qe_scheme_runs(self) -> None:
        model = self._create_model(HestonScheme.QE)
        rng = create_rng(seed=42)

        bundle = model.simulate_paths(
            spot=100.0,
            rate=0.05,
            dividend=0.02,
            n_paths=500,
            n_steps=100,
            horizon=1.0,
            rng=rng,
        )

        assert bundle.paths.shape == (500, 101)
        assert bundle.auxiliary is not None
        assert bundle.auxiliary.shape == (500, 101)


class TestHestonStatistics:
    """Test basic statistical sanity."""

    def test_terminal_mean_is_reasonable(self) -> None:
        model = HestonModel(
            kappa=2.0,
            theta=0.04,
            sigma_v=0.3,
            rho=-0.7,
            v0=0.04,
        )
        rng = create_rng(seed=42)

        spot = 100.0
        rate = 0.05
        dividend = 0.02
        horizon = 1.0

        bundle = model.simulate_paths(
            spot=spot,
            rate=rate,
            dividend=dividend,
            n_paths=50000,
            n_steps=252,
            horizon=horizon,
            rng=rng,
        )

        expected_mean = spot * np.exp((rate - dividend) * horizon)
        actual_mean = np.mean(bundle.terminal_values)

        assert np.abs(actual_mean - expected_mean) / expected_mean < 0.03

    def test_input_validation(self) -> None:
        model = HestonModel(
            kappa=2.0,
            theta=0.04,
            sigma_v=0.3,
            rho=-0.7,
            v0=0.04,
        )
        rng = create_rng(seed=42)

        with pytest.raises(ConfigError, match="spot must be positive"):
            model.simulate_paths(
                spot=0.0,
                rate=0.05,
                dividend=0.02,
                n_paths=100,
                n_steps=10,
                horizon=1.0,
                rng=rng,
            )

        with pytest.raises(ConfigError, match="n_paths must be positive"):
            model.simulate_paths(
                spot=100.0,
                rate=0.05,
                dividend=0.02,
                n_paths=0,
                n_steps=10,
                horizon=1.0,
                rng=rng,
            )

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

        with pytest.raises(ConfigError, match="horizon must be positive"):
            model.simulate_paths(
                spot=100.0,
                rate=0.05,
                dividend=0.02,
                n_paths=100,
                n_steps=10,
                horizon=0.0,
                rng=rng,
            )


# Made with Bob