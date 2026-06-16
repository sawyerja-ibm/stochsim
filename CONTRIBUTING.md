# Contributing to StochSim

Thank you for your interest in contributing to StochSim! This document provides guidelines and instructions for contributing.

## Code of Conduct

- Be respectful and inclusive
- Focus on constructive feedback
- Help maintain a welcoming environment

## Development Setup

1. **Fork and clone the repository**
```bash
git clone https://github.com/YOUR-USERNAME/stochsim.git
cd stochsim
```

2. **Create a virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -e ".[dev]"
```

4. **Set up pre-commit hooks**
```bash
pre-commit install
```

5. **Start development services**
```bash
docker-compose up -d postgres redis
```

## Development Workflow

### 1. Create a Feature Branch
```bash
git checkout -b feature/your-feature-name
# or
git checkout -b fix/your-bug-fix
```

### 2. Make Your Changes

Follow these guidelines:

#### Code Style
- **Python**: Follow PEP 8, enforced by `black` and `ruff`
- **TypeScript**: Follow the project's ESLint configuration
- **Line length**: 100 characters maximum
- **Type hints**: Required for all Python functions (mypy --strict must pass)
- **Docstrings**: NumPy-style for all public APIs

#### Documentation
- Add docstrings to all public classes and methods
- Include mathematical formulas where relevant (SDE, discretization schemes)
- Update README.md if adding new features
- Add examples for new functionality

#### Testing
- Write unit tests for all new code
- Ensure existing tests pass
- Add property-based tests for invariants (using hypothesis)
- Benchmark performance-critical code
- Target: ≥80% coverage on core modules

### 3. Run Quality Checks

Before committing:

```bash
# Format code
black stochsim/ tests/
ruff check --fix stochsim/ tests/

# Type checking
mypy stochsim/

# Run tests
pytest

# Run with coverage
pytest --cov=stochsim --cov-report=html

# Frontend checks (if applicable)
cd frontend
npm run lint
npm run type-check
npm test
```

### 4. Commit Your Changes

Write clear, descriptive commit messages:

```bash
git add .
git commit -m "feat: add Heston model implementation

- Implement full truncation Euler scheme
- Add QE (Quadratic Exponential) scheme option
- Include correlation handling via Cholesky
- Add comprehensive unit tests against analytic benchmarks
"
```

Commit message format:
- `feat:` New feature
- `fix:` Bug fix
- `docs:` Documentation changes
- `test:` Test additions or modifications
- `refactor:` Code refactoring
- `perf:` Performance improvements
- `chore:` Maintenance tasks

### 5. Push and Create Pull Request

```bash
git push origin feature/your-feature-name
```

Then create a Pull Request on GitHub with:
- Clear description of changes
- Reference to related issues
- Screenshots/examples if applicable
- Confirmation that tests pass

## Testing Guidelines

### Unit Tests
```python
def test_gbm_european_call_matches_bsm():
    """Test GBM Monte Carlo price matches Black-Scholes-Merton."""
    model = GBMModel(volatility=0.2)
    payoff = EuropeanCall(strike=100.0)
    
    mc_result = price_monte_carlo(model, payoff, spot=100.0, ...)
    bsm_price = black_scholes_call(spot=100.0, ...)
    
    # Within 3 standard errors
    assert abs(mc_result.price - bsm_price) < 3 * mc_result.standard_error
```

### Property-Based Tests
```python
from hypothesis import given, strategies as st

@given(
    spot=st.floats(min_value=1.0, max_value=1000.0),
    strike=st.floats(min_value=1.0, max_value=1000.0),
)
def test_american_geq_european(spot, strike):
    """American option value >= European option value."""
    # Test implementation
```

### Integration Tests
Test full workflows end-to-end through the API.

### Benchmarks
```python
def test_gbm_performance(benchmark):
    """Benchmark GBM path generation."""
    model = GBMModel(volatility=0.2)
    result = benchmark(
        model.simulate_paths,
        spot=100.0,
        n_paths=100_000,
        n_steps=252,
        ...
    )
```

## Pull Request Process

1. **Ensure CI passes**: All tests, linting, and type checks must pass
2. **Update documentation**: Add/update relevant docs
3. **Add tests**: New features require tests
4. **Request review**: Tag relevant maintainers
5. **Address feedback**: Respond to review comments
6. **Squash commits**: Clean up commit history if requested

## Areas for Contribution

### High Priority
- Additional stochastic models (e.g., CEV, local volatility)
- More exotic option types
- Performance optimizations (GPU acceleration)
- Additional variance reduction techniques
- Market data provider integrations

### Medium Priority
- Enhanced visualization components
- Additional strategy templates
- Improved calibration algorithms
- Extended backtesting features

### Documentation
- Tutorial notebooks
- API documentation improvements
- Architecture diagrams
- Performance benchmarking reports

## Questions?

- Open an issue for bugs or feature requests
- Start a discussion for questions or ideas
- Check existing issues before creating new ones

## Recognition

Contributors will be acknowledged in:
- README.md contributors section
- Release notes
- Project documentation

Thank you for contributing to StochSim!