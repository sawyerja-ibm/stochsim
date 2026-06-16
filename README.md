# StochSim

A full-stack platform for pricing options and evaluating options-trading strategies using Monte Carlo simulation under multiple stochastic price processes.

## Overview

StochSim enables quantitative analysis of options and options strategies through:

- **Multiple Stochastic Models**: GBM, Heston, Merton jump-diffusion, Bates, SABR, Variance Gamma, rough Bergomi
- **Comprehensive Option Pricing**: European, American, Bermudan, Asian, barrier, lookback, and digital options
- **Greeks Computation**: Pathwise, likelihood-ratio, and finite-difference estimators
- **Strategy Analysis**: Multi-leg strategies including covered calls, verticals, iron condors, butterflies, straddles, LEAPS, and more
- **Portfolio Risk Analytics**: VaR, CVaR, stress testing, Greek exposure aggregation
- **Model Calibration**: Fit models to market implied volatility surfaces
- **Real-time Simulation**: WebSocket-based progress streaming for long-running jobs

## Tech Stack

### Backend (Python 3.11+)
- **Numerics**: NumPy, SciPy, pandas, Numba (JIT compilation)
- **API**: FastAPI + Uvicorn
- **Async Jobs**: Celery + Redis
- **Database**: PostgreSQL + SQLAlchemy 2.0 + Alembic
- **Validation**: Pydantic v2
- **Testing**: pytest + hypothesis (property-based testing)
- **Code Quality**: ruff, black, mypy --strict

### Frontend (TypeScript)
- **Framework**: React 18 + Vite
- **State Management**: TanStack Query (server), Zustand (client)
- **Visualization**: Plotly.js (2D charts), Three.js/react-three-fiber (3D vol surfaces)
- **Styling**: Tailwind CSS
- **Real-time**: WebSocket client

### Infrastructure
- Docker + docker-compose
- GitHub Actions CI/CD

## Project Structure

```
stochsim/
├── stochsim/              # Python package
│   ├── core/              # Simulation engine
│   │   ├── models/        # Stochastic processes
│   │   ├── engine/        # Path generation, RNG
│   │   ├── pricing/       # Option pricers
│   │   ├── greeks/        # Sensitivity estimators
│   │   ├── calibration/   # Model calibration
│   │   ├── strategies/    # Strategy definitions
│   │   ├── backtest/      # Backtesting engine
│   │   ├── risk/          # Risk analytics
│   │   └── analytics/     # Diagnostics
│   ├── data/              # Data layer
│   ├── api/               # REST API
│   ├── jobs/              # Celery tasks
│   ├── db/                # Database models
│   ├── config/            # Configuration
│   └── cli/               # CLI interface
├── tests/                 # Test suite
├── frontend/              # React application
├── alembic/               # Database migrations
└── docker-compose.yml     # Full stack orchestration
```

## Quick Start

### Prerequisites
- Python 3.11+
- Node.js 18+
- Docker & Docker Compose
- PostgreSQL 15+
- Redis 7+

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/YOUR-USERNAME/stochsim.git
cd stochsim
```

2. **Set up Python environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -e ".[dev]"
```

3. **Set up frontend**
```bash
cd frontend
npm install
cd ..
```

4. **Configure environment**
```bash
cp .env.example .env
# Edit .env with your configuration
```

5. **Start services with Docker**
```bash
docker-compose up -d
```

6. **Run database migrations**
```bash
alembic upgrade head
```

7. **Start development servers**

Backend:
```bash
uvicorn stochsim.api.main:app --reload
```

Celery worker:
```bash
celery -A stochsim.jobs.worker worker --loglevel=info
```

Frontend:
```bash
cd frontend
npm run dev
```

Access the application at `http://localhost:5173`

## Development

### Running Tests
```bash
# All tests
pytest

# Unit tests only
pytest tests/unit/

# With coverage
pytest --cov=stochsim --cov-report=html

# Property-based tests
pytest tests/unit/ -m hypothesis
```

### Code Quality
```bash
# Format code
black stochsim/ tests/
ruff check --fix stochsim/ tests/

# Type checking
mypy stochsim/

# Frontend linting
cd frontend
npm run lint
npm run type-check
```

### Benchmarks
```bash
pytest tests/benchmarks/ --benchmark-only
```

## Usage Examples

### CLI

Price a European call option:
```bash
stochsim price --model gbm --option call --strike 100 --spot 105 --vol 0.2 --rate 0.05 --expiry 1.0
```

Run a strategy simulation:
```bash
stochsim simulate-strategy --strategy covered-call --underlying SPY --paths 100000
```

### API

See the interactive API documentation at `http://localhost:8000/docs` when running the backend.

### Python SDK

```python
from stochsim.core.models import GBMModel
from stochsim.core.pricing import MonteCarloPricer, EuropeanCall
import numpy as np

# Create model
model = GBMModel(volatility=0.2)

# Create payoff
payoff = EuropeanCall(strike=100.0)

# Price option
pricer = MonteCarloPricer(model=model, payoff=payoff)
result = pricer.price(
    spot=105.0,
    rate=0.05,
    dividend=0.0,
    n_paths=100_000,
    n_steps=252,
    horizon=1.0,
    seed=42
)

print(f"Price: {result.price:.4f} ± {result.standard_error:.4f}")
print(f"95% CI: [{result.ci_lower:.4f}, {result.ci_upper:.4f}]")
```

## Performance

Target performance on a modern 8-core machine:
- 100k paths × 252 steps for European option: < 2 seconds
- American option (LSM): < 5 seconds
- Full strategy simulation with Greeks: < 10 seconds

Actual performance depends on model complexity and variance reduction techniques employed.

## Testing Philosophy

- **Unit tests**: Every pricer validated against analytic benchmarks
- **Property-based tests**: Invariants like put-call parity, American ≥ European value
- **Integration tests**: End-to-end API workflows
- **Benchmarks**: Performance regression tracking

Target: ≥80% coverage on `stochsim/core/`

## Disclaimer

**This software is for educational and research purposes only. It does not constitute financial advice. Options trading involves substantial risk and is not suitable for all investors. Past performance does not guarantee future results.**

## License

MIT License - see LICENSE file for details

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes with tests
4. Ensure all tests pass and code quality checks succeed
5. Commit your changes (`git commit -m 'Add amazing feature'`)
6. Push to the branch (`git push origin feature/amazing-feature`)
7. Open a Pull Request

## Roadmap

### Phase 1: Core Simulation Engine ✓
- [x] Stochastic models (GBM, Heston, Merton, Bates, SABR, VG, rBergomi)
- [x] Path generation with variance reduction
- [x] RNG management and determinism

### Phase 2: Pricing (In Progress)
- [ ] European options
- [ ] American options (Longstaff-Schwartz)
- [ ] Exotic options (Asian, barrier, lookback, digital)
- [ ] Analytic benchmarks

### Phase 3-10: See ROADMAP.md

## Documentation

- [Architecture Overview](docs/architecture.md)
- [Model Documentation](docs/models.md)
- [API Reference](docs/api.md)
- [Strategy Guide](docs/strategies.md)
- [Calibration Guide](docs/calibration.md)

## Support

For questions and discussions, please open an issue on GitHub.

## Acknowledgments

Built with inspiration from:
- Glasserman, P. (2003). *Monte Carlo Methods in Financial Engineering*
- Andersen, L. (2008). *Simple and efficient simulation of the Heston stochastic volatility model*
- Longstaff, F. A., & Schwartz, E. S. (2001). *Valuing American options by simulation*