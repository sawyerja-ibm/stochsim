# StochSim Development Roadmap

This document outlines the phased development plan for StochSim.

## Phase 1: Core Simulation Engine ✓ (Target: Weeks 1-2)

### Stochastic Models
- [x] Abstract `StochasticModel` base class
- [ ] GBM (Geometric Brownian Motion) - exact log-Euler
- [ ] Heston - full truncation Euler + QE scheme
- [ ] Merton Jump-Diffusion
- [ ] Bates (Heston + jumps)
- [ ] SABR
- [ ] Variance Gamma
- [ ] Rough Bergomi (feature-flagged)

### Path Generation Engine
- [ ] Seeded RNG management with `numpy.random.Generator`
- [ ] Parallel path generation with process pools
- [ ] Memory-aware chunking for large simulations
- [ ] Correlation handling (Cholesky decomposition)

### Variance Reduction
- [ ] Antithetic variates
- [ ] Control variates
- [ ] Importance sampling
- [ ] Stratified sampling
- [ ] Quasi-Monte Carlo (Sobol sequences)

**Acceptance Criteria:**
- Convergence test shows O(1/√N) error reduction
- QMC outperforms plain MC on benchmark European call
- All models produce deterministic results with same seed

---

## Phase 2: Payoffs & Pricing Engines (Target: Weeks 3-4)

### Payoffs
- [ ] European call/put
- [ ] Asian (arithmetic & geometric, fixed & floating strike)
- [ ] Barrier (up/down × in/out)
- [ ] Lookback (fixed & floating strike)
- [ ] Digital/binary options
- [ ] Multi-asset spread & basket

### Pricers
- [ ] `MonteCarloPricer` with variance reduction
- [ ] `LongstaffSchwartzPricer` for American/Bermudan
- [ ] `AnalyticPricer` (BSM + Heston semi-analytic)

**Acceptance Criteria:**
- MC European call matches BSM within 3 standard errors
- LSM American put matches binomial tree within tolerance
- All pricers return `PriceResult` with convergence diagnostics

---

## Phase 3: Greeks Computation (Target: Week 5)

### Estimators
- [ ] Finite difference (central differences with CRN)
- [ ] Pathwise derivative
- [ ] Likelihood ratio method (LRM)
- [ ] Mixed estimator (pathwise where valid, LRM otherwise)

**Acceptance Criteria:**
- All three methods match analytic BSM Greeks within MC error
- Pathwise correctly handles smooth payoffs
- LRM correctly handles discontinuous payoffs

---

## Phase 4: Implied Vol Surface & Calibration (Target: Week 6)

### Vol Surface
- [ ] `VolSurface` with SVI parameterization
- [ ] No-arbitrage checks (butterfly & calendar spreads)
- [ ] Bicubic interpolation fallback
- [ ] Surface builder from option chains

### Calibration
- [ ] `HestonCalibrator`
- [ ] `SABRCalibrator`
- [ ] `BatesCalibrator`
- [ ] Least-squares + differential evolution
- [ ] Fit diagnostics (RMSE, residuals, covariance)

**Acceptance Criteria:**
- Heston refits its own synthetic surface to RMSE ≈ 0
- Calibration reports parameter uncertainty
- Non-convergence raises `CalibrationError` with last iterate

---

## Phase 5: Strategy Library (Target: Weeks 7-8)

### Core Components
- [ ] `Leg` dataclass (option leg definition)
- [ ] `Strategy` class with payoff/Greeks methods
- [ ] Roll logic with configurable triggers
- [ ] Early assignment modeling

### Strategy Builders
- [ ] Covered call
- [ ] Cash-secured put
- [ ] Protective put & collar
- [ ] Vertical spreads (bull/bear × call/put)
- [ ] Calendar & diagonal spreads
- [ ] Iron condor & iron butterfly
- [ ] Straddles & strangles (long/short)
- [ ] Ratio spreads
- [ ] LEAPS-based strategies

### Strategy Simulator
- [ ] Forward simulation over MC paths
- [ ] Mark-to-model pricing at each step
- [ ] Roll/assignment execution
- [ ] Terminal P&L distribution
- [ ] Probability of profit & tail statistics

**Acceptance Criteria:**
- Payoff-at-expiry tests for all builders
- Put-call parity via synthetic positions
- Strategy Greeks aggregate correctly

---

## Phase 6: Backtesting (Target: Week 9)

### Historical Backtester
- [ ] Replay over historical data
- [ ] Realistic fills (bid/ask, slippage, commissions)
- [ ] Position sizing & margin account
- [ ] Trade ledger

### Monte Carlo Backtester
- [ ] Strategy simulation over model paths
- [ ] Distribution of backtest outcomes
- [ ] Performance metrics (CAGR, Sharpe, max DD)

**Acceptance Criteria:**
- Account model handles cash, margin, dividends
- Backtest produces full trade history
- MC backtester reports outcome distribution

---

## Phase 7: Portfolio & Risk Analytics (Target: Week 10)

### Portfolio Management
- [ ] Multi-position aggregation
- [ ] Net Greeks computation
- [ ] Beta-weighted delta

### Risk Metrics
- [ ] Historical VaR
- [ ] Parametric VaR (variance-covariance)
- [ ] Monte Carlo VaR
- [ ] Expected Shortfall (CVaR)
- [ ] Stress testing with preset scenarios
- [ ] Greek exposure reports

**Acceptance Criteria:**
- VaR computed at multiple horizons & confidence levels
- Stress tests apply named shocks correctly
- Exposure reports flag concentration breaches

---

## Phase 8: Data Layer & Persistence (Target: Week 11)

### Data Providers
- [ ] `MarketDataProvider` protocol
- [ ] `SyntheticProvider` (model-generated data)
- [ ] `CsvProvider` stub

### Database
- [ ] SQLAlchemy models (users, runs, strategies, results)
- [ ] Alembic migrations
- [ ] Repository pattern for CRUD
- [ ] Redis caching for surfaces & stats

**Acceptance Criteria:**
- System runs end-to-end with synthetic data
- All entities persist correctly
- Cache invalidation works as expected

---

## Phase 9: API, Jobs, WebSockets, CLI (Target: Weeks 12-13)

### REST API
- [ ] FastAPI routes for all operations
- [ ] Pydantic request/response schemas
- [ ] JWT authentication
- [ ] OpenAPI documentation

### Async Jobs
- [ ] Celery tasks for long simulations
- [ ] Progress reporting to Redis pub/sub
- [ ] Job status endpoints

### WebSockets
- [ ] Real-time progress streaming
- [ ] Convergence data updates

### CLI
- [ ] Typer-based CLI mirroring API
- [ ] Rich-formatted output
- [ ] Headless operation support

**Acceptance Criteria:**
- All API endpoints documented in OpenAPI
- Long jobs stream progress over WebSocket
- CLI can run full workflows without UI

---

## Phase 10: Frontend (Target: Weeks 14-16)

### Core Features
- [ ] Simulation Studio (model config, live convergence)
- [ ] Pricing & Greeks panel
- [ ] Strategy Builder (drag-and-drop legs)
- [ ] Backtest interface
- [ ] Risk Dashboard
- [ ] 3D Vol Surface viewer

### Infrastructure
- [ ] TanStack Query for API calls
- [ ] Zustand for client state
- [ ] WebSocket subscription for jobs
- [ ] Plotly charts & Three.js surface

**Acceptance Criteria:**
- User can run end-to-end workflow through UI
- All features responsive and accessible
- Job progress updates in real-time

---

## Post-MVP Enhancements

### Performance
- [ ] GPU acceleration (CuPy/JAX)
- [ ] Distributed computing (Dask/Ray)
- [ ] Compiled models (Cython)

### Models
- [ ] CEV (Constant Elasticity of Variance)
- [ ] Local volatility
- [ ] Stochastic local volatility

### Features
- [ ] Multi-asset correlation modeling
- [ ] Exotic payoffs (autocallables, cliquets)
- [ ] Real market data integrations
- [ ] Advanced portfolio optimization

### Documentation
- [ ] Tutorial notebooks
- [ ] Video walkthroughs
- [ ] Academic paper references
- [ ] Performance benchmarking suite

---

## Success Metrics

- **Test Coverage**: ≥80% on `stochsim/core/`
- **Performance**: 100k paths × 252 steps < 2s
- **CI**: All checks green on every commit
- **Documentation**: Every public API documented
- **User Experience**: End-to-end workflow < 5 minutes

---

## Timeline Summary

| Phase | Duration | Milestone |
|-------|----------|-----------|
| 1 | Weeks 1-2 | Core engine complete |
| 2 | Weeks 3-4 | Pricing operational |
| 3 | Week 5 | Greeks validated |
| 4 | Week 6 | Calibration working |
| 5 | Weeks 7-8 | Strategies implemented |
| 6 | Week 9 | Backtesting functional |
| 7 | Week 10 | Risk analytics complete |
| 8 | Week 11 | Data layer ready |
| 9 | Weeks 12-13 | API/CLI operational |
| 10 | Weeks 14-16 | Frontend MVP |

**Total: ~16 weeks to MVP**

---

*Last updated: 2026-06-16*