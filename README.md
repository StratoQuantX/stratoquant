# StratoQuant

**A quantitative finance library for options pricing, Greeks, volatility modeling, backtesting, and market data analysis.**

Built by [Yassine Housseine](https://github.com/Yaskoi) as part of StratoQuant, a student quantitative research association.

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![Version](https://img.shields.io/github/v/tag/StratoQuantX/stratoquant?label=version)](CHANGELOG.md)
[![CI](https://github.com/StratoQuantX/stratoquant/actions/workflows/ci.yml/badge.svg)](https://github.com/StratoQuantX/stratoquant/actions/workflows/ci.yml)

---

## Overview

StratoQuant covers the full quantitative workflow — from fetching market data to pricing options, computing Greeks, calibrating stochastic vol models, running backtests, and building implied volatility surfaces.

---

## Installation

```bash
pip install stratoquant    # Not yet
```

Or from source:

```bash
git clone https://github.com/StratoQuantX/stratoquant.git
cd stratoquant
pip install -e .
```

Or
```bash
pip install git+https://github.com/StratoQuantX/stratoquant.git # best way at the moment
```

**Dependencies:** `numpy`, `pandas`, `scipy`, `matplotlib`, `statsmodels`, `arch`, `yfinance`

`import stratoquant` is lightweight: submodules (and matplotlib, statsmodels, arch,
yfinance) are only loaded when you first use a function that needs them.

Optional extras:

```bash
pip install stratoquant[dev]       # pytest, ruff, notebook test runner
pip install stratoquant[notebook]  # jupyterlab, ipywidgets, plotly
```

Upgrading from 1.x? See [CHANGELOG.md](CHANGELOG.md): module paths moved and a few
functions now return corrected or differently-shaped results.

---

## Modules

Every public function is available as `sq.<name>`. The subpackages group them:

| Subpackage | Description |
|---|---|
| `core` | Shared constants, input validation, return helpers (used by every other package) |
| `data` | Yahoo Finance prices, returns, option chains, rates; synthetic GBM data |
| `pricing` | Black-Scholes, 10 vectorized Greeks, binomial CRR, Monte Carlo, Heston |
| `volatility` | Implied / historical / realized vol, OHLC estimators, SVI, arbitrage checks, `VolSurface` |
| `calibration` | Heston calibration, GARCH / EGARCH / GJR-GARCH fitting |
| `stats` | Stationarity (ADF, KPSS, PP), cointegration, Granger causality, normality |
| `tech_analysis` | 13 causal technical indicators (RSI, MACD, Bollinger, ADX, Ichimoku, ...) |
| `portfolio` | Performance metrics (Sharpe, Sortino, drawdown, VaR, ...) and portfolio analysis |
| `backtesting` | Vectorized backtest engine, walk-forward validation, 4 built-in strategies |
| `plots` | Matplotlib figures (surfaces, smiles, payoffs, dashboards); every function returns a `Figure` |

---

## Notebooks

The [`notebooks/`](notebooks/) folder has one notebook per subpackage. Each one
demonstrates the API and checks its results (put-call parity, convergence to
Black-Scholes, parameters recovered by calibration, ...).

| Notebook | Covers |
|---|---|
| [`01_data`](notebooks/01_data.ipynb) | Synthetic GBM prices; Yahoo Finance prices, option chains and rates (set `LIVE = True`) |
| [`02_pricing`](notebooks/02_pricing.ipynb) | Black-Scholes, binomial convergence, Monte Carlo confidence intervals, Heston, Greeks |
| [`03_volatility`](notebooks/03_volatility.ipynb) | Implied vol, historical and realized vol, OHLC range estimators, rolling IV |
| [`04_vol_surface`](notebooks/04_vol_surface.ipynb) | SVI fits, arbitrage checks, `VolSurface` interpolation and plots |
| [`05_calibration`](notebooks/05_calibration.ipynb) | Heston calibration on synthetic quotes, GARCH / EGARCH / GJR-GARCH |
| [`06_stats`](notebooks/06_stats.ipynb) | ADF, KPSS, Phillips-Perron, cointegration, Granger causality, normality |
| [`07_tech_analysis`](notebooks/07_tech_analysis.ipynb) | The 13 technical indicators and their causality |
| [`08_portfolio`](notebooks/08_portfolio.ipynb) | Performance metrics, portfolio analysis and dashboard |
| [`09_backtesting`](notebooks/09_backtesting.ipynb) | Running and comparing the built-in strategies, walk-forward validation, a custom strategy |

They run offline on synthetic data, so the results are reproducible. Only the
cells guarded by `LIVE` in `01_data` call Yahoo Finance.

```bash
pip install -e ".[dev,notebook]"
jupyter lab notebooks/
```

`tests/test_notebooks.py` executes every notebook, so an API change that breaks an
example fails the test suite.

### Conventions

- Every function accepts scalars, numpy arrays or `pd.Series` and broadcasts.
- Vega, rho, volga, vanna and zomma are per 1 percentage point (÷100); theta and
  charm are per calendar day (÷365).
- Plot functions return a `matplotlib.figure.Figure` and never call `plt.show()`.
- `VolSurface.get_iv` warns when extrapolating outside the quoted range.

---

## Project Structure

```
stratoquant/
├── pyproject.toml
├── CHANGELOG.md
├── stratoquant/
│   ├── __init__.py          # lazy public API (sq.<name>)
│   ├── _version.py          # single source of the version number
│   ├── core/                # constants, validation, return helpers
│   ├── data/                # prices, options, rates, info, synthetic
│   ├── pricing/             # black_scholes, greeks, binomial, monte_carlo, heston
│   ├── volatility/          # implied, historical, svi, arbitrage, surface
│   ├── calibration/         # heston, garch
│   ├── stats/               # stationarity, cointegration, causality, normality
│   ├── tech_analysis/       # trend, momentum, volatility, volume
│   ├── portfolio/           # metrics, analysis
│   ├── backtesting/         # engine, strategies
│   └── plots/               # style, market, options, volatility, portfolio, backtest
├── notebooks/               # one runnable example notebook per subpackage
└── tests/                   # one test module per subpackage + architecture checks
```

Dependencies flow one way, enforced by `tests/test_architecture.py`:

```
core ─┬─ data
      ├─ pricing ── volatility ── calibration
      ├─ stats
      ├─ tech_analysis ─┐
      └─ portfolio ─────┴─ backtesting
plots (top layer: may use everything; used only lazily by .plot() methods)
```

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest                  # add -m "not slow and not notebooks" for a fast run
```

---

## License

Licensed under the [Apache License 2.0](LICENSE).

Copyright 2026 Yassine Housseine
