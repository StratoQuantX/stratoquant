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

```python
import stratoquant as sq
import numpy as np

# Price a European call
sq.black_scholes_price(S=100, K=100, T=1.0, r=0.05, sigma=0.2, option_type='call')
# → 10.4506

# Full Greek surface over a strike grid
K_grid = np.linspace(80, 120, 41)
sq.delta(100, K_grid, 1.0, 0.05, 0.2, 'call')   # → array of shape (41,)

# Backtest a strategy
bt = sq.Backtest(ohlcv, sq.MACrossStrategy, params={'fast': 20, 'slow': 50})
bt.run()
bt.summary()
```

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
pip install stratoquant[dev]       # pytest, pytest-cov, ruff
pip install stratoquant[notebook]  # jupyterlab, plotly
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

## Usage

### Pricing

```python
import stratoquant as sq

# Black-Scholes — scalar
sq.black_scholes_price(100, 100, 1.0, 0.05, 0.2, 'call')   # 10.4506

# Black-Scholes — vectorized over strikes
import numpy as np
K_grid = np.linspace(80, 120, 41)
prices = sq.black_scholes_price(100, K_grid, 1.0, 0.05, 0.2, 'call')  # shape (41,)

# Price surface (K × T grid)
T_grid = np.array([0.25, 0.5, 1.0, 2.0])
surface = sq.bs_price_surface(100, K_grid, T_grid, 0.05, 0.2, 'call')
# → pd.DataFrame, index=K_grid, columns=T_grid

# Binomial tree (CRR)
sq.binomial_tree_pricing(100, 100, 1.0, 0.05, 0.2, n=500, option_type='call')

# Monte Carlo with antithetic variates + 95% CI
price, ci_low, ci_high = sq.monte_carlo_pricing(
    100, 100, 1.0, 0.05, 0.2, n_simulations=50_000,
    option_type='call', antithetic=True, return_ci=True, seed=42
)

# Heston stochastic volatility
sq.heston_price(S=100, K=100, T=1.0, r=0.05,
                v0=0.04, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7,
                option_type='call')
```

### Greeks

All Greeks accept scalars, numpy arrays, or pd.Series and broadcast natively.

```python
# Scalar
sq.delta(100, 100, 1.0, 0.05, 0.2, 'call')   # 0.6368

# Vectorized over strikes
sq.gamma(100, K_grid, 1.0, 0.05, 0.2)         # shape (41,)

# All 10 Greeks at once
g = sq.all_greeks(100, K_grid, 1.0, 0.05, 0.2, 'call')
# g['delta'], g['vanna'], g['zomma'], ...   all shape (41,)

# Full Greek surface (K × T) as MultiIndex DataFrame
df = sq.greeks_surface(100, K_grid, T_grid, 0.05, 0.2, 'call')
df.loc[(100.0, 1.0), 'delta']       # ATM 1Y delta
df['vega'].unstack('T')              # vega surface as matrix
```

Available Greeks: `delta`, `gamma`, `vega`, `theta`, `rho`, `volga`, `charm`, `vanna`, `speed`, `zomma`.

Conventions: vega, rho, volga, vanna and zomma are per 1 percentage point (÷100);
theta and charm are per calendar day (÷365).

### Volatility

```python
# Implied volatility from market price (Brent's method)
sq.implied_volatility(market_price=10.5, S=100, K=100, T=1.0, r=0.05, option_type='call')

# Historical vol: annualized std of the last `window` log returns
sq.historical_volatility(prices, window=252)

# Realized vol: sqrt(252 * mean(r^2)), not demeaned (variance-swap convention)
sq.realized_volatility(prices, window=21)

# Range-based estimators from OHLC data
sq.realized_vol_estimators(ohlcv, window=21)  # close_to_close, parkinson, garman_klass, yang_zhang
```

### Implied Volatility Surface

```python
# ── 1. Fetch many expiries ───────────────────────────────────────────────
expiries = sq.fetch_option_expiries('SPY')
today    = pd.Timestamp.today()
r        = sq.fetch_risk_free_rate('3m')
spot     = None

# Select 4 expiries between 30 and 365 days
selected = [e for e in expiries
            if 30 < (pd.Timestamp(e) - today).days < 365][:4]

# ── 2. Fetch + IV par expiry ──────────────────────────────────────────────────
all_iv = []

for expiry in selected:
    chain = sq.fetch_option_chain('SPY', expiry=expiry,
                                   option_type='call',
                                   moneyness_range=(0.88, 1.12),
                                   min_volume=10)
    if spot is None:
        spot = chain.attrs['spot']

    chain['maturity'] = (pd.Timestamp(expiry) - today).days / 365
    chain['price']    = chain['mid']

    iv = sq.compute_iv_dataframe(chain, S=spot, r=r)
    iv = iv[iv['implied_vol'].notna() & (iv['implied_vol'] > 0.01)]

    if len(iv) >= 4:
        all_iv.append(iv)

# ── 3. Surface ─────────────────────────────────────────────
combined = pd.concat(all_iv, ignore_index=True)
vs = sq.VolSurface.from_chain(combined, spot=spot, r=r)
print(vs)

# ── 4. Utilisation ───────────────────────────────────────────────────────────
vs.plot(kind='surface')
vs.plot(kind='smile', T_list=[iv['maturity'].iloc[0] for iv in all_iv])
vs.check_arbitrage()

# IV interpolated on one point
vs.get_iv(K=spot, T=0.25)

# Smile
smile = vs.get_smile(T=0.25)

# Surface DataFrame
surface = vs.get_surface()

vs_svi = sq.VolSurface.from_chain(combined, spot=spot, r=r, method='svi')
fig = vs_svi.plot(kind='surface')
plt.show()
```

`get_iv` outside the quoted strike/maturity range uses flat extrapolation and emits a
`UserWarning`. With `method='svi'`, slices that cannot be fitted are reported with a
`RuntimeWarning`, and the surface falls back to the spline if none fit.

### Calibration

```python
# Heston calibration from market prices
result = sq.calibrate_heston(
    market_prices,          # (n_K, n_T) array
    S=100, K_grid=K_grid, T_grid=T_grid, r=0.05,
    use_vega_weights=True,  # focus on near-ATM options
    popsize=12, maxiter=300,
)
print(result['params'])      # {'v0': ..., 'kappa': ..., 'theta': ..., 'sigma': ..., 'rho': ...}
print(result['rmse'])
print(result['feller_ok'])   # 2κθ > σ² check

# GARCH family (returns_unit: 'decimal', 'percent' or 'auto')
result = sq.fit_garch(returns, model='gjr', dist='studentst', returns_unit='decimal')
result['cond_vol'].plot()    # annualized conditional volatility
result['persistence']        # α+β (GARCH), α+β+γ/2 (GJR), β (EGARCH)
result['half_life']          # vol half-life in periods
```

### Statistics

```python
# Stationarity: each returns a dict (test_statistic, p_value, is_stationary, table, ...)
sq.adf_test(returns)                    # Augmented Dickey-Fuller
sq.kpss_test(returns)                   # KPSS (opposite H0 to ADF)
sq.pp_test(returns, verbose=True)       # Phillips-Perron, printing a report

# Cointegration
sq.cointegration_test(series1, series2)

# Granger causality (returns all lags)
result = sq.granger_causality_test(data[['y', 'x']], max_lags=10)
result['all_pvalues']   # {lag: p-value} for all tested lags

# Normality
sq.jarque_bera_test(returns, plot=True)['figure']   # plot is opt-in
sq.shapiro_wilk_test(returns)

# Performance metrics for any return series
sq.performance_metrics(returns['AAPL'], risk_free_rate=0.04)
```

### Portfolio Analysis

```python
returns = sq.fetch_returns(['AAPL', 'MSFT', 'GOOG'], start='2022-01-01')

result = sq.portfolio_analysis(
    returns,
    weights=[0.4, 0.35, 0.25],
    risk_free_rate=0.05,
    freq='daily'
)
result['sharpe_ratio']
result['max_drawdown']
result['cumulative_index'].plot()
```

### Backtesting

```python
ohlcv = sq.fetch_prices('SPY', period='5y')

# Built-in strategies
bt = sq.Backtest(ohlcv, sq.MACrossStrategy,    params={'fast': 20, 'slow': 50})
bt = sq.Backtest(ohlcv, sq.RSIMeanReversion,   params={'oversold': 30, 'overbought': 70})
bt = sq.Backtest(ohlcv, sq.BollingerBreakout,  params={'mode': 'reversion', 'k': 2.0})
bt = sq.Backtest(ohlcv, sq.MomentumStrategy,   params={'lookback': 126, 'skip': 5})

# Run and inspect
results = bt.run()
bt.summary()     # 14 metrics: Sharpe, Sortino, Calmar, VaR, CVaR, ...
fig = bt.plot()  # equity curve, drawdown, positions, daily returns

# Walk-forward validation: test windows use the training window as indicator history
oos = bt.walk_forward(train_periods=252, test_periods=63)

# ...optionally re-optimizing parameters on each training window
oos = bt.walk_forward(252, 63, param_grid={'fast': [10, 20], 'slow': [50, 100]})
oos.attrs['params']   # parameters chosen per fold

# Custom strategy — just a function with this signature:
def my_strategy(data: pd.DataFrame, params: dict) -> pd.Series:
    # return pd.Series of signals: 1=long, -1=short, 0=flat
    ...

bt = sq.Backtest(ohlcv, my_strategy, params={...},
                 cost_bps=10, slippage_bps=5, allow_short=True)
```

### Data

```python
# OHLCV — single ticker
ohlcv = sq.fetch_prices('BNP.PA', start='2020-01-01')
ohlcv = sq.fetch_prices('AAPL', period='2y')

# Close prices — multiple tickers
prices = sq.fetch_prices(['AAPL', 'MSFT', 'GOOG'], start='2022-01-01')

# Log or simple returns
returns = sq.fetch_returns(['SAN.PA', 'BNP.PA'], start='2021-01-01', method='log')

# Option chain
chain = sq.fetch_option_chain('SPY', expiry='2025-12-19',
                               option_type='call', moneyness_range=(0.9, 1.1))
expiries = sq.fetch_option_expiries('SPY')

# Live risk-free rate (US T-bills/T-notes via Yahoo Finance)
r = sq.fetch_risk_free_rate('3m')   # 13-week T-bill
r = sq.fetch_risk_free_rate('10y')  # 10-year T-note

# Synthetic GBM data (offline testing)
ohlcv  = sq.simulate_prices(S0=100, sigma=0.20, n_days=252, seed=42)
prices = sq.simulate_prices(n_assets=4, ticker_names=['A','B','C','D'], seed=0)
```

### Visualization

Every plot function returns a `matplotlib.figure.Figure` and never calls `plt.show()`:
display it in a notebook, call `plt.show()` in a script, or `fig.savefig(...)`.

```python
# OHLCV candlestick + volume + moving averages
sq.plot_price(ohlcv, ticker='SPY', ma_periods=[20, 50])

# Return distribution (histogram + KDE + normal + QQ plot)
sq.plot_returns(returns['SPY'], label='SPY')

# Greek profile vs spot (call + put)
sq.plot_greeks_profile(K=100, T=1.0, r=0.05, sigma=0.2, greek='vanna')

# Greek 3D surface
sq.plot_greeks_surface(100, K_grid, T_grid, 0.05, 0.2, greek='volga')

# Implied vol smile with optional SVI fit
sq.plot_vol_smile(strikes, ivs, spot=100, expiry='2025-12-19', fit_svi=True)

# Payoff diagram — single or multi-leg
sq.plot_payoff([
    {'K': 100, 'type': 'call', 'position': 'long',  'premium': 5.0, 'label': 'Long Call'},
    {'K': 100, 'type': 'put',  'position': 'long',  'premium': 4.0, 'label': 'Long Put'},
])

# BS price surface 3D
sq.plot_bs_surface(100, K_grid, T_grid, 0.05, 0.2, 'call')

# Portfolio dashboard (equity curve + drawdown + rolling Sharpe)
sq.plot_portfolio(returns, label='My Portfolio')
```

### Technical Analysis

```python
close  = ohlcv['close']

sq.SMA(close, period=20)
sq.RSI(close, period=14)
macd, signal, hist = sq.MACD(close)
upper, mid, lower  = sq.BBands(close, period=20, k=2)
sq.ATR(ohlcv, period=14)
sq.KAMA(close, n=14)
adx, di_up, di_dn  = sq.ADX(ohlcv, period=14)
sq.Parabolic_SAR(ohlcv)
K_stoch, D_stoch   = sq.stoch_oscillator(ohlcv, period=14)
sq.CCI(ohlcv, n=20)
sq.VWAP(ohlcv)
sq.VWAP_intraday(ohlcv)
tenkan, kijun, span_a, span_b, chikou = sq.Ichimoku(ohlcv)
```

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
pytest                  # add -m "not slow" to skip the Heston calibration test
```

---

## License

Licensed under the [Apache License 2.0](LICENSE).

Copyright 2026 Yassine Housseine

