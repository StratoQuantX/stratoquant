# Changelog

## 2.0.0

Major version: the package was reorganized into subpackages and several
functions now return corrected results. The top-level API (`sq.<name>`) keeps
the same function names.

### Restructure

- Flat modules replaced by subpackages: `core`, `data`, `pricing`, `volatility`,
  `calibration`, `stats`, `tech_analysis`, `portfolio`, `backtesting`, `plots`.
  Dependencies flow one way and are enforced by `tests/test_architecture.py`.
- Moved modules (update direct imports; `sq.<name>` is unchanged):
  - `stratoquant.bs_greeks` → `stratoquant.pricing.greeks`
  - `stratoquant.vol_surface` → `stratoquant.volatility.surface`
  - `realized_vol_estimators`: `calibration` → `volatility.historical`
- One implementation each of the Black-Scholes d1/d2, Heston pricer, SVI fit,
  input validation and performance metrics, shared by every module that needs them.
  Built-in strategies use the `tech_analysis` indicators.
- `import stratoquant` loads submodules lazily, so it no longer imports
  matplotlib, statsmodels, arch, yfinance or scipy up front. `__all__` is
  generated from the same table as the exports, so it cannot drift.
- Packaging moved to `pyproject.toml`; the version lives only in
  `stratoquant/_version.py`. `seaborn` is no longer a dependency. Python 3.10+.

### Documentation

- The README code examples were replaced by `notebooks/`, one runnable notebook
  per subpackage, on synthetic data. `tests/test_notebooks.py` executes them
  (marker `notebooks`), so the examples cannot go out of date.

### Fixed

- `ADX` crashed (`AttributeError: 'numpy.ndarray' object has no attribute 'ewm'`).
  Directional movement is now floored at zero.
- `KAMA` returned NaN after the warm-up and used period counts as smoothing
  constants. It now uses `2/(n+1)` constants and is NaN only for the first `n` bars.
- `Ichimoku` leaking future data: span A and span B used `shift(-26)`. Every output
  is now causal: the value at row t uses only data up to t.
- `kpss_test` crashed (table length mismatch).
- `granger_causality_test` raised `TypeError` on statsmodels ≥ 0.15. It now also
  returns `all_pvalues`, as the README already documented.
- `from stratoquant import *` raised (`PortfolioAnalysis` listed in `__all__`).
- Put `charm` had the wrong sign: without dividends call and put charm are identical.
- `compute_iv_dataframe` ignored the `type` column produced by
  `fetch_option_chain`, so puts were inverted as calls.
- `VolSurface.get_iv` with `method='svi'` ignored a user-supplied `forward`.
- `VolSurface` silently dropped SVI slices whose optimizer reported
  non-convergence, and silently fell back to nearest-neighbour. Failures now warn,
  with a spline fallback.
- `Backtest.walk_forward` never used its training window and computed indicators on
  the test slice alone. Test windows now see the training history, and an optional
  `param_grid` re-optimizes parameters per fold.
- `rolling_iv_dataframe` merged contracts whose strikes round to the same integer
  (97.5 vs 98). Columns are now keyed by exact strike (`IV_K97.5_call`).
- `monte_carlo_pricing` silently dropped a path for odd `n_simulations`, and its
  antithetic confidence interval treated paired draws as independent.
- Heston calibration fell back to Black-Scholes prices when integration failed,
  mixing two models in the objective. Failures now get a penalty value.
- `fit_garch(model='egarch')` was fitted without its asymmetric term, and reported
  `alpha+beta` as persistence (EGARCH persistence is `beta`).
- `fetch_prices` with several tickers relabelled columns by position; it now
  selects by ticker name.
- `simulate_prices` could produce bars with `open > high` or `open < low`.
- The PyPI publish job could never run (it needed a job that is skipped for
  PyPI releases).
- Plot functions documented as returning a `Figure` returned `None`.
- Plot titles used font weight `"500"`, which made matplotlib log `findfont`
  warnings on systems without that weight.

### Changed behaviour

- Plot functions return a `Figure` and no longer call `plt.show()`.
- `adf_test` and `kpss_test` return a dict (with a `table` entry) instead of a
  `(dict, DataFrame)` tuple; every stats test returns a dict.
- `verbose` now defaults to `False` everywhere (stats tests, `calibrate_heston`,
  `fit_garch`, `VolSurface.check_arbitrage`). `jarque_bera_test(plot=...)`
  defaults to `False` and returns the figure under `'figure'`.
- Default `risk_free_rate` is `0.0` in `Backtest`, `portfolio_analysis` and
  `plot_portfolio` (previously 0.05 / 0.01 / 0.05). Pass the rate explicitly.
- `RSI`, `ATR` and `ADX` use Wilder smoothing (`alpha = 1/period`), the standard
  definition. `RSI` is NaN for the first `period` bars. Stochastic `%D` is the
  simple moving average of `%K`.
- `charm` is per calendar day (÷365), consistent with `theta`.
- `realized_volatility` is `sqrt(252 * mean(r²))` (not demeaned); use
  `historical_volatility` for the demeaned standard deviation.
- Sortino uses the downside deviation over all periods.
- `compute_iv_dataframe` adds `log_moneyness` (was `moneyness`, which clashed
  with the strike/spot `moneyness` column from `fetch_option_chain`).
- `VolSurface.get_iv` warns when extrapolating outside the quoted range.
- `fit_garch` takes `returns_unit` ('auto', 'decimal', 'percent'); outputs no
  longer depend on the input's units.
- Calibration vega weights use each quote's own implied vol instead of a flat 20%.

### Deprecated

- `SMA(mode='upper'|'down'|'std')`: use `series.rolling(n).max()/.min()/.std()`.
- `rolling_iv_dataframe(annualize=...)`: had no effect and is ignored.

### Removed

- `fetch_risk_free_rate('2y')` was documented but never supported; the docs
  no longer mention it.
