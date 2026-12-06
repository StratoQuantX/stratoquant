"""
StratoQuant: quantitative finance library
=========================================

    import stratoquant as sq

    sq.black_scholes_price(100, 100, 1.0, 0.05, 0.2, 'call')
    sq.delta(100, 100, 1.0, 0.05, 0.2, 'call')
    sq.VolSurface(K, T, IV, spot=100, r=0.05)
    sq.Backtest(ohlcv, sq.MACrossStrategy, params={'fast': 20, 'slow': 50})

Package layout (lower layers never import higher ones):

    core           shared constants, validation, return helpers
    data           market data (Yahoo Finance) and synthetic prices
    pricing        Black-Scholes, Greeks, binomial, Monte Carlo, Heston
    volatility     implied/historical vol, SVI, arbitrage checks, VolSurface
    calibration    Heston calibration, GARCH fitting
    stats          stationarity, cointegration, causality, normality tests
    tech_analysis  technical indicators
    portfolio      performance metrics and portfolio analysis
    backtesting    backtest engine and built-in strategies
    plots          matplotlib visualizations (top layer)

Every public name below is importable from the top level. Submodules load on
first use, so ``import stratoquant`` does not pull in matplotlib, statsmodels
or arch until a function that needs them is accessed.
"""

from importlib import import_module
from typing import TYPE_CHECKING

from ._version import __version__

__author__ = "Yassine Housseine"

# Public name -> subpackage that defines it. This table is the single source of
# truth for both lazy loading and ``__all__``.
_EXPORTS: dict[str, str] = {}


def _register(subpackage: str, *names: str) -> None:
    for name in names:
        _EXPORTS[name] = subpackage


_register(
    "pricing",
    "black_scholes_price", "bs_price_surface", "binomial_tree_pricing",
    "monte_carlo_pricing", "heston_price", "heston_price_surface",
    "delta", "gamma", "vega", "theta", "rho",
    "volga", "charm", "vanna", "speed", "zomma",
    "all_greeks", "greeks_surface",
)
_register(
    "volatility",
    "implied_volatility", "compute_iv_dataframe", "rolling_iv_dataframe",
    "historical_volatility", "realized_volatility", "realized_vol_estimators",
    "VolSurface", "svi_raw", "fit_svi_slice",
    "check_calendar_arbitrage", "check_butterfly_arbitrage",
)
_register("calibration", "calibrate_heston", "fit_garch")
_register(
    "stats",
    "cointegration_test", "adf_test", "kpss_test", "pp_test",
    "granger_causality_test", "jarque_bera_test", "shapiro_wilk_test",
)
_register("portfolio", "portfolio_analysis", "performance_metrics")
_register(
    "backtesting",
    "Backtest", "MACrossStrategy", "RSIMeanReversion",
    "BollingerBreakout", "MomentumStrategy",
)
_register(
    "data",
    "fetch_prices", "fetch_returns", "fetch_option_chain", "fetch_option_expiries",
    "fetch_risk_free_rate", "fetch_ticker_info", "simulate_prices",
)
_register(
    "tech_analysis",
    "SMA", "RSI", "MACD", "BBands", "ATR", "KAMA", "ADX", "Parabolic_SAR",
    "stoch_oscillator", "CCI", "VWAP", "VWAP_intraday", "Ichimoku",
)
_register(
    "plots",
    "plot_price", "plot_returns", "plot_greeks_profile", "plot_greeks_surface",
    "plot_vol_smile", "plot_payoff", "plot_bs_surface", "plot_portfolio",
)

__all__ = ["__version__", *_EXPORTS]


def __getattr__(name: str):
    try:
        subpackage = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module 'stratoquant' has no attribute {name!r}") from None
    value = getattr(import_module(f".{subpackage}", __name__), name)
    globals()[name] = value  # cache: later lookups skip __getattr__
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))


if TYPE_CHECKING:  # give type checkers and IDEs the real symbols
    from .backtesting import (  # noqa: F401
        Backtest,
        BollingerBreakout,
        MACrossStrategy,
        MomentumStrategy,
        RSIMeanReversion,
    )
    from .calibration import calibrate_heston, fit_garch  # noqa: F401
    from .data import (  # noqa: F401
        fetch_option_chain,
        fetch_option_expiries,
        fetch_prices,
        fetch_returns,
        fetch_risk_free_rate,
        fetch_ticker_info,
        simulate_prices,
    )
    from .plots import (  # noqa: F401
        plot_bs_surface,
        plot_greeks_profile,
        plot_greeks_surface,
        plot_payoff,
        plot_portfolio,
        plot_price,
        plot_returns,
        plot_vol_smile,
    )
    from .portfolio import performance_metrics, portfolio_analysis  # noqa: F401
    from .pricing import (  # noqa: F401
        all_greeks,
        binomial_tree_pricing,
        black_scholes_price,
        bs_price_surface,
        charm,
        delta,
        gamma,
        greeks_surface,
        heston_price,
        heston_price_surface,
        monte_carlo_pricing,
        rho,
        speed,
        theta,
        vanna,
        vega,
        volga,
        zomma,
    )
    from .stats import (  # noqa: F401
        adf_test,
        cointegration_test,
        granger_causality_test,
        jarque_bera_test,
        kpss_test,
        pp_test,
        shapiro_wilk_test,
    )
    from .tech_analysis import (  # noqa: F401
        ADX,
        ATR,
        CCI,
        KAMA,
        MACD,
        RSI,
        SMA,
        VWAP,
        BBands,
        Ichimoku,
        Parabolic_SAR,
        VWAP_intraday,
        stoch_oscillator,
    )
    from .volatility import (  # noqa: F401
        VolSurface,
        check_butterfly_arbitrage,
        check_calendar_arbitrage,
        compute_iv_dataframe,
        fit_svi_slice,
        historical_volatility,
        implied_volatility,
        realized_vol_estimators,
        realized_volatility,
        rolling_iv_dataframe,
    )
