"""
stratoquant.volatility
======================
Volatility measurement and modelling.

- ``implied``    : Black-Scholes implied volatility (scalar, per-row, rolling)
- ``historical`` : close-to-close and OHLC range-based realized volatility
- ``svi``        : Gatheral's raw SVI smile parametrization and fitting
- ``arbitrage``  : calendar-spread and butterfly static-arbitrage checks
- ``surface``    : the ``VolSurface`` class built on the modules above
"""

from .arbitrage import check_butterfly_arbitrage, check_calendar_arbitrage
from .historical import historical_volatility, realized_vol_estimators, realized_volatility
from .implied import compute_iv_dataframe, implied_volatility, rolling_iv_dataframe
from .surface import VolSurface
from .svi import fit_svi_slice, svi_raw

__all__ = [
    "implied_volatility",
    "compute_iv_dataframe",
    "rolling_iv_dataframe",
    "historical_volatility",
    "realized_volatility",
    "realized_vol_estimators",
    "svi_raw",
    "fit_svi_slice",
    "check_calendar_arbitrage",
    "check_butterfly_arbitrage",
    "VolSurface",
]
