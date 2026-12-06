"""
stratoquant.data
================
Market-data ingestion (Yahoo Finance) and synthetic data generation.

Every fetcher returns data in one standard shape so it plugs directly into
pricing, volatility, portfolio and backtesting code:

- OHLCV frames have lowercase columns ``open, high, low, close, volume`` and a
  timezone-naive ``DatetimeIndex`` named ``date``.
- Multi-ticker price frames have one column per requested ticker, in the order
  the tickers were requested.
"""

from .info import fetch_ticker_info
from .options import fetch_option_chain, fetch_option_expiries
from .prices import fetch_prices, fetch_returns
from .rates import fetch_risk_free_rate
from .synthetic import simulate_prices

__all__ = [
    "fetch_prices",
    "fetch_returns",
    "fetch_option_chain",
    "fetch_option_expiries",
    "fetch_risk_free_rate",
    "fetch_ticker_info",
    "simulate_prices",
]
