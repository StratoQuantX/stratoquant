"""
stratoquant.tech_analysis
=========================
Technical indicators on pandas Series / OHLCV DataFrames.

Every indicator is causal: the value at row t uses only data up to and
including row t, so outputs can be used directly as trading signals.

- ``trend``      : SMA, MACD, KAMA, ADX, Parabolic_SAR, Ichimoku
- ``momentum``   : RSI, stoch_oscillator, CCI
- ``volatility`` : true_range, ATR, BBands
- ``volume``     : VWAP, VWAP_intraday
"""

from .momentum import CCI, RSI, stoch_oscillator
from .trend import ADX, KAMA, MACD, SMA, Ichimoku, Parabolic_SAR
from .volatility import ATR, BBands, true_range
from .volume import VWAP, VWAP_intraday

__all__ = [
    "SMA",
    "MACD",
    "KAMA",
    "ADX",
    "Parabolic_SAR",
    "Ichimoku",
    "RSI",
    "stoch_oscillator",
    "CCI",
    "true_range",
    "ATR",
    "BBands",
    "VWAP",
    "VWAP_intraday",
]
