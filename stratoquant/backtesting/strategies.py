"""
Built-in strategies, usable directly or as templates.

Each has the signature ``strategy(data, params) -> pd.Series`` and returns a
target position per bar: 1 long, -1 short, 0 flat. Indicators come from
``stratoquant.tech_analysis`` so the definitions stay in one place.
"""

import pandas as pd

from ..tech_analysis.momentum import RSI
from ..tech_analysis.trend import SMA
from ..tech_analysis.volatility import BBands


def _positions(long_mask: pd.Series, short_mask: pd.Series, index) -> pd.Series:
    signal = pd.Series(0.0, index=index)
    signal[long_mask.fillna(False)] = 1.0
    signal[short_mask.fillna(False)] = -1.0
    return signal


def MACrossStrategy(data: pd.DataFrame, params: dict) -> pd.Series:
    """
    Dual SMA crossover: long when the fast SMA is above the slow SMA, short below.

    Params: fast (default 20), slow (default 50).
    """
    fast = SMA(data["close"], params.get("fast", 20))
    slow = SMA(data["close"], params.get("slow", 50))
    return _positions(fast > slow, fast < slow, data.index)


def RSIMeanReversion(data: pd.DataFrame, params: dict) -> pd.Series:
    """
    RSI mean reversion: long below ``oversold``, short above ``overbought``, else flat.

    Params: period (14), oversold (30), overbought (70).
    """
    rsi = RSI(data["close"], params.get("period", 14))
    return _positions(rsi < params.get("oversold", 30), rsi > params.get("overbought", 70),
                      data.index)


def BollingerBreakout(data: pd.DataFrame, params: dict) -> pd.Series:
    """
    Bollinger Band strategy.

    mode='reversion' (default): long below the lower band, short above the upper.
    mode='breakout'           : long above the upper band, short below the lower.

    Params: period (20), k (2.0), mode ('reversion').
    """
    mode = params.get("mode", "reversion")
    if mode not in ("breakout", "reversion"):
        raise ValueError(f"mode must be 'breakout' or 'reversion', got '{mode}'.")
    close = data["close"]
    upper, _, lower = BBands(close, params.get("period", 20), params.get("k", 2.0))
    above, below = close > upper, close < lower
    if mode == "breakout":
        return _positions(above, below, data.index)
    return _positions(below, above, data.index)


def MomentumStrategy(data: pd.DataFrame, params: dict) -> pd.Series:
    """
    Time-series momentum: long when the return from ``lookback`` bars ago to
    ``skip`` bars ago is positive, short when negative.

    Params: lookback (252), skip (21). Requires skip < lookback.
    """
    lookback = params.get("lookback", 252)
    skip = params.get("skip", 21)
    if not 0 <= skip < lookback:
        raise ValueError("Momentum requires 0 <= skip < lookback.")
    close = data["close"]
    momentum = close.shift(skip) / close.shift(lookback) - 1
    return _positions(momentum > 0, momentum < 0, data.index)
