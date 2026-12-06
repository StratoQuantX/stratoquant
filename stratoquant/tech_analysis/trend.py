"""Trend-following indicators."""

import warnings

import numpy as np
import pandas as pd

from ..core.validation import require_columns
from ._smoothing import wilder
from .volatility import true_range

_SMA_LEGACY_MODES = {"upper": "max", "down": "min", "std": "std"}


def SMA(series: pd.Series, period: int = 14, mode: str = "mean") -> pd.Series:
    """
    Simple moving average over ``period`` observations.

    ``mode`` values other than 'mean' are deprecated: use
    ``series.rolling(period).max()`` / ``.min()`` / ``.std()`` directly.
    """
    if mode == "mean":
        return series.rolling(window=period).mean()
    if mode not in _SMA_LEGACY_MODES:
        raise ValueError(f"Invalid mode {mode!r}; use 'mean'.")
    method = _SMA_LEGACY_MODES[mode]
    warnings.warn(
        f"SMA(mode={mode!r}) is deprecated; use series.rolling(period).{method}() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return getattr(series.rolling(window=period), method)()


def MACD(series: pd.Series, fast_period: int = 12, slow_period: int = 26,
         signal_period: int = 9) -> tuple[pd.Series, pd.Series, pd.Series]:
    """MACD line, signal line and histogram (EMA-based)."""
    macd = (series.ewm(span=fast_period, adjust=False).mean()
            - series.ewm(span=slow_period, adjust=False).mean())
    signal = macd.ewm(span=signal_period, adjust=False).mean()
    return macd, signal, macd - signal


def KAMA(series: pd.Series, n: int = 14, fastest: int = 2, slowest: int = 30) -> pd.Series:
    """
    Kaufman's Adaptive Moving Average.

    Parameters
    ----------
    n       : efficiency-ratio lookback
    fastest : period of the fastest EMA (smoothing constant 2 / (fastest + 1))
    slowest : period of the slowest EMA (smoothing constant 2 / (slowest + 1))

    The first ``n`` values are NaN; KAMA starts from the price at row ``n``.
    """
    prices = series.to_numpy(dtype=float)
    out = np.full(len(prices), np.nan)
    if len(prices) <= n:
        return pd.Series(out, index=series.index, name="KAMA")

    change = np.abs(series - series.shift(n))
    volatility = series.diff().abs().rolling(window=n).sum()
    efficiency = (change / volatility.replace(0, np.nan)).fillna(0).to_numpy()

    fast_sc = 2 / (fastest + 1)
    slow_sc = 2 / (slowest + 1)
    sc = (efficiency * (fast_sc - slow_sc) + slow_sc) ** 2

    out[n] = prices[n]
    for t in range(n + 1, len(prices)):
        out[t] = out[t - 1] + sc[t] * (prices[t] - out[t - 1])
    return pd.Series(out, index=series.index, name="KAMA")


def ADX(ohlcv: pd.DataFrame, period: int = 14) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    Average Directional Index with Wilder smoothing.

    Returns
    -------
    (ADX, +DI, -DI), all in [0, 100].
    """
    require_columns(ohlcv, ["high", "low", "close"], "ohlcv")
    up_move = ohlcv["high"].diff()
    down_move = -ohlcv["low"].diff()

    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)

    atr = wilder(true_range(ohlcv), period).replace(0, np.nan)
    plus_di = 100 * wilder(plus_dm, period) / atr
    minus_di = 100 * wilder(minus_dm, period) / atr

    di_sum = (plus_di + minus_di).replace(0, np.nan)
    dx = (100 * (plus_di - minus_di).abs() / di_sum).fillna(0)
    adx = wilder(dx, period)
    return adx.rename("ADX"), plus_di.rename("+DI"), minus_di.rename("-DI")


def Parabolic_SAR(ohlcv: pd.DataFrame, acceleration: float = 0.02,
                  maximum: float = 0.2) -> pd.Series:
    """Wilder's Parabolic Stop-and-Reverse, starting in an uptrend."""
    require_columns(ohlcv, ["high", "low", "close"], "ohlcv")
    high = ohlcv["high"].to_numpy(dtype=float)
    low = ohlcv["low"].to_numpy(dtype=float)
    close = ohlcv["close"].to_numpy(dtype=float)
    n = len(ohlcv)
    if n == 0:
        return pd.Series(dtype=float, index=ohlcv.index)

    psar = np.zeros(n)
    trend_up = True
    af = acceleration
    ep = high[0]
    psar[0] = low[0]

    for i in range(1, n):
        prev = psar[i - 1]
        psar[i] = prev + af * (ep - prev)
        if trend_up:
            psar[i] = min(psar[i], low[i - 1], low[i])
            if high[i] > ep:
                ep = high[i]
                af = min(af + acceleration, maximum)
            if close[i] < psar[i]:
                trend_up, psar[i], ep, af = False, ep, low[i], acceleration
        else:
            psar[i] = max(psar[i], high[i - 1], high[i])
            if low[i] < ep:
                ep = low[i]
                af = min(af + acceleration, maximum)
            if close[i] > psar[i]:
                trend_up, psar[i], ep, af = True, ep, high[i], acceleration

    return pd.Series(psar, index=ohlcv.index, name="PSAR")


def Ichimoku(ohlcv: pd.DataFrame, n1: int = 9, n2: int = 26, n3: int = 52):
    """
    Ichimoku Kinko Hyo, aligned so that every value at row t is known at t.

    Returns
    -------
    (tenkan, kijun, span_a, span_b, chikou)
        tenkan, kijun : conversion and base lines
        span_a/span_b : leading spans as they apply to row t, i.e. computed
                        ``n2`` periods earlier (the cloud drawn under the price)
        chikou        : the close ``n2`` periods earlier, for the usual
                        "price versus its past" comparison at row t

    Reading: price above the cloud is bullish, below is bearish; span_a above
    span_b is a bullish cloud.
    """
    require_columns(ohlcv, ["high", "low", "close"], "ohlcv")
    high, low, close = ohlcv["high"], ohlcv["low"], ohlcv["close"]

    def midpoint(window: int) -> pd.Series:
        return (high.rolling(window).max() + low.rolling(window).min()) / 2

    tenkan = midpoint(n1)
    kijun = midpoint(n2)
    span_a = ((tenkan + kijun) / 2).shift(n2)
    span_b = midpoint(n3).shift(n2)
    chikou = close.shift(n2)
    return tenkan, kijun, span_a, span_b, chikou
