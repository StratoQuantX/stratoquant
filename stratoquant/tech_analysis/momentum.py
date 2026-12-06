"""Momentum oscillators."""

import numpy as np
import pandas as pd

from ..core.validation import require_columns
from ._smoothing import wilder


def RSI(series: pd.Series, period: int = 14) -> pd.Series:
    """
    Relative Strength Index with Wilder smoothing, in [0, 100].

    The first ``period`` values are NaN (warm-up). RSI is 100 when there are
    no losses in the window and 50 when the price is flat.
    """
    change = series.diff()
    avg_gain = wilder(change.clip(lower=0), period)
    avg_loss = wilder(-change.clip(upper=0), period)

    with np.errstate(divide="ignore", invalid="ignore"):
        rsi = 100 - 100 / (1 + avg_gain / avg_loss)
    rsi = rsi.where(avg_loss != 0, 100.0)
    rsi = rsi.where((avg_gain != 0) | (avg_loss != 0), 50.0)
    rsi.iloc[:period] = np.nan
    return rsi.rename("RSI")


def stoch_oscillator(ohlcv: pd.DataFrame, period: int = 14, d: int = 3) -> tuple[pd.Series, pd.Series]:
    """
    Stochastic oscillator: (%K, %D), where %D is the ``d``-period simple moving
    average of %K. %K is NaN when the high-low range is zero.
    """
    require_columns(ohlcv, ["high", "low", "close"], "ohlcv")
    lowest = ohlcv["low"].rolling(window=period).min()
    highest = ohlcv["high"].rolling(window=period).max()
    rng = (highest - lowest).replace(0, np.nan)
    k = 100 * (ohlcv["close"] - lowest) / rng
    return k, k.rolling(window=d).mean()


def CCI(ohlcv: pd.DataFrame, n: int = 20) -> pd.Series:
    """Commodity Channel Index (Lambert's 0.015 constant)."""
    require_columns(ohlcv, ["high", "low", "close"], "ohlcv")
    typical = (ohlcv["high"] + ohlcv["low"] + ohlcv["close"]) / 3
    ma = typical.rolling(window=n).mean()
    mean_dev = (typical - ma).abs().rolling(window=n).mean()
    return (typical - ma) / (0.015 * mean_dev)
