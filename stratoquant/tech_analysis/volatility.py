"""Volatility indicators."""

import pandas as pd

from ..core.validation import require_columns
from ._smoothing import wilder


def true_range(ohlcv: pd.DataFrame) -> pd.Series:
    """True range: max(high - low, |high - prev close|, |low - prev close|)."""
    require_columns(ohlcv, ["high", "low", "close"], "ohlcv")
    prev_close = ohlcv["close"].shift(1)
    ranges = pd.concat(
        [
            ohlcv["high"] - ohlcv["low"],
            (ohlcv["high"] - prev_close).abs(),
            (ohlcv["low"] - prev_close).abs(),
        ],
        axis=1,
    )
    return ranges.max(axis=1)  # first row falls back to high - low


def ATR(ohlcv: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range with Wilder smoothing."""
    return wilder(true_range(ohlcv), period).rename("ATR")


def BBands(series: pd.Series, period: int = 20, k: float = 2) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Bollinger Bands: (upper, middle, lower) = SMA +/- k rolling standard deviations."""
    middle = series.rolling(window=period).mean()
    std = series.rolling(window=period).std()
    return middle + k * std, middle, middle - k * std
