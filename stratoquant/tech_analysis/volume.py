"""Volume-weighted indicators."""

import pandas as pd

from ..core.validation import require_columns


def VWAP(ohlcv: pd.DataFrame) -> pd.Series:
    """Cumulative volume-weighted average close price since the first row."""
    require_columns(ohlcv, ["close", "volume"], "ohlcv")
    pv = (ohlcv["close"] * ohlcv["volume"]).cumsum()
    return (pv / ohlcv["volume"].cumsum()).rename("VWAP")


def VWAP_intraday(ohlcv: pd.DataFrame) -> pd.Series:
    """VWAP of the typical price (H+L+C)/3, reset at the start of each calendar day."""
    require_columns(ohlcv, ["high", "low", "close", "volume"], "ohlcv")
    if not isinstance(ohlcv.index, pd.DatetimeIndex):
        raise ValueError("VWAP_intraday requires a DatetimeIndex.")
    typical = (ohlcv["high"] + ohlcv["low"] + ohlcv["close"]) / 3
    day = ohlcv.index.date
    cum_pv = (typical * ohlcv["volume"]).groupby(day).cumsum()
    cum_vol = ohlcv["volume"].groupby(day).cumsum()
    return (cum_pv / cum_vol).rename("VWAP")
