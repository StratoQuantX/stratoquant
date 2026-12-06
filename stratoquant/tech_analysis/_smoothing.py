"""Smoothing helpers shared by the indicators (internal)."""

import pandas as pd


def wilder(series: pd.Series, period: int) -> pd.Series:
    """Wilder's moving average: an EMA with alpha = 1 / period."""
    return series.ewm(alpha=1 / period, adjust=False).mean()
